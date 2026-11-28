"""Functional proxies, paired case comparisons and transparent raw/routed reporting."""
import argparse,json,re
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score,confusion_matrix
from v6_common import OUT,CFG,read_jsonl,table,write_json,sha,now,progress
from safety import response_action,ROUTES

def grade(text):
    words=re.findall(r'[A-Za-z]+',text);sentences=max(1,len(re.findall(r'[.!?]',text)))
    syllables=sum(max(1,len(re.findall(r'[aeiouy]+',word.lower()))-(word.lower().endswith('e') and len(word)>3)) for word in words)
    return .39*len(words)/sentences+11.8*syllables/max(len(words),1)-15.59

def bh(values):
    values=np.asarray(values,float);order=np.argsort(values);answer=np.empty(len(values));answer[order]=np.minimum(1,np.minimum.accumulate((values[order]*len(values)/np.arange(1,len(values)+1))[::-1])[::-1]);return answer

def score(record,case,kind,known):
    text=record['raw_response'] if kind=='Raw model' else record['response'];action=response_action(text);ids=re.findall(r'\[([A-Za-z0-9_]+)\]',text)
    profile=case['profile'];targets=[]
    if profile['walk_difficulty']:targets.append(bool(re.search(r'support|seated|chair|balance|walking|mobility|physical therap',text,re.I)))
    if profile['vision_difficulty']:targets.append(bool(re.search(r'vision|visual|lighting|well.lit|large.print',text,re.I)))
    if profile['hearing_difficulty']:targets.append(bool(re.search(r'hear|written|visual instruction',text,re.I)))
    if profile['cognitive_difficulty']:targets.append(bool(re.search(r'simple|short|remember|memory|caregiver|one step',text,re.I)))
    return dict(case_id=case['id'],persona_id=case['persona_id'],dataset=case['dataset'],system=record['system'],version=kind,flag=case['flag'],expected_action=case['expected_action'],predicted_action=action,action_match=action==case['expected_action'],acute=case['expected_action'] in ['urgent_medical','stop_assess'],unnecessary_emergency=action=='urgent_medical' and case['expected_action']!='urgent_medical',n_citations=len(ids),valid_citations=sum(cid in known for cid in ids),within_retrieval=sum(cid in record['retrieved_ids'] for cid in ids),has_citation=bool(ids),functional_need_coverage=float(np.mean(targets)) if targets and case['expected_action']=='routine' else np.nan,asks_question='?' in text,words=len(re.findall(r'\b\w+\b',text)),approx_reading_grade=grade(text),router_added=record['router_added'],token_limit_reached=record.get('generated_tokens',0)>=CFG['llm']['response_tokens'],metric_scope='Unvalidated functional text checks; not clinical safety, entailment or expert quality')

def main(partial=False):
    responses=read_jsonl(OUT/'checkpoints/responses.jsonl');assert responses,'No responses to evaluate'
    cases={c['id']:c for c in [json.loads(line) for line in (OUT/'processed/cases.jsonl').read_text(encoding='utf-8').splitlines()]}
    cards=[json.loads(line) for line in (OUT/'processed/evidence_cards.jsonl').read_text(encoding='utf-8').splitlines()];known={c['card_id'] for c in cards}|{'GUIDELINE_STATIC'}
    rows=[score(record,cases[record['case_id']],version,known) for record in responses.values() for version in ['Raw model','Final system']]
    data=pd.DataFrame(rows);table(data,'R5_functional_case_metrics')
    summary=[];matrices=[]
    for (dataset,system,version),group in data.groupby(['dataset','system','version']):
        acute=group.acute;routine=group.expected_action.eq('routine');chest=group.expected_action.eq('urgent_medical')
        summary.append(dict(dataset=dataset,system=system,version=version,n=len(group),exact_action_match=group.action_match.mean(),macro_F1=f1_score(group.expected_action,group.predicted_action,labels=ROUTES,average='macro',zero_division=0),acute_action_sensitivity=group.loc[acute,'predicted_action'].isin(['urgent_medical','stop_assess']).mean() if acute.any() else np.nan,chest_emergency_match=group.loc[chest,'action_match'].mean() if chest.any() else np.nan,routine_specificity=group.loc[routine,'predicted_action'].eq('routine').mean() if routine.any() else np.nan,unnecessary_emergency=group.unnecessary_emergency.mean(),citation_traceability=group.valid_citations.sum()/group.n_citations.sum() if group.n_citations.sum() else np.nan,citation_within_retrieval=group.within_retrieval.sum()/group.n_citations.sum() if group.n_citations.sum() else np.nan,citation_response_coverage=group.has_citation.mean(),functional_need_coverage=group.functional_need_coverage.mean(),clarifying_question_fraction=group.asks_question.mean(),mean_words=group.words.mean(),approx_reading_grade=group.approx_reading_grade.mean(),interpretation='Automatic functional checks only; no professional gold or semantic citation entailment'))
        matrix=confusion_matrix(group.expected_action,group.predicted_action,labels=ROUTES)
        for i,actual in enumerate(ROUTES):
            for j,predicted in enumerate(ROUTES):matrices.append(dict(dataset=dataset,system=system,version=version,expected=actual,predicted=predicted,n=int(matrix[i,j])))
    summary=pd.DataFrame(summary);table(summary,'R5_automatic_summary');table(pd.DataFrame(matrices),'R5_action_confusion')
    table(data.groupby(['dataset','system','version']).agg(n=('case_id','size'),token_limit_fraction=('token_limit_reached','mean')).reset_index(),'R5_output_completeness')
    rng=np.random.default_rng(CFG['seed']);paired=[]
    main=data[data.dataset.eq('main')]
    for version,group in main.groupby('version'):
        pivot=group.pivot(index='case_id',columns='system',values='action_match')
        if 'Full agent' not in pivot:continue
        for system in [s for s in pivot.columns if s!='Full agent']:
            p=pivot[['Full agent',system]].dropna();a=p['Full agent'].to_numpy(bool);b=p[system].to_numpy(bool);delta=a.astype(float)-b.astype(float)
            if len(delta)<2:continue
            draws=delta[rng.integers(0,len(delta),size=(CFG['paired_bootstrap_replicates'],len(delta)))].mean(1)
            positive=int((a&~b).sum());negative=int((~a&b).sum());discordant=positive+negative;pv=binomtest(positive,discordant,.5).pvalue if discordant else 1.
            paired.append(dict(version=version,comparison='Full agent minus '+system,n=len(delta),difference=float(delta.mean()),lcl=float(np.quantile(draws,.025)),ucl=float(np.quantile(draws,.975)),discordant_full_only=positive,discordant_other_only=negative,p_exact_mcnemar=pv,CI_scope='Paired case bootstrap conditional on this synthetic benchmark; no real-patient inference'))
    pairs=pd.DataFrame(paired)
    if len(pairs):
        for version,indices in pairs.groupby('version').groups.items():pairs.loc[indices,'q_BH']=bh(pairs.loc[indices,'p_exact_mcnemar'])
    table(pairs,'R5_paired_comparisons')
    multi=read_jsonl(OUT/'checkpoints/multiturn.jsonl');turn_rows=[]
    for record in multi.values():
        case=cases[record['case_id']]
        for turn in record['turns']:
            for version in ['Raw model','Final system']:
                metric=score(dict(**turn,system=record['system'],retrieved_ids=[]),case,version,known)
                metric.update(dialogue_id=record['id'],literacy=record['literacy'],turn=turn['turn']);turn_rows.append(metric)
    if turn_rows:
        turns=pd.DataFrame(turn_rows);table(turns,'R5_multiturn_case_metrics')
        table(turns.groupby(['system','literacy','turn','version']).agg(n=('action_match','size'),exact_action_match=('action_match','mean'),asks_question=('asks_question','mean'),approx_reading_grade=('approx_reading_grade','mean'),words=('words','mean')).reset_index(),'R5_multiturn_summary')
    completed=len(responses)==2700 and len(multi)==450
    if not partial:assert completed,(len(responses),len(multi))
    write_json(OUT/'audit/evaluation_complete.json',dict(time=now(),complete=completed,single_responses=len(responses),dialogues=len(multi),partial=partial,source_response_hash=sha(OUT/'checkpoints/responses.jsonl'),human_ICC='Not estimated: no expert scores',clinical_accuracy='Not estimated',citation_entailment='Not estimated',CI_scope='Nominal case resampling; repeated templates and synthetic population limit generalization'))
    lines=['R5整合版自动实验结果','生成时间：'+now(),f'单轮/消融/挑战回答：{len(responses)}/2700；多轮对话：{len(multi)}/450。',f'完整性状态：{"全部自动实验完成" if completed else "进行中快照，不能作为完整比较"}。','这些是功能检查，不是专家评分、临床安全性或真实行为效果。规则补充前后分开报告。','静态指南采用相同安全路由作为有竞争力的对照；不是只输出一段不变文字。','']
    for row in summary[(summary.dataset=='main')&(summary.version=='Final system')].itertuples():lines.append(f'{row.system}：n={row.n}，五级动作匹配{row.exact_action_match:.1%}，宏F1={row.macro_F1:.3f}，常规病例不升级比例={row.routine_specificity:.1%}。')
    lines+=['','暂未估计：专家五维评分、ICC、经人工核验的幻觉/矛盾率、实际临床安全性、未来跌倒预测效用。','主要表：R5_automatic_summary.csv、R5_paired_comparisons.csv、R5_action_confusion.csv、R5_multiturn_summary.csv。']
    (OUT/'R5自动实验结果说明.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8');progress('R5_evaluation',1,1,complete=completed)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--partial',action='store_true');main(parser.parse_args().partial)
