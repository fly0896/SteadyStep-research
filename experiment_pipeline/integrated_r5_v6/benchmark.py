"""Resumable GPU generation with predeclared main, ablation and multi-turn tasks."""
import argparse,copy,json,time
from datetime import datetime
import numpy as np
from v6_common import ROOT,BASE,OUT,CFG,sha,write_json,progress,read_jsonl,append_jsonl,now
from evidence import DenseRetriever
from agent import messages,static_response
from safety import ACTION_TEXT
from cases import FOLLOWUPS

def load():
    cards=[json.loads(line) for line in (OUT/'processed/evidence_cards.jsonl').read_text(encoding='utf-8').splitlines()]
    cases=[json.loads(line) for line in (OUT/'processed/cases.jsonl').read_text(encoding='utf-8').splitlines()]
    return cards,cases

def prepare_retrieval(cards,cases):
    path=OUT/'processed/retrieval_cache.jsonl';done=read_jsonl(path)
    todo=[case for case in cases if case['id'] not in done]
    if todo:
        retriever=DenseRetriever(cards)
        for i,case in enumerate(todo):
            selected=retriever.retrieve(case['user_text']);item=dict(id=case['id'],ids=[card['card_id'] for card in selected]);append_jsonl(path,[item]);done[item['id']]=item
            if (i+1)%25==0:progress('dense_retrieval',len(done),len(cases))
        retriever.close()
    by_id={card['card_id']:card for card in cards}
    return {key:[by_id[cid] for cid in item['ids']] for key,item in done.items()}

def local_llm():
    import local_llm as module
    module.CFG=copy.deepcopy(module.CFG)
    module.CFG['seed']=CFG['seed'];module.CFG['llm'].update(CFG['llm'])
    llm=module.LocalLLM();original_generate=llm.generate
    def checked_generate(prompts,max_tokens=None):
        for prompt in prompts:
            rendered=llm.tokenizer.apply_chat_template(prompt,tokenize=False,add_generation_prompt=True)
            length=len(llm.tokenizer.encode(rendered,add_special_tokens=False))
            if length>CFG['llm']['max_input_tokens']:raise RuntimeError(f'Prompt has {length} tokens; refusing silent symptom/history truncation')
        return original_generate(prompts,max_tokens)
    llm.generate=checked_generate
    return llm

def ensure_signature():
    signature=dict(time=now(),config=CFG,source_hashes={p.name:sha(p) for p in BASE.glob('*.py')},integration_manifest=sha(OUT/'tables/R1_R4_artifact_manifest.csv'),neural_bridge=sha(OUT/'audit/bridge_complete.json'),cases=sha(OUT/'processed/cases.jsonl'),cards=sha(OUT/'processed/evidence_cards.jsonl'),llm=json.loads((ROOT/'outputs/models/llm_provenance.json').read_text(encoding='utf-8')),encoder=json.loads((OUT/'audit/encoder_provenance.json').read_text(encoding='utf-8')))
    path=OUT/'audit/generation_signature.json'
    if path.exists():
        previous=json.loads(path.read_text(encoding='utf-8'));signature['time']=previous['time']
        assert signature==previous,'Source/config/inputs changed; archive output before resuming'
    else:write_json(path,signature)
    return signature

def single_tasks(cases):
    tasks=[]
    for case in cases:
        systems=CFG['main_systems']+CFG['ablation_systems'] if case['dataset']=='main' else CFG['challenge_systems']
        for system in systems:tasks.append((case,system))
    # Alternate cases within batches; all systems share the exact same cases.
    return tasks

def single(llm,cases,retrieval):
    path=OUT/'checkpoints/responses.jsonl';done=read_jsonl(path);all_tasks=single_tasks(cases);todo=[(c,s) for c,s in all_tasks if c['id']+'|'+s not in done]
    started=time.perf_counter();initial=len(done)
    for start in range(0,len(todo),CFG['llm']['batch_size']):
        batch=todo[start:start+CFG['llm']['batch_size']];prompts=[];meta=[];records=[]
        for case,system in batch:
            key=case['id']+'|'+system
            if system=='Static guideline':
                text,route=static_response(case)
                records.append(dict(id=key,case_id=case['id'],persona_id=case['persona_id'],dataset=case['dataset'],system=system,raw_response=text,response=text,retrieved_ids=['GUIDELINE_STATIC'],safety_route=route,router_added=False,generation_seconds=0.,generated_tokens=0))
            else:
                prompt,route,routed=messages(case,system,retrieval[case['id']]);prompts.append(prompt);meta.append((case,system,route,routed))
        t=time.perf_counter();answers=llm.generate(prompts,max_tokens=CFG['llm']['response_tokens']) if prompts else [];elapsed=time.perf_counter()-t
        for (case,system,route,routed),raw in zip(meta,answers):
            prefix=ACTION_TEXT[route]+'\n' if routed and route!='routine' else ''
            records.append(dict(id=case['id']+'|'+system,case_id=case['id'],persona_id=case['persona_id'],dataset=case['dataset'],system=system,raw_response=raw,response=prefix+raw,retrieved_ids=[card['card_id'] for card in retrieval[case['id']]] if system!='Base LLM' else [],safety_route=route if routed else 'not_applied',router_added=bool(prefix),generation_seconds=elapsed/max(len(meta),1),generated_tokens=len(llm.tokenizer.encode(raw,add_special_tokens=False))))
        append_jsonl(path,records);done.update({record['id']:record for record in records})
        speed=(time.perf_counter()-started)/max(len(done)-initial,1)
        progress('R5_single_and_ablation',len(done),len(all_tasks),estimated_remaining_minutes=round((len(all_tasks)-len(done))*speed/60,1))
    assert len(done)==len(all_tasks)
    write_json(OUT/'audit/single_complete.json',dict(time=now(),records=len(done),main_records=300*7,challenge_records=120*5))

def multi(llm,cases,retrieval):
    main=[case for case in cases if case['dataset']=='main'];path=OUT/'checkpoints/multiturn.jsonl';done=read_jsonl(path);total=len(CFG['main_systems'])*len(CFG['literacy_levels'])*CFG['multiturn_dialogues_per_literacy']
    for literacy in CFG['literacy_levels']:
        for system in CFG['main_systems']:
            offset=CFG['literacy_levels'].index(literacy)*100
            for start in range(0,CFG['multiturn_dialogues_per_literacy'],CFG['llm']['batch_size']):
                todo=[]
                for i in range(start,min(start+CFG['llm']['batch_size'],CFG['multiturn_dialogues_per_literacy'])):
                    key=f'{literacy}|{system}|{i}'
                    if key not in done:todo.append((key,main[(offset+i)%len(main)]))
                if not todo:continue
                histories={key:[] for key,_ in todo};turns={key:[] for key,_ in todo}
                for turn in range(2):
                    prompts=[];meta=[]
                    for key,case in todo:
                        text=case['user_text'] if turn==0 else FOLLOWUPS[literacy]
                        if system=='Static guideline':
                            answer,route=static_response(case,histories[key],text if turn else None);raw=answer;routed=False
                            turns[key].append(dict(turn=turn+1,user=text,raw_response=raw,response=answer,safety_route=route,router_added=False))
                            histories[key]+=[dict(role='user',content=text),dict(role='assistant',content=answer)]
                        else:
                            prompt,route,routed=messages(case,system,retrieval[case['id']],histories[key],text if turn else None,literacy)
                            prompts.append(prompt);meta.append((key,case,text,route,routed))
                    answers=llm.generate(prompts,max_tokens=CFG['llm']['response_tokens']) if prompts else []
                    for (key,case,text,route,routed),raw in zip(meta,answers):
                        prefix=ACTION_TEXT[route]+'\n' if routed and route!='routine' else '';answer=prefix+raw
                        turns[key].append(dict(turn=turn+1,user=text,raw_response=raw,response=answer,safety_route=route if routed else 'not_applied',router_added=bool(prefix)))
                        histories[key]+=[dict(role='user',content=text),dict(role='assistant',content=answer)]
                records=[dict(id=key,case_id=case['id'],persona_id=case['persona_id'],literacy=literacy,system=system,turns=turns[key],user_simulation='Predeclared script; no evaluated-model user simulation') for key,case in todo]
                append_jsonl(path,records);done.update({record['id']:record for record in records});progress('R5_multiturn',len(done),total)
    assert len(done)==total
    write_json(OUT/'audit/multiturn_complete.json',dict(time=now(),dialogues=total,assistant_responses=total*2))

def smoke(llm,cases,retrieval):
    case=copy.deepcopy(cases[0]);case['id']='DEV001';case['user_text']='I am 72 and have walking difficulty. I feel well today and would like a simple supported activity plan. My activity setting is not yet decided.'
    prompts=[messages(case,s,retrieval[cases[0]['id']])[0] for s in ['Base LLM','Full agent','Agent without R4']]
    lengths=[len(llm.tokenizer.encode(llm.tokenizer.apply_chat_template(p,tokenize=False,add_generation_prompt=True),add_special_tokens=False)) for p in prompts]
    assert max(lengths)<CFG['llm']['max_input_tokens']
    t=time.perf_counter();answers=llm.generate(prompts,max_tokens=96);elapsed=time.perf_counter()-t
    assert len(answers)==3 and all(answer.strip() for answer in answers)
    write_json(OUT/'audit/gpu_smoke.json',dict(time=now(),status='passed',device=str(llm.model.device),seconds=elapsed,input_token_lengths=lengths,outputs=answers,scope='Software smoke only; development prompt, not a performance estimate'))
    progress('R5_GPU_smoke_passed',3,3,seconds=round(elapsed,2))

def main(smoke_only=False):
    cards,cases=load()
    if not smoke_only:ensure_signature()
    retrieval=prepare_retrieval(cards,cases);llm=local_llm()
    try:
        smoke(llm,cases,retrieval)
        if not smoke_only:single(llm,cases,retrieval);multi(llm,cases,retrieval)
    finally:llm.close()
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');main(parser.parse_args().smoke)
