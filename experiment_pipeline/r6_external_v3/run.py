"""R6 retrospective external applicability analysis; never trains on test data.

Inputs remain in the existing private result folders. Only aggregate results,
figures, protocol, and code are written to the output folder.  Run with --figures
to redraw existing aggregate tables using the central figure configuration.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import shutil
import zipfile

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent.parent
CONFIG = json.loads((BASE / 'analysis_config.json').read_text(encoding='utf-8'))
OUT = ROOT / CONFIG['output_directory']
V1 = ROOT / CONFIG['v1_directory']
V2 = ROOT / CONFIG['v2_directory']


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding='utf-8')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def progress(stage, **kwargs):
    record = {'time': now(), 'stage': stage, **kwargs}
    save_json(OUT / 'progress.json', record)
    print(json.dumps(record, ensure_ascii=False), flush=True)


def table(frame, filename):
    frame.to_csv(OUT / 'tables' / f'{filename}.csv', index=False,
                 encoding='utf-8-sig')


class Allocation:
    """Exact budget ranking, with random tie breaking in expectation.

    Whole communities are resampled. Each replicate re-estimates the score
    cutoff using scores only, preserving the same fraction of the resampled
    population. The final boundary score is selected fractionally when tied;
    this is the expectation of uniform random tie breaking, not a fractional
    clinical intervention. Intervals condition on the existing fitted models.
    """
    def __init__(self, y, score):
        self.order = np.argsort(-np.asarray(score), kind='stable')
        self.y = np.asarray(y, float)[self.order]
        self.score = np.asarray(score)[self.order]
        self.starts = np.r_[0, np.flatnonzero(np.diff(self.score) != 0) + 1]

    def evaluate(self, weights, fractions):
        w = np.asarray(weights, float)[self.order]
        mass = np.add.reduceat(w, self.starts)
        events = np.add.reduceat(w * self.y, self.starts)
        count = mass.sum()
        total_events = events.sum()
        cumulative_mass = np.cumsum(mass)
        cumulative_events = np.cumsum(events)
        values = []
        for fraction in fractions:
            budget = min(float(math.ceil(fraction * count)), count)
            boundary = min(np.searchsorted(cumulative_mass, budget, side='left'),
                           len(mass) - 1)
            before_mass = cumulative_mass[boundary - 1] if boundary else 0.0
            before_events = cumulative_events[boundary - 1] if boundary else 0.0
            take = ((budget - before_mass) / mass[boundary]
                    if mass[boundary] else 0.0)
            captured = before_events + take * events[boundary]
            ppv = captured / budget
            capture = captured / total_events
            prevalence = total_events / count
            lift = ppv / prevalence
            remaining = count - budget
            npv = ((count - total_events - budget + captured) / remaining
                   if remaining else np.nan)
            values.append([capture, ppv, lift, npv, captured, budget, budget/count])
        return np.asarray(values)


ALLOCATION_METRICS = ['case_capture', 'PPV', 'lift', 'NPV',
                      'expected_events_selected', 'people_selected',
                      'realized_selected_fraction']


def analysis():
    cohort_path = V2 / 'processed_private' / 'update_cohort.parquet'
    files = [cohort_path] + [V2 / 'predictions_private' / f'OOF_{m}.parquet'
                             for m in CONFIG['models']]
    hashes_before = {str(p.relative_to(ROOT)): sha(p) for p in files}
    save_json(OUT / 'audit' / 'analysis_amendment.json', {
        'recorded_at': now(), 'scope': CONFIG['scope'],
        'newly_added_analysis': 'Resource-constrained ranking and risk quintiles',
        'previous_results_seen': True, 'new_untouched_test_set': False,
        'target_outcomes_used_to_train_frozen_source_models': False,
        'target_outcomes_used_in_existing_local_update_training_folds': True,
        'training_or_model_selection_in_this_script': False,
        'primary_outcome': 'DA022 falls since the verified 2018 interview',
        'population': '2018 age>=65, eligible baseline, alive with observed follow-up and matching interview window',
        'allocation_rule': 'Rank existing scores only; ceil(fraction*N) quota; uniform random boundary tie breaking in expectation',
        'uncertainty': '1000 community bootstrap resamples; scores fixed; quota/cutoff recomputed per resample; not whole-pipeline retraining',
        'risk_quintile_intervals': 'Conditional on observed score-defined quintile boundaries; community bootstrap',
        'deployment_warning': 'Observed-cohort rank cutoffs are descriptive; not independent threshold validation or intervention benefit',
        'new_figure_settings': json.loads((BASE / 'figure_config.json').read_text(encoding='utf-8')),
        'input_sha256': hashes_before,
    })
    d = pd.read_parquet(cohort_path)
    assert d.ID.is_unique and len(d) == 6119 and int(d.y.sum()) == 1365
    assert d.communityID.nunique() == 440
    y = d.y.to_numpy(float)
    unique, gid = np.unique(d.communityID.astype(str), return_inverse=True)
    rng = np.random.default_rng(CONFIG['bootstrap_seed'])
    boot = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)),
                          size=CONFIG['bootstrap_replicates'])
    fractions = np.asarray(CONFIG['allocation_fractions'])
    assert np.all((fractions > 0) & (fractions < 1))
    allocation_rows, strata_rows, samples, point_values = [], [], {}, {}
    checks = {'cohort_size': True, 'event_count': True, 'communities': True}
    for model in CONFIG['models']:
        pred = pd.read_parquet(V2 / 'predictions_private' / f'OOF_{model}.parquet')
        assert pred.ID.is_unique and set(pred.ID) == set(d.ID)
        pred = pred.set_index('ID').loc[d.ID]
        assert np.array_equal(pred.y, y)
        p = pred.p.to_numpy(float)
        assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
        selector = Allocation(y, p)
        point = selector.evaluate(np.ones(len(d)), fractions)
        values = np.stack([selector.evaluate(b[gid], fractions) for b in boot])
        point_values[model], samples[model] = point, values
        low, high = np.quantile(values, [.025, .975], axis=0)
        for i, fraction in enumerate(fractions):
            row = {'model': model, 'nominal_selected_fraction': fraction,
                   'n': len(d), 'events': int(y.sum()), 'prevalence': y.mean(),
                   'validation_scope': ('Frozen-source external validation'
                       if model == 'Frozen12_original' else
                       'Local updating; nested community cross-validation; exploratory')}
            for j, metric in enumerate(ALLOCATION_METRICS):
                row[metric] = point[i, j]
                row[metric+'_lcl'], row[metric+'_ucl'] = low[i, j], high[i, j]
            allocation_rows.append(row)
        # Descriptive score quintiles, separately defined for each model.
        edges = np.quantile(p, np.arange(.2, 1, .2))
        assert len(np.unique(edges)) == 4
        quintile = np.searchsorted(edges, p, side='right') + 1
        for k in range(1, 6):
            keep = quintile == k
            denominator = np.bincount(gid, weights=keep, minlength=len(unique))
            numerator = np.bincount(gid, weights=keep*y, minlength=len(unique))
            bb = (boot @ numerator) / (boot @ denominator)
            interval = np.quantile(bb, [.025, .975])
            strata_rows.append({'model': model, 'risk_quintile': k,
                'n': int(keep.sum()), 'events': int(y[keep].sum()),
                'observed_proportion': y[keep].mean(),
                'observed_lcl': interval[0], 'observed_ucl': interval[1],
                'mean_prediction': p[keep].mean(),
                'score_lower_bound': 0.0 if k == 1 else edges[k-2],
                'score_upper_bound': 1.0 if k == 5 else edges[k-1],
                'scope': 'Post hoc descriptive risk stratification; fixed score boundaries'})
        full = selector.evaluate(np.ones(len(d)), [1.0])[0]
        assert np.isclose(full[0], 1) and np.isclose(full[4], y.sum())
        assert np.all(np.diff(point[:, 0]) >= -1e-12)
        assert np.allclose(point[:, 4] / point[:, 5], point[:, 1])
        checks[model+'_aligned_complete'] = True
        checks[model+'_quota_and_capture_identities'] = True
        progress('resource_allocation', model=model, completed=len(samples),
                 total=len(CONFIG['models']))
    # An analytic tie case verifies expected random boundary selection.
    tied = Allocation([1, 0, 1, 0], [.5, .5, .5, .5]).evaluate(np.ones(4), [.5])[0]
    assert np.allclose(tied[[0, 1, 2, 4, 5]], [.5, .5, 1, 1, 2])
    checks['tie_breaking_expected_allocation'] = True
    allocation = pd.DataFrame(allocation_rows)
    strata = pd.DataFrame(strata_rows)
    table(allocation, 'R6_T04_resource_allocation')
    table(strata, 'R6_T05_risk_quintiles')
    delta = samples['Nested_selected'] - samples['Frozen12_original']
    change = point_values['Nested_selected'] - point_values['Frozen12_original']
    contrasts = []
    for i, fraction in enumerate(fractions):
        row = {'selected_fraction': fraction,
               'comparison': 'Local nested-updated minus frozen-source scores',
               'warning': 'Different training scopes; exploratory paired fixed-score comparison, not a new external test of the updated model'}
        for j, name in enumerate(ALLOCATION_METRICS[:4]):
            row['delta_'+name] = change[i, j]
            row['delta_'+name+'_lcl'], row['delta_'+name+'_ucl'] = np.quantile(delta[:, i, j], [.025, .975])
        contrasts.append(row)
    table(pd.DataFrame(contrasts), 'R6_T06_paired_resource_changes')
    original = pd.read_csv(V2 / 'tables' / 'U04_model_comparison.csv')
    keep = ['Frozen12_original', 'Local12_TabM', 'Transfer12_TabM',
            'Enriched_NoHistory_TabM', 'Enriched_History_TabM',
            'Enriched_History_TabICLv2', 'Nested_selected']
    summary = original[original.model.isin(keep)].copy()
    summary['R6_evidence_scope'] = np.where(summary.model == 'Frozen12_original',
        'Frozen-source external transport; common12 only; not original28',
        'Exploratory local updating with nested community validation; not independent external validation')
    table(summary, 'R6_T02_existing_model_evidence')
    subgroup = pd.read_csv(V2 / 'tables' / 'U06_subgroup_comparison.csv')
    table(subgroup[subgroup.model.isin(CONFIG['models'])], 'R6_T03_subgroup_evidence')
    flow = pd.read_csv(V1 / 'tables' / 'T01_cohort_flow.csv')
    table(flow, 'R6_T01_existing_cohort_flow')
    diagnosis = V2 / 'tables' / 'D09_root_cause_summary.csv'
    if diagnosis.is_file():
        table(pd.read_csv(diagnosis), 'R6_T07_performance_diagnosis')
    table(pd.DataFrame([
        {'priority': 1, 'strategy': '冻结源模型外部验证及透明报告', 'status': '已有真实结果；R6重新组织',
         'anticipated_gain': '明确跨国迁移性能边界，不保证AUROC上升',
         'valid_label': '源模型common12外部迁移评价', 'data_requirement': '当前数据已满足'},
        {'priority': 2, 'strategy': '统一测量定义、时间窗口、结构缺失处理', 'status': '主体已核查；替代映射为事后敏感性',
         'anticipated_gain': '减少测量偏差；严格健康映射AUROC约0.642',
         'valid_label': '事后映射敏感性，不能按最高AUROC挑定义', 'data_requirement': '2018/2020原始问卷和代码本'},
        {'priority': 3, 'strategy': '补充基线功能、心理及既往跌倒信息', 'status': '已完成本地更新与嵌套社区验证',
         'anticipated_gain': '无史50变量AUROC0.663；含史54变量约0.695–0.698',
         'valid_label': '本地更新内部验证，非新模型的独立外部验证', 'data_requirement': '当前2018基线数据已满足'},
        {'priority': 4, 'strategy': '筛查名额约束下的风险富集及亚组报告', 'status': '本次新增；事后探索性分析',
         'anticipated_gain': '说明用途、漏检及资源需求，不改变AUROC',
         'valid_label': '固定预测分数的资源分配评估，无干预效果结论', 'data_requirement': '当前冻结/交叉拟合分数'},
        {'priority': 5, 'strategy': '真实地区留出或内部-外部交叉验证', 'status': '待取得可靠省市/调查点地区映射；本包未执行',
         'anticipated_gain': '检验地区迁移；性能可能下降',
         'valid_label': '回顾性地域留出/内部-外部验证；不是另一个独立国家队列', 'data_requirement': '真实地区标签及各地区足够事件数；不能猜测社区ID前缀'},
        {'priority': 6, 'strategy': '未参与开发的新波次或新队列验证更新模型', 'status': '当前没有对应的未触碰验证样本',
         'anticipated_gain': '为更新模型提供真正新增的独立外部证据',
         'valid_label': '模型/处理流程/阈值先冻结，再独立验证', 'data_requirement': '合法取得的新波次/新队列；先核对基线特征和随访结局'},
        {'priority': 7, 'strategy': '失访与死亡的敏感性分析', 'status': '现有流图和基线比较已完成；加权/死亡扩展尚未执行',
         'anticipated_gain': '评估选择偏倚；不以提高精度为目标',
         'valid_label': '失访加权需明示可交换性/正值性；死亡另行处理', 'data_requirement': '失访机制相关基线变量；死亡模块有效窗口与缺失核查'},
    ]), 'R6_T08_improvement_roadmap')
    # No province/city identity is inferred from anonymized community codes.
    metadata = json.loads((V1 / 'audit' / 'stata_metadata.json').read_text(encoding='utf-8'))
    geographical = {k: [c for c in v.get('columns', []) if any(t in c.lower()
        for t in ['province', 'county', 'city', 'region', 'psu'])]
        for k, v in metadata.items()}
    geographical = {k: v for k, v in geographical.items() if v}
    save_json(OUT / 'audit' / 'geography_audit.json', {
        'reliable_province_city_mapping_available': False,
        'candidate_column_name_search': geographical,
        'limitation': 'Filename/column-name audit did not identify an explicit province/city mapping. Not a proof that every possible encoded variable lacks location information. No geographic model run is claimed.',
        'available_unit': '440 community identifiers; existing grouped community CV is available',
        'community_prefixes_decoded_as_provinces': False})
    hashes_after = {str(p.relative_to(ROOT)): sha(p) for p in files}
    assert hashes_before == hashes_after
    checks['private_inputs_unchanged'] = True
    save_json(OUT / 'audit' / 'verification.json', {
        'time': now(), 'checks': checks, 'all_passed': all(checks.values()),
        'input_sha256': hashes_after,
        'statistical_limits': 'Intervals condition on fixed fitted predictions. No multiplicity-adjusted confirmatory claims; primary performance values reused from the completed v2, not independent evidence.'})
    return allocation


def figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    c = json.loads((OUT / 'figure_config.json').read_text(encoding='utf-8'))
    plt.rcParams.update({'font.family': c['font_family'], 'font.size': c['font_size'],
        'axes.labelsize': c['font_size'], 'xtick.labelsize': c['tick_size'],
        'ytick.labelsize': c['tick_size'], 'legend.fontsize': c['legend_size'],
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.linewidth': c['spine_width'],
        'text.color': c['colors']['text'], 'axes.labelcolor': c['colors']['text'],
        'xtick.color': c['colors']['text'], 'ytick.color': c['colors']['text'],
        'savefig.facecolor': 'white'})
    a = pd.read_csv(OUT / 'tables' / 'R6_T04_resource_allocation.csv')
    s = pd.read_csv(OUT / 'tables' / 'R6_T05_risk_quintiles.csv')
    fig, axes = plt.subplots(1, 2, figsize=(c['width_mm']/25.4, c['height_mm']/25.4))
    fig.subplots_adjust(left=.075, right=.98, top=.86, bottom=.24, wspace=.30)
    ax, bx = axes
    for model in CONFIG['models']:
        q = a[a.model == model].sort_values('nominal_selected_fraction')
        x = q.nominal_selected_fraction.to_numpy()*100
        y = q.case_capture.to_numpy()*100
        ax.plot(x, y, '-o', color=c['colors'][model], linewidth=c['line_width'],
                markersize=c['marker_size'], label=c['legend_labels'][model])
        ax.fill_between(x, q.case_capture_lcl*100, q.case_capture_ucl*100,
                        color=c['colors'][model], alpha=c['confidence_alpha'], linewidth=0)
        t = s[s.model == model].sort_values('risk_quintile')
        bx.errorbar(t.risk_quintile.to_numpy() + (-.055 if model=='Frozen12_original' else .055),
            t.observed_proportion*100,
            yerr=np.vstack([(t.observed_proportion-t.observed_lcl)*100,
                            (t.observed_ucl-t.observed_proportion)*100]),
            color=c['colors'][model], fmt='-o', linewidth=c['line_width'],
            markersize=c['marker_size'], elinewidth=c['error_line_width'],
            capsize=c['error_capsize'])
    ax.plot([0, 50], [0, 50], '--', color=c['colors']['reference'],
            linewidth=1, label='Random selection (expectation)')
    bx.axhline(1365/6119*100, color=c['colors']['reference'], linestyle='--', linewidth=1)
    ax.set(xlabel=c['labels']['allocation_x'], ylabel=c['labels']['allocation_y'],
           xlim=(0, 51), ylim=(0, 76))
    bx.set(xlabel=c['labels']['strata_x'], ylabel=c['labels']['strata_y'],
           xticks=[1,2,3,4,5], xlim=(.7,5.3), ylim=(0,55))
    ax.yaxis.set_major_locator(MultipleLocator(20))
    bx.yaxis.set_major_locator(MultipleLocator(10))
    for letter, axis in zip('ab', axes):
        axis.grid(axis='y', color=c['colors']['grid'], alpha=c['grid_alpha'],
                  linewidth=c['grid_width'])
        axis.set_axisbelow(True)
        axis.text(-.16, 1.08, letter, transform=axis.transAxes,
                  fontsize=c['panel_letter_size'], fontweight='bold')
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.52,.005),
               ncol=1, frameon=False, handlelength=2.2, labelspacing=.4)
    target = OUT / 'figures' / 'R6_Fig1_risk_stratification_and_resource_allocation'
    fig.savefig(target.with_suffix('.pdf'), dpi=c['dpi'])
    fig.savefig(target.with_suffix('.png'), dpi=c['dpi'])
    plt.close(fig)


def protocol_text(a):
    q = float(CONFIG['primary_allocation_fraction_for_exploratory_description'])
    selected = a[np.isclose(a.nominal_selected_fraction, q)].set_index('model')
    old, new = selected.loc['Frozen12_original'], selected.loc['Nested_selected']
    return f'''R6研究方案修订与当前数据分析报告（v3）
生成日期：{now()}

一、此次修订的结论
按研究者的新要求，R6改为“基于中国纵向队列的风险预测外部适用性与本地更新评估”，不开展真实用户研究、问卷招募或社区干预。现有CHARLS已能形成一项真实的跨国家、跨观察窗口迁移评价。要提高研究质量，应先区分模型迁移能力、目标人群更新能力及实际用途，而不是追求单一AUROC达到某个数值。

论文结构建议：R4集中呈现源数据的风险模型开发与内部评价；R6统一呈现CHARLS外部迁移、失败原因、本地更新和适用范围。将已有CHARLS结果移入R6是重新组织论文，不能把同一批受试者同时计为R4和R6两份独立外部证据。原28变量模型与common12可迁移模型并非完全相同。CHARLS不能验证R5生成建议的临床有效性、用户接受度、行为改善或真实使用安全性。

二、队列、时间与结局
以2018年为基线，年龄≥65岁，按现有资格及随访规则纳入6119名有可用随访者，440个社区。2020年DA022为从核实的2018访视至2020访视期间是否跌倒，1365例，观察比例22.31%；实际随访22–28个月，中位24个月。新入组者的终身跌倒问题不与这项随访问题混合。预测变量只能取2018年及之前已知信息，不使用2020功能、自评健康等资料作为2018预测输入。
6980名基线合格者中，457名记录死亡、400名随访状态不明、3名存活但缺健康模块、1名缺结局未进入主分析。因此主分析对应存活且完成可用随访者，不能直接视为所有基线老年人的两年累计发生风险；不把死亡或失访编码为未跌倒。
美国源标签为过去12个月跌倒，CHARLS标签为其后约两年跌倒，且问卷定义存在差异。这是跨观察窗口的迁移检验，不是两个完全同定义风险概率的直接比较。DA024是需医疗处理的跌倒次数，不能冒充所有跌倒次数或直接验证原反复跌倒模型。567例需医疗处理跌倒可作为另列的次要结局研究；这会新增问题，不能用其较好成绩替代任何跌倒的原结论。

三、为什么现有外部表现有限
1. 主要不是已发现的量纲错误。common12只保留年龄一个连续量，年龄单位为岁；未发现整列类别未知或严重年龄冲突。BMI、运动时长和收入未用于这个12变量版本，不能把问题归咎于这些变量的单位。
2. 变量信息减少及测量不等价。原28变量模型包含更多活动、心理健康和功能信息；跨库只有12项可近似对齐。源模型与CHARLS之间自评健康、严重功能障碍、疾病问题表述不同。源与目标健康状况及疾病谱本身也可能不同。
3. 预测窗口及人群变化。美国横断面既往跌倒与中国约两年随访跌倒不同；死亡和失访还带来选择偏倚。公平比较应写清模型版本、结局与人群，不能只比较三个AUROC。
4. 换算法的现有证据不支持大幅跃升。同12输入的本地TabM约0.635、源模型微调约0.636；同54输入的TabICLv2比TabM仅高约0.0033，区间跨0。当前证据更支持补充有效的基线信息。

四、已完成的改进及各自证据身份
冻结源common12：AUROC 0.6339，AUPRC 0.3270，Brier 0.1691。这是现有源模型在CHARLS的外部迁移结果，保留为主外部结果；其source-only身份不等于后续分析方案从未见过目标结果。
本地同12输入TabM：AUROC 0.6350；同12输入迁移微调0.6362。
50项基线特征（不含既往跌倒扩展）：AUROC 0.6634。
54项基线特征（加入既往跌倒、医疗处理跌倒次数、髋部骨折及既往观察窗口）：TabM 0.6950，TabICLv2 0.6983。
内层验证选择模型的主更新流程：AUROC 0.6968（95%CI 0.6806–0.7119），AUPRC 0.3929，Brier 0.1580。五折外层按社区分组，各折内部完成训练、选模型和校准；外层预测不用于选该折模型。已有CHARLS总体结果已用于研究迭代，因此这是探索性的本地更新嵌套内部验证，不能称为新模型的独立外部验证。
同一冻结分数用目标校准数据选择阈值、校准目标特异度80%时，实际敏感度36.5%、特异度79.6%；本地更新对应45.6%、80.5%。只改阈值不会提高同一分数的AUROC。不能把原美国固定阈值下29.2%的敏感度与更新后45.6%的全部差值都归因于模型增强。
自评健康严格映射敏感性结果AUROC约0.642；这是事后定义敏感性，并非找到唯一正确定义。不得因某种映射取得最高AUROC就将其指定为主要定义。

五、本次新增的实际用途分析（真实数据、事后探索）
在全队列固定预测分数中，按分数选取风险最高约20%（{int(old.people_selected)}人），不使用结局决定排名或分数截点。仅在并列边界以均匀随机选取的期望分配名额；当前主要数值可与逐人排名核对。
冻结源模型：覆盖随访跌倒者{old.case_capture:.1%}（95%CI {old.case_capture_lcl:.1%}–{old.case_capture_ucl:.1%}），入选者观察到跌倒的比例{old.PPV:.1%}，相对全队列富集{old.lift:.2f}倍。
本地更新的交叉拟合分数：覆盖{new.case_capture:.1%}（95%CI {new.case_capture_lcl:.1%}–{new.case_capture_ucl:.1%}），入选者观察到跌倒的比例{new.PPV:.1%}，富集{new.lift:.2f}倍。
在相同名额下，新增覆盖约{new.expected_events_selected-old.expected_events_selected:.0f}名已有随访跌倒者；这只是两套预测分数对历史观察结局的排序差异，不是预防了这些跌倒，也不是更新模型新获独立验证。更新模型风险最高20%之外仍有{1-new.case_capture:.1%}的跌倒者，不能把低排名当成无风险。
图中同时展示不同筛查比例的病例覆盖率和风险五分位的观察比例。入选比例是资源限制下的展示参数；这项分析未事先注册，不能把最有利的比例事后指定为确证性主要终点。整体AUROC及失败亚组仍完整保留。
不做用户研究时，这种风险富集分析可说明计算模型在筛查优先级安排方面的潜在用途；不等价于临床净收益、成本效果或干预效果。全体有用随访者中22.3%的跌倒比例也是AUPRC的随机参考，不能用高准确率的全预测阴性作为成功证据。

六、还值得做哪些工作，按优先级排列
A. 当前数据就能完成：保留冻结模型结果，统一预测变量字典及问卷映射；保留不同定义的敏感性；分年龄、性别和既往跌倒报告AUROC、校准及风险富集，并用社区重抽样给出区间。女性原AUROC约0.591、更新约0.658，仍需报告，不能通过排除女性提高整体数值。既往跌倒者内部的区分度也仍有限。
B. 目标数据更新：优先使用已完成的54项基线信息；需要简化收集负担时，可另做预先约定的小型特征版本，但特征筛选、缺失处理及调参必须在内层训练/验证中完成。新结果仍称本地更新验证，所有尝试均保存。不以换更大的神经网络作为主要策略，也不承诺超过0.75或0.80。
C. 地区迁移增强：取得可靠省市或正式调查点地区映射后，按真实地区整组留出；训练、调参与校准仅在其他地区内完成，评价未用于该折拟合的地区。各地区须有足够事件数，汇总平均性能与异质性。当前已知440个社区且已有社区分组验证，但文件名/变量名核查未识别出明确省市映射。本包不声称已完成按省外部验证，不从社区ID前缀猜测省份。若用同队列的地区交叉验证，称回顾性内部-外部/地域留出验证，并披露全队列既有结果已被查看；不能称新增独立队列。
D. 选择偏倚：可进一步分析失访相关因素，并在合理假设下使用观察概率加权作敏感性。死亡需与普通失访分开；不能简单以逆概率加权消除所有偏倚。若尝试使用退出/死亡模块补充跌倒，先核实询问对象、观察起点及缺失。没有可靠跌倒发生时间时不直接套Cox/DeepSurv或声称得到精确两年累积发生率。
E. 真正新增的独立验证：如需证明54变量更新模型能够迁移，应在完成模型、变量、预处理、阈值冻结后，使用尚未参与开发的新波次或另一中国队列。优先通过既有授权渠道取得数据，不要求采集真实用户。应先检查其基线是否有全部必需特征，后续是否有相同时间窗结局；不能默认2020与2018功能题完全相同。新波次若仍是相同受试者，应注明时间外部验证并处理重复受试者相关性，不能称为独立人群队列；不得重复使用同一结局。原6119人的结局已被查看，重新随机切一个“测试集”不能恢复成未触碰的新外部证据。

七、R6的论文结果表与图
R6表1：现有队列纳入/排除流程（真实数据，复用并注明来源）。
R6表2：冻结源模型、本地同输入模型、扩展信息及更新模型的结果，明确两类验证身份。
R6表3：年龄、性别、既往跌倒的分层表现与区间。
R6表4：5%–50%名额的病例覆盖、PPV、NPV、富集倍数及区间（本次新增）。
R6表5：风险五分位观察比例与分数均值（本次新增；不是因果效应）。
R6表6：相同名额下更新与冻结分数的配对差值及区间（事后探索）。
R6表7：低表现原因与已有诊断证据。
R6表8：改进路线、所需数据与证据身份。
R6图1：名额与病例覆盖曲线、风险五分位观察比例，宽190mm、Arial、600dpi PNG及矢量PDF。既有ROC、PR、校准及亚组图位于v2包，可按最终章节编号重新排版，不重复生成证据。

八、统计与可复现说明
本次分析不训练模型，复用既有GPU模型的冻结预测/外层交叉拟合预测。新增运算是CPU社区bootstrap及统计绘图。1000次社区有放回抽样；资源分配每次在重抽样分数上重算名额截点；五分位区间条件于原始五分位边界。所有区间条件于既有已拟合预测，未包含重新训练全过程的不确定性，也未据多种名额做多重比较的确证性推断。主结果为当前样本的未加权结果，社区bootstrap不等同于完整复杂抽样设计方差估计，不能直接宣称代表全国老年人。
数据原始文件、v1/v2预测和队列保持不变；运行前后核对本次读取文件哈希。输出仅含汇总表、图、报告与程序，不输出个人ID或原始数据。输出中的研究方案是查看已有结果后的修订，不标为预注册。

九、可直接参考的论文结果描述
在6119名65岁及以上、完成匹配窗口随访的CHARLS参与者中，1365人报告随访期间跌倒。冻结的源common12模型在中国队列的AUROC为0.634，提示跨国家、跨观察窗口迁移的区分度有限。对相同12项信息进行本地训练或微调未明显提高表现；扩展2018年基线功能、心理及既往跌倒信息后，内层选模型的社区嵌套验证AUROC为0.697。本次事后资源分配分析中，冻结源模型最高风险20%覆盖{old.case_capture:.1%}的随访跌倒者，更新模型交叉拟合分数对应{new.case_capture:.1%}。这些结果支持补充人群相关基线信息并评估当地风险分层用途，同时表明更新模型仍需新的独立数据验证，且不能据此推断建议系统的临床获益。

十、方法学参考（具体用途，不是发表保证）
Riley RD等，BMJ 2024：外部验证同时考察区分度、校准、整体误差及适用人群。
https://www.bmj.com/content/384/bmj-2023-074820
TRIPOD-Cluster，BMJ 2023：聚类资料、地域留出及内部-外部交叉验证的透明报告。
https://www.bmj.com/content/380/bmj-2022-071058
Developing clinical prediction models，BMJ 2024：验证后模型更新及再次评价的区分。
https://www.bmj.com/content/386/bmj-2023-078276.full
'''


def report(a):
    text = protocol_text(a)
    (OUT / 'R6方案修订与外部验证改进报告.txt').write_text(text, encoding='utf-8-sig')
    from docx import Document
    from docx.shared import Inches, Pt
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    doc = Document()
    sec = doc.sections[0]
    sec.header.paragraphs[0].text = 'R6｜CHARLS外部适用性与本地更新｜真实数据汇总 / 事后探索'
    for line in text.splitlines():
        if not line.strip():
            continue
        style = ('Title' if line.startswith('R6研究方案') else
                 'Heading 1' if len(line) > 1 and line[0] in '一二三四五六七八九十' and '、' in line[:3] else 'Normal')
        para = doc.add_paragraph(line, style=style)
        for run in para.runs:
            run.font.name = 'Arial'
            run.font.size = Pt(10 if style == 'Normal' else 13 if style == 'Heading 1' else 17)
            run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    doc.add_page_break()
    doc.add_heading('R6图1：风险富集与筛查名额', 1)
    doc.add_picture(str(OUT / 'figures' / 'R6_Fig1_risk_stratification_and_resource_allocation.png'), width=Inches(6.5))
    doc.add_paragraph('阴影/误差线为社区bootstrap 95%区间。绿色为本地更新的嵌套社区验证，蓝色为冻结源模型的外部迁移评价；两者的证据身份不同。图中筛查名额不表示干预效果。')
    doc.save(OUT / 'R6方案修订与外部验证改进报告.docx')
    # PDF is generated directly so Word installation is unnecessary.
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib import colors
    from xml.sax.saxutils import escape
    pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'))
    style = ParagraphStyle('Chinese', fontName='STSong-Light', fontSize=10,
                           leading=15, alignment=TA_LEFT, textColor=colors.HexColor('#27343D'),
                           wordWrap='CJK', spaceAfter=6)
    heading = ParagraphStyle('ChineseHead', parent=style, fontSize=13, leading=18, spaceBefore=12)
    story = []
    for line in text.splitlines():
        if not line.strip():
            continue
        use = heading if line.startswith('R6研究方案') or (len(line)>1 and line[0] in '一二三四五六七八九十' and '、' in line[:3]) else style
        story.append(Paragraph(escape(line), use))
    story.extend([Spacer(1,12), Image(str(OUT/'figures'/'R6_Fig1_risk_stratification_and_resource_allocation.png'), width=510, height=510*96/190),
                  Paragraph('R6图1：冻结源模型外部迁移与本地更新分开标记；区间条件于既有预测。本图不证明临床获益。', style)])
    SimpleDocTemplate(str(OUT/'R6方案修订与外部验证改进报告.pdf'),
                      leftMargin=42, rightMargin=42, topMargin=40, bottomMargin=40).build(story)
    with pd.ExcelWriter(OUT/'R6外部验证与改进结果表.xlsx', engine='openpyxl') as writer:
        for csv in sorted((OUT/'tables').glob('*.csv')):
            pd.read_csv(csv).to_excel(writer, sheet_name=csv.stem[:31], index=False)
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = 'A2'
            sheet.auto_filter.ref = sheet.dimensions
            for col in sheet.columns:
                col_letter = col[0].column_letter
                width = min(55, max(13, max(len(str(c.value or '')) for c in list(col)[:60])+2))
                sheet.column_dimensions[col_letter].width = width


def package():
    (OUT/'查看进度.bat').write_text('@echo off\nchcp 65001 >nul\npowershell.exe -NoProfile -Command "Get-Content -LiteralPath \'%~dp0progress.json\' -Encoding UTF8"\npause\n', encoding='ascii')
    (OUT/'重新出图.bat').write_text('@echo off\n"%~dp0..\\experiment_pipeline\\.venv\\Scripts\\python.exe" "%~dp0python\\run.py" --figures\npause\n', encoding='ascii')
    (OUT/'后台重新分析.bat').write_text('@echo off\npowershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0python\\start_background.ps1"\npause\n', encoding='ascii')
    for path in BASE.iterdir():
        if path.suffix in ['.py', '.json', '.ps1', '.txt']:
            shutil.copy2(path, OUT / 'python' / path.name)
    guide = '''先读我：R6已改为中国队列外部验证，不开展真实用户研究。
1. 先看“R6方案修订与外部验证改进报告.pdf/docx”。
2. 结果表共8张；T01/T02/T03/T07复用已有真实结果并保留来源，T04/T05/T06为本次真实数据的事后探索性新增分析，T08为后续策略。
3. 0.634是冻结源common12外部迁移；约0.697是本地更新的嵌套社区验证。不能将后者写成独立外部验证。
4. figure_config.json集中设置宽高、Arial、字号、颜色、线宽及600dpi。修改后运行“重新出图.bat”。
5. python/run.py为完整新增分析程序；analysis_config.json可调整bootstrap与筛查名额。程序读取同目录项目既有v1/v2的私有预测，不在本包复制原始个体数据。
6. 双击“查看进度.bat”查看progress.json。双击“后台重新分析.bat”后台重算统计、图、报告；不重新训练GPU模型。输入哈希将核对不变。
7. 本包取代先前R6用户问卷/试点方案的当前执行建议；旧模拟结果包不是本次真实分析结果，也不能写入实证结果。
'''
    (OUT/'先读我.txt').write_text(guide, encoding='utf-8-sig')
    code_zip = OUT/'R6_Python分析程序.zip'
    with zipfile.ZipFile(code_zip, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted((OUT/'python').iterdir()):
            if p.is_file():
                z.write(p, 'python/'+p.name)
    with zipfile.ZipFile(ROOT/'R6_CHARLS外部验证与改进_v3.zip', 'w',
                         compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file() and p.suffix.lower() not in ['.log']:
                z.write(p, str(p.relative_to(ROOT)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--figures', action='store_true')
    args = parser.parse_args()
    for folder in ['tables', 'figures', 'audit', 'python', 'logs']:
        (OUT/folder).mkdir(parents=True, exist_ok=True)
    if not (OUT/'figure_config.json').exists():
        shutil.copy2(BASE/'figure_config.json', OUT/'figure_config.json')
    if args.figures:
        figures()
        print('Figures regenerated from existing aggregate tables.', flush=True)
        return
    progress('starting', scope=CONFIG['scope'])
    a = analysis()
    figures()
    report(a)
    save_json(OUT/'completion.json', {'completed_at': now(), 'status':'completed',
        'new_independent_external_test':False, 'new_training':False,
        'new_analysis':'Risk quintiles and resource allocation on existing predictions',
        'existing_cohort_n':6119, 'events':1365, 'all_analysis_checks_passed':True})
    progress('completed', status='completed')


if __name__ == '__main__':
    main()
