"""Interpretation tied to complete contrast families, not selected significant cells."""
import numpy as np
import pandas as pd
from context_common import OUT,CFG,GROUPS,save_table,now
from models import bh
def main():
    tests=pd.read_csv(OUT/'tables/interaction_tests.csv');contrasts=pd.read_csv(OUT/'tables/climate_temperature_contrasts.csv');curves=pd.read_csv(OUT/'tables/climate_response_curves.csv');support=pd.read_csv(OUT/'tables/exposure_support.csv');meaning=pd.read_csv(OUT/'tables/same_temperature_different_context.csv');profiles=pd.read_csv(OUT/'tables/vulnerability_profiles_2023.csv');paired=pd.read_csv(OUT/'tables/activity_vs_participation_joint_tests.csv')
    if 'p' in contrasts:
        for exposure,idx in contrasts.groupby('exposure').groups.items():contrasts.loc[idx,'q_BH_within_exposure_family']=bh(contrasts.loc[idx,'p'])
    save_table(contrasts,'climate_contrasts_with_multiplicity')
    lines=['R3气候情境与活动构成分析：结果和写作边界','生成时间：'+now(),'本轮为已有总体结果之后的探索性扩展；不按显著性挑选气候组或更换主结局。','',
    '一、研究问题调整','R3关注长期气候背景、相对当地常态的温度变化、运动参与及活动构成是否提供不同信息。研究意义还包括识别统一阈值缺乏数据支持的情境。','NOAA九气候区用于区域描述；正式交互模型采用外部1991–2020平均温度三分位背景组，各16州。它们不是个人精确气候类型。','',
    '二、相同绝对温度的当地含义']
    for group in GROUPS:
        a=meaning[meaning.phase.eq('2021-2024')&meaning.climate_group.eq(group)&meaning.absolute30d_temperature_C.eq(25)]
        if len(a):
            r=a.iloc[0];lines.append(f'{group}背景：实际前30天均温约25°C时，相对当地常态的温度异常中位数{r.anomaly_median_C:+.2f}°C（IQR{r.anomaly_q25_C:+.2f}至{r.anomaly_q75_C:+.2f}），n={r.n}、{r.n_states}州。')
    lines+=['该表描述暴露定义，不能据此称更暖或更凉背景的人已适应高温，也不能证明同一温度的临床安全性不同。','', '三、正式交互与时间复核（p和q均完整保留）']
    for r in tests.itertuples():lines.append(f'{r.model}，修饰因素={r.modifier}：p={r.p:.6g}，BH q={r.q_BH:.6g}，{r.n_states}州。')
    lines+=['不以“一组显著、另一组不显著”证明组间不同。交互检验和2025方向/区间需共同判断；未见明确差异时写证据不足。','', '四、主温度异常对比（vs当地常态0°C）']
    for r in contrasts[contrasts.exposure.eq('relative')].itertuples():
        if r.supported:lines.append(f'{r.phase}/{r.climate_group}，异常{r.value:+.0f}°C：OR{r.OR:.3f}（{r.lcl:.3f}–{r.ucl:.3f}），名义p={r.p:.5g}，家族BH q={r.q_BH_within_exposure_family:.5g}。')
        else:lines.append(f'{r.phase}/{r.climate_group}，异常{r.value:+.0f}°C：数据支持不足，不报告外推效应。')
    lines+=['', '五、参与与方式构成的正式联合比较']
    for r in paired.itertuples():lines.append(f'{r.climate_group}，异常{r.comparison_anomaly_C:+.0f}°C，{r.contrast}：两种结局的概率变化之差{r.difference_in_changes_pp:+.2f}个百分点（{r.lcl_pp:+.2f}至{r.ucl_pp:+.2f}），p={r.p:.5g}，q={r.q_BH:.5g}。')
    lines+=['这不是同一个人的前后行为变化；主要报告类型不等于实际户外场所，不能据此宣称室内替代或适应机制已成立。','', '六、跨气候背景的健康脆弱人群画像（未调整描述）']
    for group in GROUPS:
        for burden,walk,label in [('0',0,'无记录慢病且无行走困难'),('2+',1,'多病>=2且有行走困难')]:
            q=profiles[profiles.climate_group.eq(group)&profiles.burden.astype(str).eq(burden)&profiles.walking_difficulty.eq(walk)]
            values=[]
            for outcome,label2 in [('exercise','一般运动参与'),('strength_ge2','力量训练每周频次>=2')]:
                a=q[q.outcome.eq(outcome)]
                if len(a):
                    r=a.iloc[0];values.append(f'{label2}：{r.weighted_probability*100:.1f}%（{r.lcl*100:.1f}–{r.ucl*100:.1f}%）')
            lines.append(group+'背景，'+label+'：'+'；'.join(values)+'。')
    lines+=['画像可为服务优先对象提供描述依据，不把疾病/功能的组间差异归因于气候。','', '七、论文和智能体可以怎样使用','R3可呈现“气候背景—当地异常—活动构成—脆弱人群”的分析框架。全国总体弱关联保留；区域差异只按完整检验和复核证据表述。','智能体可结合所在地长期气候、当前天气偏离程度、官方预警、行动能力和实际活动场所，给出需讨论的时段/地点/活动备选。具体安全阈值仍须来自权威指南和预警，不从本研究观察曲线直接生成临床禁忌。','若异质性或活动构成差异不明确，合理结论是现有州级/回顾数据不足以支持单一温度规则，需更细地理、真实活动场所和纵向资料；不能把未检测到关联写成极端天气安全。','专家评分、真实社区效果、个体天气—损伤链均未验证。','', '主要文件','climate_contrasts_with_multiplicity.csv：完整对比及支持状态。','interaction_tests.csv：正式交互与BH校正。','activity_probability_changes.csv：相同完整样本的概率变化。','activity_vs_participation_joint_tests.csv：相关结局的正式差异比较。','vulnerability_profiles_2023.csv：健康群体画像。','state_climate_context.csv和exposure_support.csv：气候背景和数据覆盖。','figures/：190mm、Arial、600dpi的PDF和PNG。']
    (OUT/'R3_气候情境分析说明.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
if __name__=='__main__':main()
