"""Raw-year rebuild of corrected and legacy product definitions plus keyword sensitivity."""
import re
import numpy as np
import pandas as pd
from common import DATA,OUT,progress,save_table,write_frame,frame,json_write

# Explicit active sport / exercise codes, checked against the supplied CPSC comparability table.
# 5045 e-bikes introduced 2024; 5046 covers mixed power-assisted cycles and is sensitivity only.
PRIMARY_CODES={1200,1205,1206,1207,1208,1211,1212,1215,1217,1233,1235,1239,1257,1258,1261,1264,1266,1267,1269,1270,1272,1273,1274,1275,1276,1278,1279,1282,1283,1295,1299,3200,3202,3216,3217,3222,3234,3235,3236,3245,3254,3255,3256,3257,3260,3261,3265,3272,3274,3276,3277,3278,3282,3283,3284,3297,3299,5030,5031,5032,5033,5034,5038,5040,5041,5045}
KEYWORDS=r'\b(?:exercis\w*|work\s?out|jogg\w*|runn?ing|walk(?:ing|ed)?|hiking|hike|bicycl\w*|cycling|bike|gym|treadmill|elliptical|weight\s?lift\w*|aerobic\w*|swim\w*|tennis|golf|yoga|tai\s?chi|pickle\s?ball|soccer|basketball|baseball|softball|ski\w*|skat\w*|garden\w*|yard\s?work)\b'
SCENES={'Cycling':{5033,5040,5045,3202},'Exercise equipment':{3265,3277},'Ball / racket sports':{1205,1206,1208,1211,1212,1215,1257,1266,1267,1269,1276,1279,1282,1295,3222,3234,3235,3236,3245,3256,3261,3272,3276,3282,3284,5032,5034,5041},'Winter / skating sports':{1217,1273,1274,1299,3216,3217,3255,3283,3297,5031},'Water sports':{1261,1264,1275,1278,3200,3274},'Other sports':PRIMARY_CODES}

def scene_for(row):
    ps={int(row[c]) for c in ['Product_1','Product_2','Product_3'] if pd.notna(row[c])}
    for scene,codes in SCENES.items():
        if scene!='Other sports' and ps&codes:return scene
    if re.search(r'\b(?:garden\w*|yard\s?work)\b',row['narrative'],re.I):return 'Gardening'
    if 3299 in ps and re.search(r'\b(?:walk\w*|jog\w*|runn?ing|hiking|hike)\b',row['narrative'],re.I):return 'Walking / running'
    if 3299 in ps or 3278 in ps:return 'Other exercise / dance'
    return 'Other sports'

def main():
    roster=[];older=[];qa=[]
    for year in range(2019,2026):
        ck=OUT/'checkpoints'/f'neiss_raw_older_{year}.parquet'
        rc=OUT/'checkpoints'/f'neiss_roster_{year}.parquet'
        progress('prepare_neiss_raw',year-2019,7,str(year))
        if ck.exists() and rc.exists():
            d=pd.read_parquet(ck);rs=pd.read_parquet(rc)
        else:
            tsv=DATA/'neiss'/f'neiss{year}.tsv'
            path=tsv if tsv.exists() else DATA/'neiss'/f'neiss{year}.xlsx'
            allrows=pd.read_csv(path,sep='\t',low_memory=False,dtype=str) if tsv.exists() else pd.read_excel(path,engine='calamine',dtype=str)
            allrows.columns=allrows.columns.str.strip().str.replace(' ','_')
            allrows['year']=year
            for c in ['Age','Weight','Disposition','Body_Part','Body_Part_2','Sex','Product_1','Product_2','Product_3','PSU']:
                allrows[c]=pd.to_numeric(allrows[c],errors='coerce') if c in allrows else np.nan
            rs=allrows[['year','Stratum','PSU']].drop_duplicates().rename(columns={'Stratum':'stratum','PSU':'psu'})
            rs['psu']=rs.psu.astype(int).astype(str);rs['stratum']=rs.stratum.astype(str)
            d=allrows.loc[allrows.Age.between(65,120)].copy()
            d.to_parquet(ck,index=False);rs.to_parquet(rc,index=False)
            del allrows
        roster.append(rs);older.append(d)
        qa.append({'year':year,'n65_all_products':len(d),'hospital_psus':len(rs)})
    full=pd.concat(older,ignore_index=True)
    full['narrative']=full.Narrative_1.fillna('').astype(str)
    if 'Narrative_2' in full:full['narrative']=full.narrative+' '+full.Narrative_2.fillna('').astype(str)
    p=full[['Product_1','Product_2','Product_3']]
    full['primary']=p.isin(PRIMARY_CODES).any(axis=1)
    full['legacy_primary']=p.isin(set(range(1200,1300))|set(range(3200,3300))|{5040,5033,5034}).any(axis=1)
    full['keyword']=full.narrative.str.contains(KEYWORDS,case=False,regex=True)
    full['sensitivity_union']=full.primary|full.keyword|p.isin([5046]).any(axis=1)
    d=full.loc[full.primary|full.legacy_primary|full.sensitivity_union].copy().reset_index(drop=True)
    d['date']=pd.to_datetime(d.Treatment_Date.astype(str),format='mixed',errors='coerce')
    # Excel date strings and tabular date formats share this parser; explicit failures are fatal.
    assert d.date.notna().all()
    assert (d.year==d.date.dt.year).all()
    d['case_id']=d.CPSC_Case_Number.astype(str)
    assert not d.duplicated(['year','case_id']).any()
    d['weight']=d.Weight
    assert d.weight.gt(0).all()
    d['stratum']=d.Stratum.astype(str);d['psu']=d.PSU.astype(int).astype(str)
    d['hospitalized']=np.where(d.Disposition.isin([0,9])|d.Disposition.isna(),np.nan,d.Disposition.isin([2,4]).astype(float))
    d['head']=((d.Body_Part==75)|(d.Body_Part_2==75)).astype(float)
    # Code 79 is lower trunk (including hip); it is not a specific hip fracture endpoint.
    d['hip_region']=((d.Body_Part==79)|(d.Body_Part_2==79)).astype(float)
    d['scene']=d.apply(scene_for,axis=1)
    d['rule_fall']=d.narrative.str.contains(r'\b(?:fall|fell|falling|tripp\w*|slipp\w*)\b',case=False,regex=True)
    d['rule_collision']=d.narrative.str.contains(r'\b(?:collid\w*|collision|struck|hit|crash\w*)\b',case=False,regex=True)
    d['rule_overexertion']=d.narrative.str.contains(r'\b(?:overexert\w*|overuse|strain\w*|lift\w*)\b',case=False,regex=True)
    d['rule_heat']=d.narrative.str.contains(r'\b(?:heat\s?(?:stroke|exhaustion|illness)|overheat\w*|dehydrat\w*)\b',case=False,regex=True)
    d['rule_ebike']=d.narrative.str.contains(r'\b(?:e[- ]?bike|electric\s+(?:bike|bicycle))\b',case=False,regex=True)|d[['Product_1','Product_2','Product_3']].isin([5045]).any(axis=1)
    write_frame(d,'neiss_candidates');write_frame(pd.concat(roster,ignore_index=True),'neiss_roster')
    save_table(pd.DataFrame(qa),'neiss_raw_source_qa')
    save_table(d.groupby('year').agg(primary=('primary','sum'),legacy=('legacy_primary','sum'),keyword=('keyword','sum'),union=('sensitivity_union','sum')).reset_index(),'neiss_definition_counts')
    json_write(OUT/'audit/neiss_definition_amendment.json',{'primary_codes':sorted(PRIMARY_CODES),'legacy_definition':'1200–1299,3200–3299,5033,5034,5040; retains unrelated products','classification':'Product context candidates; explicit code selection, with narrative-assisted scenes; not professionally adjudicated exercise events','hip_endpoint':'Lower trunk including hip, code79; not hip-specific or hip fracture','heat_definition':'Heat illness/dehydration phrases; syncope/collapse alone are not classified as heat','new_2024_codes':'5045 e-bikes primary,5046 mixed powered cycles sensitivity only','gardening':'No single specific exercise product code; keyword sensitivity captures gardening across all products'})

if __name__=='__main__':main()
