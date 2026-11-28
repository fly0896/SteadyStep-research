"""Reuse tested neural training machinery in an isolated process and output directory."""
import argparse,importlib.util
from expand_common import OUT,PARENT,CFG,progress,write_json
from r4_data import data,split
def main(population,target,features,fold,smoke=False):
    spec=importlib.util.spec_from_file_location('v3_neural_training',PARENT/'upgrade_v3/r4_train.py');train=importlib.util.module_from_spec(spec);spec.loader.exec_module(train)
    folder=OUT/'r4_tasks'/f'{population}__{target}'
    for name in ['models','predictions','audit']:(folder/name).mkdir(parents=True,exist_ok=True)
    # Only these process-local bindings change; archived source/config files stay untouched.
    train.OUT=folder;train.CFG=CFG;train.N=CFG['r4'];train.get_data=lambda:data(population,target);train.get_split=split;train.progress=progress
    train.run_job('TabM_PLE',features,fold,smoke)
    if not smoke:
        src=folder/'predictions'/f'{features}__TabM_PLE__fold{fold}.parquet'
        import pandas as pd
        a=pd.read_parquet(src);a=a[a.scenario.eq('observed')].copy();a['population']=population;a['outcome']=target
        a.to_parquet(OUT/'predictions'/f'{population}__{target}__{features}__fold{fold}.parquet',index=False)
        write_json(folder/'audit'/f'complete_{features}_{fold}.json',{'population':population,'outcome':target,'features':features,'fold':fold,'status':'complete'})
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--population',default='age65plus');ap.add_argument('--outcome',default='any_fall');ap.add_argument('--features',default='function23');ap.add_argument('--fold',type=int,default=1);ap.add_argument('--smoke',action='store_true');a=ap.parse_args();main(a.population,a.outcome,a.features,a.fold,a.smoke)
