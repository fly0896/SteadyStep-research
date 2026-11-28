"""Direct age-sex standardization with hospital-PSU Taylor variances."""
import numpy as np
import pandas as pd
from scipy.stats import t as tdist
from up_common import OUT,PARENT,save_table,write_json,progress
from common import DATA,frame
from survey import Design

def main():
    d=frame('neiss_candidates');roster=frame('neiss_roster');pop_new=pd.read_csv(PARENT/'outputs/downloads/nc-est2025-agesex-res.csv');pop_old=pd.read_csv(DATA/'raw/census/nc-est2020-agesex-res.csv')
    denominators={};bands=[(65,74),(75,84),(85,100)]
    for year in range(2019,2026):
        pp=pop_old if year==2019 else pop_new
        denominators[year]=np.array([pp.loc[pp.SEX.eq(sex)&pp.AGE.between(lo,hi),f'POPESTIMATE{year}'].sum() for sex in [1,2] for lo,hi in bands],float)
    reference=denominators[2020]/denominators[2020].sum();assert (reference>0).all() and abs(reference.sum()-1)<1e-12
    d['age_band']=pd.cut(pd.to_numeric(d.Age),[64,74,84,120],labels=False);sex=pd.to_numeric(d.Sex,errors='coerce');d['age_sex_cell']=(sex-1)*3+d.age_band
    missing_sex=int((d.primary&~sex.isin([1,2])).sum());annual=[];trends=[];cells=[]
    des=Design(d,by_year=True,roster=roster)
    for scene in ['All']+sorted(d.loc[d.primary,'scene'].unique()):
        for year in range(2019,2026):
            domain=d.primary.to_numpy()&d.year.eq(year).to_numpy()&(True if scene=='All' else d.scene.eq(scene).to_numpy())
            g=np.where(d.age_sex_cell.between(0,5),d.age_sex_cell,0).astype(int);valid=sex.isin([1,2]).to_numpy()
            person_factor=reference[g]/denominators[year][g]*1e5
            influence=d.weight.to_numpy()*domain*valid*person_factor;standardized=float(influence.sum());se=float(np.sqrt(max(des.vcov(influence)[0,0],0)))
            n=int(domain.sum());estimate,rawse=des.total(domain);crude=estimate/denominators[year].sum()*1e5
            suppressed=n<20 or estimate<1200 or se/max(standardized,1e-12)>.33
            annual.append({'scene':scene,'year':year,'n_raw':n,'crude_rate100k':crude,'standardized_rate100k':np.nan if suppressed else standardized,'standardized_se':np.nan if suppressed else se,'lcl':np.nan if suppressed else max(0,standardized-1.96*se),'ucl':np.nan if suppressed else standardized+1.96*se,'suppressed':suppressed,'reference':'2020 Census vintage2025 65+ age-sex population; 6 cells','sex_unknown_excluded_from_standardized':int((domain&~valid).sum())})
            for cell in range(6):
                dom=domain&valid&(g==cell);e,s=des.total(dom);nr=int(dom.sum());sup=nr<20 or e<1200 or (s/e if e else 1)>.33
                cells.append({'scene':scene,'year':year,'sex':cell//3+1,'age_band':['65-74','75-84','85+'][cell%3],'n_raw':nr,'population':denominators[year][cell],'rate100k':np.nan if sup else e/denominators[year][cell]*1e5,'suppressed':sup})
        aa=pd.DataFrame(annual);aa=aa[aa.scene.eq(scene)]
        for exclude2020 in [False,True]:
            q=aa.dropna(subset=['standardized_rate100k','standardized_se']);q=q[q.year.ne(2020)] if exclude2020 else q
            if len(q)<4:continue
            x=np.column_stack([np.ones(len(q)),q.year.to_numpy()-2019]);y=np.log(q.standardized_rate100k);v=(q.standardized_se/q.standardized_rate100k).to_numpy()**2;w=1/np.maximum(v,1e-12);h=x.T@(x*w[:,None]);b=np.linalg.solve(h,x.T@(w*y));cov=np.linalg.inv(h)*max(1,np.sum(w*(y-x@b)**2)/(len(q)-2));s=np.sqrt(cov[1,1]);crit=tdist.ppf(.975,len(q)-2)
            trends.append({'scene':scene,'exclude2020':exclude2020,'annual_change_pct':100*np.expm1(b[1]),'lcl':100*np.expm1(b[1]-crit*s),'ucl':100*np.expm1(b[1]+crit*s),'n_years':len(q),'method':'Age-sex standardized design-variance WLS; annual points; not exercise-exposure incidence'})
    save_table(pd.DataFrame(annual),'R2_age_sex_standardized_rates');save_table(pd.DataFrame(trends),'R2_standardized_trends');save_table(pd.DataFrame(cells),'R2_age_sex_cell_rates')
    write_json(OUT/'audit/R2_standardization.json',{'standard_population_weights':reference.tolist(),'age_bands':bands,'sex_unknown_primary':missing_sex,'population_topcode':'Census AGE100 is100+, NEISS85+ includes up to120','caution':'Age-sex standardized population ED burden, no exercise-session exposure denominator. Original/small-cell suppression retained; null trends retained.'})
    progress('r2_standardization_completed',1,1)
if __name__=='__main__':main()
