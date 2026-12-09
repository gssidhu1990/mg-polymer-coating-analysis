"""Reproduce the exploratory evidence synthesis, tables and 600-dpi figures.

Run inside the supplied package, or from the original research workspace.
No new dataset upload and no model fit are required for this analysis.
"""
from pathlib import Path
import json, math, hashlib, itertools
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
OUT=HERE.parent if (HERE.parent/'Data/Mg_Quantity_Audited_P095_Excluded.csv').exists() else HERE.parent/'outputs/Mg_Protection_Transfer_Investigation'
DATA=OUT/'Data'; RESULTS=OUT/'Results'; AUDIT=OUT/'Audit'; FIG=OUT/'Figures'
for p in [RESULTS,AUDIT,FIG]:p.mkdir(exist_ok=True,parents=True)
d=pd.read_csv(DATA/'Mg_Quantity_Audited_P095_Excluded.csv',low_memory=False)
r=d.set_index('Record_ID',drop=False)

def ids(*items):return list(items)
cases=[
 ('P007_CaPCol','P007','CaP/collagen','R00237','R00241',ids('R00251'),ids('R00249'),'Inherited A/B; primary numeric/context recheck pending',False,'Initial PDP time recorded 0.0208 d; not currently reverified.'),
 ('P050_DCPDPLA','P050','DCPD/PLA','R01489','R01491',ids('R01496'),ids('R01498'),'Inherited A/B; primary numeric/context recheck pending',False,'HF-treated reference, not untreated alloy. PDP duration NR; inherited zero is a placeholder.'),
 ('P055_HAPLA','P055','HA/PLA','R01589','R01591',ids('R01619'),ids('R01621'),'Inherited A/B; primary numeric/context recheck pending',False,'PDP duration NR; a second HA/TiO2/PLA H2 value is D-tier and excluded.'),
 ('P082_CS','P082','Chitosan','R02136','R02137',ids('R02142','R02143','R02144'),ids('R02145','R02146','R02147'),'Primary values and timing checked',True,'Published H2-derived rates used as same-table ratios only; absolute conversion not endorsed. Specimen geometry differs across assays.'),
 ('P082_CSZIF','P082','Chitosan/ZIF-8','R02136','R02138',ids('R02142','R02143','R02144'),ids('R02148','R02149','R02150'),'Primary values and timing checked',True,'Published H2-derived rates used as same-table ratios only; absolute conversion not endorsed. Specimen geometry differs across assays.'),
 ('P106_Gel','P106','Dopamine/gelatin/rhBMP-2; 6% porosity','R02699','R02705',ids('R02711'),ids('R02714'),'Primary values and timing checked',True,'Only 6%-porosity bare control is matched. PDP temperature not reported; 37 C belongs to separate immersion test. Pre-immersion is 10 s as published.'),
 ('EXT008_MZS','EXT008','SA/PPy on Mg-Zr-Sr','N008_001','N008_009',ids('N008_004'),ids('N008_012'),'Primary values and timing checked',True,'PDP 1 h; H2 7 d; Hank\'s solution and 37 C both assays. One study contains two alloys, not two studies.'),
 ('EXT008_MZSCe','EXT008','SA/PPy on Mg-Zr-Sr-Ce','N008_005','N008_013',ids('N008_008'),ids('N008_016'),'Primary values and timing checked',True,'PDP 1 h; H2 7 d; Hank\'s solution and 37 C both assays. One study contains two alloys, not two studies.'),
]

def unit_token(u):
    return str(u).lower().replace('µ','u').replace('μ','u').replace(' ','').replace('^','').replace('ml.cm-2','ml/cm2')
def value(x):
    if unit_token(x.Reported_unit)=='log(a/cm2)':return 10**float(x.Reported_value)
    return float(x.Reported_value)
def ratio(bid,cid):
    a,b=r.loc[bid],r.loc[cid]
    assert a.Paper_ID==b.Paper_ID
    assert a.Measured_quantity==b.Measured_quantity
    assert unit_token(a.Reported_unit)==unit_token(b.Reported_unit)
    assert str(a.Is_bare_control).lower()=='y'
    assert str(b.Is_bare_control).lower()=='n'
    assert str(b.Has_polymer_layer).lower()=='y'
    assert a.Substrate_designation==b.Substrate_designation
    assert a.Medium==b.Medium
    assert (pd.isna(a.Time_point_days) and pd.isna(b.Time_point_days)) or np.isclose(a.Time_point_days,b.Time_point_days)
    for col in ['Temperature_C','Initial_pH','Volume_to_area_mL_cm2','Buffer']:
        av,bv=a.get(col),b.get(col)
        if pd.notna(av) and pd.notna(bv):
            if col=='Buffer':assert str(av).casefold()==str(bv).casefold()
            else:assert np.isclose(float(av),float(bv))
    assert value(a)>0 and value(b)>0
    return value(a)/value(b)

rows=[]
for cid,pid,label,pb,pc,hbs,hcs,status,checked,note in cases:
    ip=ratio(pb,pc)
    for hb,hc in zip(hbs,hcs):
        h=ratio(hb,hc); t=float(r.loc[hc,'Time_point_days'])
        rows.append(dict(Case_ID=cid,Paper_ID=pid,Coating=label,
            PDP_bare_Record_ID=pb,PDP_coated_Record_ID=pc,H2_bare_Record_ID=hb,H2_coated_Record_ID=hc,
            PDP_RF=ip,H2_RF=h,Ratio_of_protection_factors=ip/h,Log10_gap=math.log10(ip/h),
            H2_days=t,H2_quantity=r.loc[hc,'Measured_quantity'],
            PDP_days=float(r.loc[pc,'Time_point_days']) if checked else np.nan,
            PDP_recorded_initial_stage=r.loc[pc,'Time_point_days'],
            Primary_source_checked=checked,Primary_time_confirmed=checked,
            Source_status=status,Context_limit=note,DOI=r.loc[pc,'DOI'],
            Primary_URL=r.loc[pc,'Transfer_review_URL'] if checked else 'https://doi.org/'+str(r.loc[pc,'DOI']),
            Missing_cross_assay_temperature=(pd.isna(r.loc[pc,'Temperature_C']) or pd.isna(r.loc[hc,'Temperature_C'])),
            Human_source_adjudication='Pending'))
allpairs=pd.DataFrame(rows)
allpairs.to_csv(DATA/'All_candidate_matched_endpoints.csv',index=False)

def select(min_days=7,earliest=False):
    q=allpairs.loc[allpairs.H2_days.ge(min_days)].sort_values(['Case_ID','H2_days'])
    return q.groupby('Case_ID',sort=False).head(1) if earliest else q.groupby('Case_ID',sort=False).tail(1)

selected=select()
selected.to_csv(RESULTS/'Matched_cross_assay_cases.csv',index=False)
selection=[]
for x in allpairs.itertuples():
    selection.append(dict(Case_ID=x.Case_ID,H2_coated_Record_ID=x.H2_coated_Record_ID,
        H2_days=x.H2_days,Selected_primary_latest_eligible=(x.H2_coated_Record_ID in set(selected.H2_coated_Record_ID)),
        Reason='Latest documented eligible endpoint >=7 days per case; no effect-size-based time choice'))
pd.DataFrame(selection).to_csv(AUDIT/'Endpoint_selection_log.csv',index=False)

def summarize(frame,name,conditional=False):
    a=frame.groupby('Paper_ID').Log10_gap.mean()
    result=dict(Analysis=name,Coating_cases=len(frame),Studies=len(a),
        Equal_study_mean_log10_gap=float(a.mean()) if len(a) else np.nan,
        Equal_study_geometric_ratio=float(10**a.mean()) if len(a) else np.nan,
        Studies_positive=int((a>0).sum()),Studies_negative=int((a<0).sum()),
        CI_low95=np.nan,CI_high95=np.nan,Study_sign_p_two_sided=np.nan,
        Evidence_status='Conditional on inherited source extractions; pending independent primary verification' if conditional else 'Primary numerical and timing checks by AI; independent human adjudication pending',
        Interval_scope='Not calculated: fewer than 5 independent studies')
    if len(a)>=5:
        rng=np.random.default_rng(42)
        b=rng.choice(a.to_numpy(),size=(20000,len(a)),replace=True).mean(axis=1)
        result.update(CI_low95=float(10**np.quantile(b,.025)),CI_high95=float(10**np.quantile(b,.975)),
            Study_sign_p_two_sided=float(binomtest(int((a>0).sum()),int((a!=0).sum()),.5).pvalue),
            Interval_scope='Exploratory equal-study percentile bootstrap, 20,000 draws; conditional on selected studies, observed means and source validity; not a measurement-error or refitting interval')
    return result

checked=selected.loc[selected.Primary_source_checked].copy()
summaries=[summarize(checked,'Primary-source-checked, time-confirmed; latest H2 >=7 d'),
           summarize(selected,'Expanded inherited A/B candidate set; latest H2 >=7 d',True),
           summarize(select(earliest=True).loc[lambda x:x.Primary_source_checked],'Checked sensitivity: earliest H2 >=7 d'),
           summarize(select(14).loc[lambda x:x.Primary_source_checked],'Checked sensitivity: latest H2 >=14 d'),
           summarize(checked.loc[checked.Paper_ID.ne('P082')],'Checked sensitivity: exclude ambiguous absolute-rate conversion source'),
           summarize(checked.loc[checked.H2_quantity.eq('H2_cumulative')],'Checked sensitivity: raw cumulative hydrogen only')]
summary=pd.DataFrame(summaries);summary.to_csv(RESULTS/'Study_level_sensitivity_summary.csv',index=False)
study=selected.groupby('Paper_ID').agg(Coating_cases=('Case_ID','nunique'),Log10_gap=('Log10_gap','mean'),
    All_values_primary_checked=('Primary_source_checked','all')).reset_index()
study['Ratio_of_protection_factors']=10**study.Log10_gap
study.to_csv(RESULTS/'Independent_study_effects.csv',index=False)
loso=[]
for scope,frame in [('Primary-source-checked',checked),('Expanded provisional',selected)]:
    for pid in frame.Paper_ID.unique():
        s=summarize(frame.loc[frame.Paper_ID.ne(pid)],scope,scope=='Expanded provisional')
        s['Omitted_study']=pid;loso.append(s)
pd.DataFrame(loso).to_csv(RESULTS/'Leave_one_study_out.csv',index=False)

# Time evolution is assessed within the same endpoint only; no common rate
# conversion is assumed. All available positive times are retained.
long=allpairs.loc[allpairs.Paper_ID.eq('P082')].copy()
long.to_csv(RESULTS/'Within_H2_time_series_P082.csv',index=False)
longsummary=[]
for cid,q in long.sort_values('H2_days').groupby('Case_ID'):
    f,l=q.iloc[0],q.iloc[-1]
    longsummary.append(dict(Case_ID=cid,Paper_ID=f.Paper_ID,First_H2_day=f.H2_days,Last_H2_day=l.H2_days,
        First_H2_RF=f.H2_RF,Last_H2_RF=l.H2_RF,Last_to_first_protection=l.H2_RF/f.H2_RF,
        Conclusion='Hydrogen-based relative protection increases across recorded endpoints; cross-assay discrepancy alone is not evidence of coating durability loss.'))
pd.DataFrame(longsummary).to_csv(RESULTS/'Within_H2_change.csv',index=False)

# Companion mass-loss contrast: one study, never pooled with hydrogen.
mass_pdp=ratio('N008_001','N008_009')
z=d.loc[(d.Paper_ID=='EXT008') & d.Measured_quantity.eq('CR_from_mass_loss')]
mb=z.loc[z.Sample_label_in_paper.eq('MZS (Forged)')].iloc[0]
mc=z.loc[z.Sample_label_in_paper.eq('MZS (Coated)')].iloc[0]
massrf=float(mb.Reported_value/mc.Reported_value)
pd.DataFrame([dict(Paper_ID='EXT008',Coating='SA/PPy on Mg-Zr-Sr',PDP_RF=mass_pdp,
    Mass_loss_RF=massrf,Ratio_of_protection_factors=mass_pdp/massrf,Days=7,Studies=1,
    Interpretation='Single-study descriptive contrast; no inferential claim')]).to_csv(RESULTS/'Companion_mass_loss_case.csv',index=False)

# Already-published environmental boundary case, not an inferred discovery.
pp=d.loc[(d.Paper_ID=='EXT009') & d.Measured_quantity.eq('H2_cumulative')]
bare=pp.loc[pp.Is_bare_control.eq('Y')].iloc[0]
coat=pp.loc[pp.Is_bare_control.eq('N')].iloc[0]
pd.DataFrame([dict(Paper_ID='EXT009',Coating='PLA on pure Mg, 0 g/L BSA',
    Bare_H2_mL_cm2=bare.Reported_value,Coated_H2_mL_cm2=coat.Reported_value,
    H2_RF=bare.Reported_value/coat.Reported_value,Coated_to_bare_H2=coat.Reported_value/bare.Reported_value,
    Days=7,Attribution='Published finding of Sun et al. (2025), not our novel result',
    Higher_BSA='Authors report inhibition at 3/5 g/L; absolute values not reconstructed from approximate percentages',
    DOI='10.1007/s12598-025-03387-8')]).to_csv(RESULTS/'Published_environment_boundary_case.csv',index=False)

exclusions=[
 ('P025','CA/PEI hydrogen endpoint','Upper bound, not point estimate','H2 coated <8 mL/cm2; legacy 8 must not be treated as mean. Neither exact gap nor sign follows from this bound alone.'),
 ('P037','PAA/GS/HAp hydrogen endpoint','Unresolved duration','Legacy 160 days inconsistent with other extracted axis timings near 160 h; no guessed repair.'),
 ('P049','PCL and nFHA/PCL','Bare control D-tier','Do not promote unverified 1.27 mL/cm2/day control to primary evidence.'),
 ('P055','HA/TiO2/PLA','Hydrogen value D-tier','Do not use extreme protection discrepancy based on an unverified endpoint.'),
 ('P057','PLA/PCL with and without stearic acid','Primary table/time recheck unavailable','Ranking reversal candidates depend on this study; 20.9 versus 21 d not silently merged.'),
 ('P083','Chitosan-containing coatings','Fixed-applied-potential current','Four currents measured at -1.2 V are not corrosion-current estimates; H2 alone remains a different endpoint.'),
 ('EXT001','PCL and PCL/OHF','Early electrochemical context missing','Later HBSS immersion conditions cannot be copied to EIS/PDP.'),
 ('EXT002','3D-printed PLA','Damaged-versus-intact mismatch','Scratched weight-loss specimens differ from intact polarization specimens; old test remains untouched.'),
 ('EXT007','PEO/PCL','Duration below threshold','Hydrogen test reaches 144 h (6 d), below declared 7-day threshold; no curve digitization performed.'),
 ('EXT009','PHB/PLA protein series','No Tafel icorr','Applied +0.25 V chronoamperometry is not corrosion current; use published environment boundary case only.'),
 ('EXT010','PEI/Si/HA spray and one-pot','Conflicting test conditions','Methods: 7 d at 37 C; Results: 13 d at room temperature. Raw numbers preserved; timed cross-assay comparison quarantined.')]
exc=pd.DataFrame(exclusions,columns=['Paper_ID','System','Exclusion_reason','Detail'])
exc.to_csv(AUDIT/'Critical_case_exclusions.csv',index=False)
review=exc.copy();review['Decision']='Pending';review['Corrected_value']='';review['Primary_locator']='';review['Reviewer']='';review['Review_date']=''
review.to_csv(AUDIT/'Independent_source_review_template.csv',index=False)

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
def save(fig,name):
    fig.savefig(FIG/(name+'.png'),dpi=600,bbox_inches='tight')
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(FIG/(name+'.svg'),bbox_inches='tight');plt.close(fig)
q=selected.sort_values(['Primary_source_checked','Paper_ID','Case_ID'],ascending=[False,True,True]).reset_index(drop=True)
fig,ax=plt.subplots(figsize=(10.2,5.1))
for i,z in q.iterrows():
    ax.plot([z.H2_RF,z.PDP_RF],[i,i],color='#aab3bf',lw=2)
    filled=bool(z.Primary_source_checked)
    ax.scatter(z.H2_RF,i,s=45,marker='o',facecolors='#087e8b' if filled else 'white',edgecolors='#087e8b',zorder=3)
    ax.scatter(z.PDP_RF,i,s=45,marker='D',facecolors='#b74803' if filled else 'white',edgecolors='#b74803',zorder=3)
ax.scatter([],[],marker='D',color='#b74803',label='Polarization protection factor')
ax.scatter([],[],marker='o',color='#087e8b',label='Hydrogen protection factor')
ax.set(xscale='log',xlabel='Bare/coated ratio within the same measurement; larger = greater protection',
    yticks=range(len(q)),yticklabels=[f'{z.Paper_ID}: {z.Coating} ({z.H2_days:g} d H2)' for z in q.itertuples()])
ax.axvline(1,color='gray',ls=':',lw=.8);ax.invert_yaxis();ax.legend(loc='lower right',frameon=False)
ax.set_title('Protection magnitudes differ across assays\nFilled: primary checked; open: inherited extraction pending recheck',loc='left',fontsize=11)
fig.tight_layout();save(fig,'F1_Cross_assay_protection')

fig,ax=plt.subplots(figsize=(7.1,3.9))
for label,q in long.groupby('Coating'):
    color='#087e8b' if label=='Chitosan' else '#7048a5'
    ax.plot(q.H2_days,q.H2_RF,'o-',label=label+'; hydrogen',color=color)
    ax.axhline(q.PDP_RF.iloc[0],ls='--',color=color,lw=1,label=label+'; polarization at 1 h')
ax.set(xticks=[5,10,15],xlabel='Hydrogen immersion endpoint (days)',ylabel='Bare/coated protection factor',ylim=(0,5.8))
ax.legend(frameon=False,fontsize=8,loc='upper left',bbox_to_anchor=(1.01,1));ax.set_title('A cross-assay gap does not establish loss of durability\nP082: same-table hydrogen ratios increase with immersion time',loc='left',fontsize=10)
fig.tight_layout();save(fig,'F2_Time_and_assay_are_distinct')

audit=pd.read_csv(AUDIT/'Field_specific_corrections.csv')
counts=dict(Raw_records=len(d),Raw_studies=d.Paper_ID.nunique(),New_primary_studies=3,New_raw_measurements=32,
    Checked_cross_assay_cases=len(checked),Checked_cross_assay_studies=checked.Paper_ID.nunique(),
    Expanded_candidate_cases=len(selected),Expanded_candidate_studies=selected.Paper_ID.nunique(),
    Audit_field_changes=len(audit),Audit_affected_records=audit.Record_ID.nunique(),
    P095_excluded=not d.Paper_ID.eq('P095').any(),
    High_impact_novelty='Not established: narrow quantitative contribution remains exploratory; no new mechanism, general transfer law or validated clinical coating selector.',
    User_needs_to_rerun=False,Reason='Evidence synthesis already executed; corrected ML replication has a separate execution record.')
(RESULTS/'Investigation_summary.json').write_text(json.dumps(counts,indent=2))
print(json.dumps(counts,indent=2))
print(summary[['Analysis','Coating_cases','Studies','Equal_study_geometric_ratio','CI_low95','CI_high95','Study_sign_p_two_sided']].to_string(index=False))
