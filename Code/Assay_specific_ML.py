"""Descriptive endpoint breakdown of existing, held-study-out predictions.

No refitting, retuning, subgroup-based model selection or new external test.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
HERE=Path(__file__).resolve().parent
OUT=HERE.parent if (HERE.parent/'Results/Corrected_ML').exists() else HERE.parent/'outputs/Mg_Protection_Transfer_Investigation'
ML=OUT/'Results/Corrected_ML'
pred=pd.read_csv(ML/'tables/E2_internal_point_predictions.csv')
meta=pd.read_csv(ML/'data/development_log10_CR.csv')
pred=pred.merge(meta[['Record_ID','Measurement_family']],on='Record_ID',validate='many_to_one')
rows=[];contrasts=[]
for (task,family),subset in pred.loc[pred.Task.isin(['log10_CR','log10_RF'])].groupby(['Task','Measurement_family']):
    for name,g in subset.groupby('Model'):
        metrics=[];by=[]
        for seed,z in g.groupby('Seed'):
            weights=1/z.Group_ID.map(z.Group_ID.value_counts())
            metrics.append((np.average(abs(z.Observed-z.Predicted),weights=weights),
                r2_score(z.Observed,z.Predicted,sample_weight=weights)))
        rows.append(dict(Task=task,Measurement_family=family,Model=name,
            Records=g.Record_ID.nunique(),Studies=g.Group_ID.nunique(),Seeds=g.Seed.nunique(),
            Study_weighted_MAE=float(np.mean([v[0] for v in metrics])),
            Study_weighted_R2=float(np.mean([v[1] for v in metrics])),
            Scope='Descriptive breakdown of predictions from mixed-assay training; not separately trained endpoint models'))
    base=subset.loc[subset.Model.eq('Context')].copy()
    base['Context_error']=abs(base.Observed-base.Predicted)
    for name,g in subset.groupby('Model'):
        if name=='Context':continue
        z=g.merge(base[['Seed','Record_ID','Context_error']],on=['Seed','Record_ID'],validate='one_to_one')
        z['Increment']=z.Context_error-abs(z.Observed-z.Predicted)
        a=z.groupby(['Group_ID','Seed']).Increment.mean().groupby('Group_ID').mean()
        lo=hi=np.nan
        if len(a)>=5:
            rng=np.random.default_rng(42);b=rng.choice(a.to_numpy(),(20000,len(a)),replace=True).mean(axis=1)
            lo,hi=np.quantile(b,[.025,.975])
        contrasts.append(dict(Task=task,Measurement_family=family,Model=name,Studies=len(a),
            MAE_improvement_over_context=a.mean(),Low95=lo,High95=hi,
            Scope='Exploratory nominal study-bootstrap interval, conditional on existing predictions; no multiplicity-adjusted test or confirmatory subgroup claim'))
pd.DataFrame(rows).to_csv(OUT/'Results/Assay_specific_ML_descriptive.csv',index=False)
pd.DataFrame(contrasts).to_csv(OUT/'Results/Assay_specific_ML_coating_increment.csv',index=False)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
table=pd.DataFrame(rows)
fig,axes=plt.subplots(1,2,figsize=(9.7,3.6),sharex=True)
families=['polarization','hydrogen evolution','mass loss']
for ax,task,title in zip(axes,['log10_CR','log10_RF'],['Absolute reported/converted rate','Matched protection factor']):
    q=table.loc[table.Task.eq(task)]
    for i,family in enumerate(families):
        z=q.loc[q.Measurement_family.eq(family)].set_index('Model')
        for model,offset,color in [('Context',-.10,'#087e8b'),('Hybrid_CBXGB',.10,'#b74803')]:
            ax.scatter(z.loc[model,'Study_weighted_R2'],i+offset,color=color,s=35,label=model if i==0 else None)
    labels=[]
    for family in families:
        z=q.loc[q.Measurement_family.eq(family)&q.Model.eq('Context')].iloc[0]
        labels.append(f'{family}\n{int(z.Records)} records, {int(z.Studies)} studies')
    ax.set(yticks=range(3),yticklabels=labels,xlabel='Study-weighted R²',title=title,xlim=(-.65,.4))
    ax.axvline(0,ls=':',color='gray',lw=.8);ax.invert_yaxis();ax.spines[['top','right']].set_visible(False)
axes[1].legend(frameon=False,fontsize=8,loc='lower right')
fig.suptitle('Mixed-assay model performance does not establish accurate immersion predictions',fontsize=10)
fig.tight_layout();(OUT/'Figures').mkdir(exist_ok=True)
for ext in ['png','pdf','svg']:fig.savefig(OUT/'Figures'/('F3_Endpoint_specific_prediction.'+ext),dpi=600,bbox_inches='tight')
plt.close(fig)
print(pd.DataFrame(rows).loc[lambda x:x.Model.isin(['Context','Hybrid_CBXGB'])].to_string(index=False))
