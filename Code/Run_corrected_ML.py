"""Audit-driven replication. The previously evaluated external cases are excluded.

This is retrospective development, not another untouched external validation.
Uses the existing model grids, seeds, tree count and nested study folds.
"""
import os, re, json, hashlib, importlib.util
from pathlib import Path
os.environ['MG_IMPORT_ONLY']='1'
os.environ['MPLCONFIGDIR']=str(Path.cwd()/'_mpl_transfer')

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[0]
PACKAGE=ROOT/'outputs/Mg_Protection_Transfer_Investigation'
if (HERE/'Original_model_engine.py').exists():
    ENGINE=HERE/'Original_model_engine.py'; PACKAGE=HERE.parent
else: ENGINE=ROOT/'outputs/Mg_Dataset_Expansion/Code/Frozen_model_experiments.py'
spec=importlib.util.spec_from_file_location('mg_source_corrected_model_engine',ENGINE)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
ACTION=os.environ.get('MG_REPLICATION_ACTION','BENCHMARK').upper()
OUT=PACKAGE/'Results'/('Prospective_Frozen_V2' if ACTION!='BENCHMARK' else 'Corrected_ML')
OUT.mkdir(exist_ok=True,parents=True)
for sub in ['tables','data','models','figures']:(OUT/sub).mkdir(exist_ok=True)
m.OUT=OUT

# Preserve source-confirmed porosity in bare-control matching. The previous
# coarse processing category collapsed 6%, 13%, and 18% porous controls.
original_key=m.condition_key
def condition_key(row,include_sample=False):
    text=str(row.get('Processing_state','')).lower()
    porosity=re.search(r'(\d+(?:\.\d+)?)\s*%\s*porosity',text)
    return original_key(row,include_sample)+(('porosity='+porosity.group(1)) if porosity else '',)
m.condition_key=condition_key

# Recorded initial-stage zero placeholders are useful assay identifiers for
# same-study matching, but are not numerical measurements of elapsed time.
original_matrix=m.input_matrix
def input_matrix(frame,columns):
    x=original_matrix(frame,columns)
    if 'Time_point_days' in columns:
        ambiguous=(frame['Time_point_days'].eq(0)&
            frame['Measurement_family'].eq('polarization'))
        x.loc[ambiguous,'Time_point_days']=float('nan')
    return x
m.input_matrix=input_matrix

source=PACKAGE/'Data/Source_corrected_development_candidates.csv'
raw=m.pd.read_csv(source,low_memory=False)
assert not raw.Paper_ID.isin(['P095','EXT002','EXT007','EXT008','EXT009','EXT010']).any()
cohorts,clean,counts=m.prepare_cohorts(raw)
protocol=dict(Design='Audit-driven retrospective development replication',
    Original_engine_SHA256=hashlib.sha256(ENGINE.read_bytes()).hexdigest(),
    Input_SHA256=hashlib.sha256(source.read_bytes()).hexdigest(),
    Seeds=m.SEEDS,Outer_study_folds=m.OUTER_FOLDS,Inner_study_folds=m.INNER_FOLDS,Trees=m.TREES,
    Source_corrections='See field-specific audit; absolute source-rate ambiguity, fixed-potential currents, censored H2 and unresolved duration excluded.',
    Matching_update='Raw documented porosity distinguishes bare controls',
    Time_update='Unverified polarization initial-stage zeros masked to missing in model inputs',
    External_status='No external evaluation of these updated procedures. Old frozen-v1 test results retained separately, unfavorable results unchanged.',
    Cohort_counts=counts)
(OUT/'Corrected_replication_protocol.json').write_text(json.dumps(protocol,indent=2))
(OUT/'software_versions.json').write_text(json.dumps(m.software_versions(),indent=2))
print(json.dumps(counts),flush=True)

# The paired absolute-rate task is a repeat on the RF cohort, not another
# material outcome. Run the two substantive prediction targets once each.
if ACTION=='BENCHMARK':
    predictions,summary=m.point_benchmark({k:cohorts[k] for k in ['log10_CR','log10_RF']})
elif ACTION=='FREEZE':
    m.PROTOCOL_VERSION='MG-Quantity-Audited-V2-P095-Excluded'
    m.CODE_SIGNATURE=hashlib.sha256(Path(__file__).read_bytes()+ENGINE.read_bytes()).hexdigest()
    # Every already-inspected study, including old tests and hypothesis-driven
    # additions, is embargoed from being described as a new untouched study.
    seen=m.pd.read_csv(PACKAGE/'Data/Mg_Quantity_Audited_P095_Excluded.csv',low_memory=False)
    m.HISTORICAL_LEDGER=list(m.HISTORICAL_LEDGER)+m.data_identity(seen)
    protocol_sha=hashlib.sha256((OUT/'Corrected_replication_protocol.json').read_bytes()).hexdigest()
    m.freeze_models(cohorts,raw,source,protocol_sha)
    m.make_external_template(raw.columns)
    summary=m.pd.DataFrame()
else:
    raise ValueError('MG_REPLICATION_ACTION must be BENCHMARK or FREEZE')
m.save_table('study_boundary_audit',m.BOUNDARIES)
m.save_table('training_only_tuning_log',m.TUNING)
(OUT/'execution_status.json').write_text(json.dumps(dict(Status='COMPLETED',
    Outer_boundary_checks=len(m.BOUNDARIES),External_evaluated=False,
    Frozen_v1_unchanged=True),indent=2))
if not summary.empty:
    print(summary.loc[summary.Model.isin(['Context','Hybrid_CBXGB']),
        ['Task','Model','Records_per_seed','Studies','MAE','R2']].to_string(index=False),flush=True)
