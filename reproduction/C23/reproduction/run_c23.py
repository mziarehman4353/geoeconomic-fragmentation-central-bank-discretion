import os
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
import hashlib, json, zipfile, io, sys, pathlib, joblib, numpy as np, pandas as pd, sklearn
from scipy.special import expit
from sklearn.metrics import average_precision_score,roc_auc_score,f1_score
from pathlib import Path
I=Path(sys.argv[1]); R=Path(sys.argv[2]); R.mkdir(exist_ok=True,parents=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bsha(b):return hashlib.sha256(b).hexdigest()
def save(n,x): (R/n).write_text(json.dumps(x,indent=2,default=lambda v:v.item() if hasattr(v,'item') else str(v),allow_nan=False))
def csv(n,d): d.to_csv(R/n,index=False,compression={'method':'gzip','mtime':0} if n.endswith('.gz') else None)
pins={
'M0H_R4C17_FULL_LOCAL.zip':'56f4f2bb38e6fe7127423ce75c9d4f254f277c5bbc75f64d5375135e7a3a7e66',
'M0H_R4C22_REVIEW.zip':'48f451a5e5e15b29b76132445c69faeb9804282c76eff9fa3f47f89acbecde2a',
'reconciled_monthly_candidate_panel.csv.gz':'af6a893906ac9c25996fa4b93ebc3934f3a7ede0c951d7de3871b2fd813f430c',
'candidate_design_panel.csv.gz':'aeb46644cc64162b7d51b6030e9c2464bcaac7b79cea0a229b0dd9a39140d16d',
'M0H_R4C9_REVIEW.zip':'844e9865042b5e69640dff5c686ecfb93c6e0d395776edc093a78331be736297',
'usmpd_20261221.zip':'0380660997fc82ac090cf7d694fc9613237ffef5f9156a5155c72330d492489e',
'WS_CBPOL_20261221.zip':'d5e434daf521d9d7939554882ca6e5a5c5ead45297360a7b25fe704928be2e0f',
'bis_cbpol_doc_20261221.pdf':'66919c739f2393e854d81000ee02aa8814dfb12ee92a7731f37d43df064b69c8'}
for k,v in pins.items():assert sha(I/k)==v,k
save('source_receipts.json',{'pins':pins,'source_urls':{'usmpd':'https://www.frbsf.org/wp-content/uploads/monetary-policy-surprises.zip?2026-12-18=','cbpol':'https://data.bis.org/static/bulk/WS_CBPOL_csv_col.zip','documentation':'BIS Central bank policy rates documentation, updated 24 September 2026'},'release_acquisition_date':'2026-12-21','vendor_sources':'BIS statistical publisher (national central bank series); SF Fed research database (ME); CEPII BACI + historical macro panel and historical C17 model archive','c22_status':'local historical review authenticated; no new user Colab review inspected'})
z=zipfile.ZipFile(I/'M0H_R4C17_FULL_LOCAL.zip')
manifest=json.loads(z.read('artifact_manifest.json'))
for x in manifest:
 b=z.read(x['path']); assert len(b)==x['bytes'] and bsha(b)==x['sha256'],x['path']
assert set(z.namelist())=={x['path'] for x in manifest}|{'artifact_manifest.json'}
c=json.loads(z.read('config.json')); assert sklearn.__version__=='1.8.0',sklearn.__version__
ids=[c['risk_candidate']]+c['comparators']; macro=c['comparators'][2]; baseline=c['comparators'][0]; keys=['REF_AREA','period','model_id']; vals=['p_down','p_zero','p_up','mean_prediction','gate_prediction']
assert bsha(z.read('frozen_evaluation_protocol.json'))=='ab56803ae482460ba1cd5b9fc0b95075755de94e94b0dcf7b1ccd14ca6f76fae'
assert bsha(z.read('unscored_reserved_predictions.csv.gz'))=='1aff26361d56b75e5ed94e93f187e62faba9aa0459e5f0a68183937a678e2a77'
models={m:joblib.load(io.BytesIO(z.read('models/'+m+'.joblib'))) for m in ids}
def predict(f):
 out=[]
 for mid,obj in models.items():
  mode=mid.split('__')[0]
  if mode=='BASELINE':
   counts=np.array(obj['class_counts']); p=np.repeat(((counts+.5)/(counts.sum()+1.5))[None,:],len(f),axis=0); mu=np.repeat(obj['point'],len(f)); gate=mu.copy()
  else:
   m=obj['models']; x=f[obj['feature_names']]
   if mode=='HURDLE':
    pm=m['move'].predict_proba(x)[:,1]; pu=m['up_given_move'].predict_proba(x)[:,1]; u=np.maximum(0,m['mag_up'].predict(x)); d=np.maximum(0,m['mag_down'].predict(x));p=np.column_stack([pm*(1-pu),1-pm,pm*pu]);mu=p[:,2]*u-p[:,0]*d;gate=np.where(pm<.5,0,np.where(pu>=.5,u,-d))
   elif mode=='DIRECT':
    cl=m['class'].classes_;p0=m['class'].predict_proba(x);p=np.column_stack([p0[:,np.where(cl==j)[0][0]] for j in [-1,0,1]]);mu=m['reg'].predict(x);gate=np.where(p[:,1]>=.5,0,mu)
   elif mode=='ORDERED':
    xx=m['preprocessor'].transform(x);v=m['coefficients'];k=xx.shape[1];eta=xx@v[:k];lo=expit(v[k]-eta);hi=expit(v[k]+np.logaddexp(0,v[k+1])+1e-8-eta);p=np.column_stack([lo,hi-lo,1-hi]);u=m['positive_mean'];d=m['negative_mean'];mu=p[:,2]*u-p[:,0]*d;gate=np.where(p[:,1]>=.5,0,np.where(p[:,2]>=p[:,0],u,-d))
   else:raise ValueError(mode)
  assert np.isfinite(p).all() and np.isfinite(mu).all() and np.isfinite(gate).all() and (p>=0).all() and np.allclose(p.sum(1),1,rtol=0,atol=1e-10)
  q=f[['REF_AREA','period']].copy();q['model_id']=mid;q[vals]=np.column_stack([p,mu,gate]);out.append(q)
 return pd.concat(out,ignore_index=True)
def gz(n):return pd.read_csv(io.BytesIO(z.read(n)),compression='gzip',float_precision='round_trip')
old=gz('unscored_reserved_predictions.csv.gz'); replay=predict(gz('reserved_feature_rows.csv.gz')).merge(old,on=keys,validate='one_to_one',suffixes=('_new','_orig'))
assert len(replay)==len(old)==1640*7
err={k:float((replay[k+'_new']-replay[k+'_orig']).abs().max()) for k in vals};assert max(err.values())<1e-10,err
save('model_replay.json',{'manifest_members':len(manifest),'historical_prediction_rows':len(replay),'maximum_abs_error':err,'model_fits':0,'sklearn':sklearn.__version__})
print('MODEL REPLAY PASS',len(replay),err,flush=True)
# Freeze 2025 event-conditioned validation protocol, no refit, no new comparison selection.
protocol={'start':'2025-01','end':'2025-12','endpoint_last':'2026-01','source_vintage':'2026-12-21 retrospective, not real-time','risk_candidate':ids[0],'comparators':ids[1:],'scopes':['ALL','NON_ASEAN','ASEAN4'],'outcome':'qualified rate(t+1)-qualified rate(t), same instrument segment; +/-1e-8 pp','features':'2024 annual inputs, event-month ME, same instrument t-1 to t-3 rates/changes; retrospective','country_scope':'37 historical jurisdictions, no substitutions; all event months with eligible annual features; AR from Jul 2025 no policy rate, HR pre-existing no local policy rate','score_gate':'Original C17 gate >=200 rows, >=10 jurisdictions and >=20 event months; lower LL and Brier and higher movement AP vs both original comparators; no promotion even if pointwise metrics improve with inadequate support','bootstrap':'paired country and month resampling separately, 1999 draws, seed 2026, descriptive only; especially few common event months','causal':'not identified; no intervention or prevention claim','frozen_object_hash':pins['M0H_R4C17_FULL_LOCAL.zip']}
save('evaluation_protocol.json',protocol);protocol_sha=sha(R/'evaluation_protocol.json')
cols=['REF_AREA','period','baci_code','iso3_candidate','instrument_segment','rate_qualified_pct','monthly_change_qualified_pp','nonpolicy_or_unresolved','L1_repair','L1_hhi','L1_inflation_pct','L1_gdp_growth_pct','L1_exporter_repair_distance','L1_importer_repair_distance','elig_L1_repair90','usmpd_ME']
historical=pd.read_csv(I/'reconciled_monthly_candidate_panel.csv.gz',usecols=cols,low_memory=False,float_precision='round_trip')
assert len(historical)==8436 and historical.REF_AREA.nunique()==37 and not historical.duplicated(['REF_AREA','period']).any()
roster=historical.loc[historical.period.eq('2024-12'),['REF_AREA','baci_code','iso3_candidate','instrument_segment','nonpolicy_or_unresolved']].copy()
assert len(roster)==37 and roster.baci_code.is_unique
ac=['baci_code','year','iso3_candidate','exporter_repair_distance','importer_repair_distance','exporter_repair_share','importer_repair_share','exporter_hhi','importer_hhi','inflation_pct','gdp_growth_pct']
a=pd.read_csv(I/'candidate_design_panel.csv.gz',usecols=ac,low_memory=False,float_precision='round_trip')
assert not a.duplicated(['baci_code','year']).any()
def annual(year):
 t=roster[['REF_AREA','baci_code','iso3_candidate']].merge(a[a.year.eq(year)],on='baci_code',how='left',validate='one_to_one',suffixes=('_old','_annual'))
 assert t.year.notna().all() and t.iso3_candidate_old.eq(t.iso3_candidate_annual).all()
 t['D']=(t.exporter_repair_distance+t.importer_repair_distance)/2;t['hhi']=(t.exporter_hhi+t.importer_hhi)/2;t['inflation']=t.inflation_pct;t['growth']=t.gdp_growth_pct;t['exportD']=t.exporter_repair_distance;t['importD']=t.importer_repair_distance
 t['eligible']=t.exporter_repair_share.ge(.90)&t.importer_repair_share.ge(.90)&t[['D','hhi','inflation','growth']].notna().all(axis=1)
 return t
a23=annual(2023).merge(historical[historical.period.eq('2024-12')],on='REF_AREA',validate='one_to_one')
pairs={'D':'L1_repair','hhi':'L1_hhi','inflation':'L1_inflation_pct','growth':'L1_gdp_growth_pct','exportD':'L1_exporter_repair_distance','importD':'L1_importer_repair_distance'}
ar=[]
for k,v in pairs.items():
 err=float((a23[k]-a23[v]).abs().max()); ar.append([k,v,err,int((a23[k].isna()!=a23[v].isna()).sum())])
 assert np.allclose(a23[k],a23[v],equal_nan=True,rtol=0,atol=1e-10),(k,err)
assert a23.eligible.eq(a23.elig_L1_repair90).all()
csv('annual_input_replay.csv',pd.DataFrame(ar,columns=['new','historical','max_abs_error','missing_mismatch']))
a24=annual(2024);csv('annual_2024_exposure_eligibility.csv',a24)
print('2024 exposure eligible',a24.eligible.sum(),flush=True)
# Preserve shock event months (not zero-filled); quantify historical release drift independently.
with zipfile.ZipFile(I/'usmpd_20261221.zip') as f: shock=pd.read_csv(f.open('mps.csv'))
shock['period']=pd.to_datetime(shock.Date).dt.to_period('M').astype(str)
sm=shock.groupby('period',as_index=False).agg(S=('ME',lambda x:x.sum(min_count=1)),events=('ME','count'))
oldsm=historical[['period','usmpd_ME']].drop_duplicates();assert oldsm.period.is_unique
drift=oldsm.merge(sm,on='period',how='left',validate='one_to_one');drift['new_minus_old']=drift.S-drift.usmpd_ME
csv('shock_vintage_overlap.csv',drift);event=sm[sm.period.str.startswith('2025')&sm.S.notna()].copy();csv('event_months_2025.csv',event)
# Only monthly source columns; preserve original national producer text.
with zipfile.ZipFile(I/'WS_CBPOL_20261221.zip') as f:
 n=f.namelist()[0]; periods=pd.period_range('2024-09','2026-01',freq='M').astype(str).tolist()
 cols=['FREQ','REF_AREA','Reference area','SOURCE_REF','TITLE','COMPILATION','SUPP_INFO_BREAKS']+periods
 b=pd.read_csv(f.open(n),usecols=cols,low_memory=False)
 b=b[b.FREQ.eq('M')&b.REF_AREA.isin(roster.REF_AREA)].copy()
assert len(b)==37 and b.REF_AREA.is_unique
csv('policy_source_metadata.csv',b[[k for k in cols if k not in periods]])
r=b.melt(id_vars=['REF_AREA'],value_vars=periods,var_name='period',value_name='rate_raw')
r['rate_raw']=pd.to_numeric(r.rate_raw,errors='coerce')
over=historical[historical.period.ge('2024-09')][['REF_AREA','period','rate_qualified_pct']].merge(r,on=['REF_AREA','period'],validate='one_to_one');over['difference']=over.rate_raw-over.rate_qualified_pct;csv('rate_vintage_overlap.csv',over)
r=r[r.period.ge('2025-01')].merge(roster[['REF_AREA','instrument_segment','nonpolicy_or_unresolved']],on='REF_AREA',validate='many_to_one')
r['qualification_reason']=np.where(r.nonpolicy_or_unresolved,'HISTORICAL_NONPOLICY','QUALIFIED')
bad=r.REF_AREA.eq('AR')&r.period.ge('2025-07');r.loc[bad,'instrument_segment']+=1;r.loc[bad,'nonpolicy_or_unresolved']=True;r.loc[bad,'qualification_reason']='BIS_DOCUMENTED_NO_POLICY_RATE_FROM_2025_07_10'
r['rate_qualified_pct']=r.rate_raw.where(~r.nonpolicy_or_unresolved)
r['qualification_reason']=np.where(r.rate_qualified_pct.isna()&r.qualification_reason.eq('QUALIFIED'),'SOURCE_MISSING',r.qualification_reason)
past=historical[historical.period.ge('2024-09')][['REF_AREA','period','instrument_segment','rate_qualified_pct','monthly_change_qualified_pp']].copy()
# Build only lag features; historical changes kept, future changes computed within segment.
p=pd.concat([past,r[['REF_AREA','period','instrument_segment','rate_qualified_pct']]],ignore_index=True).sort_values(['REF_AREA','period']).reset_index(drop=True)
g=p.groupby('REF_AREA',sort=False)
same=g.instrument_segment.shift(1).eq(p.instrument_segment)
change=p.rate_qualified_pct-g.rate_qualified_pct.shift(1)
p.loc[p.period.ge('2025-01'),'monthly_change_qualified_pp']=change.where(same)
g=p.groupby('REF_AREA',sort=False)
for lag in [1,2,3]:
 ok=g.period.shift(lag).eq(p.period.map(lambda x:str(pd.Period(x,'M')-lag)))&g.instrument_segment.shift(lag).eq(p.instrument_segment)
 p[f'lag_rate{lag}']=g.rate_qualified_pct.shift(lag).where(ok);p[f'lag_change{lag}']=g.monthly_change_qualified_pp.shift(lag).where(ok)
p['lag3_change']=p[['lag_change1','lag_change2','lag_change3']].sum(axis=1,min_count=3)
F=p[p.period.str.startswith('2025')][['REF_AREA','period','lag_rate1','lag_change1','lag3_change']].merge(event[['period','S']],on='period',validate='many_to_one').merge(a24[['REF_AREA','D','hhi','inflation','growth','exportD','importD','eligible']],on='REF_AREA',validate='many_to_one')
F['Dpos']=F.D*F.S.clip(lower=0);F['Dneg']=F.D*F.S.clip(upper=0);F['scope']=np.where(F.REF_AREA.isin(c['holdout_geo']),'ASEAN4','NON_ASEAN')
assert len(F)==37*len(event) and not F.duplicated(['REF_AREA','period']).any()
csv('all_event_feature_eligibility.csv',F)
F=F[F.eligible].copy();assert not {'target','direction','rate_qualified_pct'}&set(F.columns);csv('frozen_feature_rows.csv.gz',F)
P=predict(F);csv('unscored_predictions.csv.gz',P);predsha=sha(R/'unscored_predictions.csv.gz')
save('pre_label_receipt.json',{'protocol_sha256':protocol_sha,'features_sha256':sha(R/'frozen_feature_rows.csv.gz'),'prediction_sha256':predsha,'prediction_rows':len(P),'fits':0,'target_extraction':'after prediction serialization, retrospective source already accessible; not prospective blind'})
assert sha(R/'evaluation_protocol.json')==protocol_sha and sha(R/'unscored_predictions.csv.gz')==predsha
# Extract structurally qualified targets after prediction freeze.
endpoint=p[['REF_AREA','period','rate_qualified_pct','instrument_segment']].copy();endpoint['period']=endpoint.period.map(lambda x:str(pd.Period(x,'M')-1));endpoint=endpoint.rename(columns={'rate_qualified_pct':'end_rate','instrument_segment':'end_segment'})
T=F[['REF_AREA','period','scope','S']].merge(p[['REF_AREA','period','rate_qualified_pct','instrument_segment']],on=['REF_AREA','period'],validate='one_to_one').merge(endpoint,on=['REF_AREA','period'],validate='one_to_one')
T['eligible_outcome']=T.rate_qualified_pct.notna()&T.end_rate.notna()&T.instrument_segment.eq(T.end_segment)
T['target']=(T.end_rate-T.rate_qualified_pct).where(T.eligible_outcome)
T['direction']=np.where(T.eligible_outcome,np.sign(T.target.where(T.target.abs()>c['movement_tolerance_pp'],0)),np.nan)
csv('outcome_eligibility.csv',T);csv('qualified_policy_rates.csv',r)
V=P.merge(T[T.eligible_outcome][['REF_AREA','period','scope','S','target','direction']],on=['REF_AREA','period'],validate='many_to_one');assert len(V)==T.eligible_outcome.sum()*7
csv('scored_predictions.csv.gz',V)
def metric(d):
 y=d.target.to_numpy();cl=d.direction.to_numpy(dtype=int);mov=(cl!=0).astype(int);prob=d[vals[:3]].to_numpy();pm=prob[:,0]+prob[:,2];pp=np.maximum(prob,c['score_eps']);pp/=pp.sum(1)[:,None];n=len(d)
 ap=float(average_precision_score(mov,pm)) if len(np.unique(mov))==2 else np.nan
 return dict(rows=n,jurisdictions=d.REF_AREA.nunique(),months=d.period.nunique(),down=int((cl==-1).sum()),zero=int((cl==0).sum()),up=int((cl==1).sum()),logloss=float(-np.log(pp[np.arange(n),cl+1]).mean()),brier=float(((pp-np.eye(3)[cl+1])**2).sum(1).mean()),move_ap=ap,move_auroc=float(roc_auc_score(mov,pm)) if len(np.unique(mov))==2 else np.nan,move_brier=float(((pm-mov)**2).mean()),mean_pred_move=float(pm.mean()),move_rate=float(mov.mean()),mean_mae=float(np.abs(d.mean_prediction-y).mean()),gate_mae=float(np.abs(d.gate_prediction-y).mean()),move_f1=float(f1_score(mov,pm>=.5,zero_division=0)),direction_macro_f1=float(f1_score(cl,np.argmax(pp,axis=1)-1,labels=[-1,0,1],average='macro',zero_division=0)))
M=[]
for scope,d in [('ALL',V),('NON_ASEAN',V[V.scope.eq('NON_ASEAN')]),('ASEAN4',V[V.scope.eq('ASEAN4')])]:
 for mid,g in d.groupby('model_id'):M.append(dict(scope=scope,model_id=mid,**metric(g)))
M=pd.DataFrame(M);csv('metrics.csv',M)
G=[]
for s,d in M.groupby('scope'):
 x=d.set_index('model_id');q=x.loc[ids[0]]
 for comp in [baseline,macro]:
  a=x.loc[comp];dl=q.logloss-a.logloss;db=q.brier-a.brier;da=q.move_ap-a.move_ap
  support=bool(q.rows>=c['min_rows'] and q.jurisdictions>=c['min_country_clusters'] and q.months>=c['min_month_clusters'])
  G.append([s,comp,dl,db,da,bool(dl<0 and db<0 and da>0),support,'HOLD_INSUFFICIENT_MONTH_SUPPORT' if not support else 'SEE_ALL_METRICS'])
G=pd.DataFrame(G,columns=['scope','comparator','delta_logloss','delta_brier','delta_move_ap','pointwise_all_three','original_support_gate','decision']);csv('locked_gates.csv',G)
# Descriptive dependence-aware paired uncertainty on ALL cohort. Bootstrap counts by each cluster axis, not iid.
B=[]
for comp in [baseline,macro]:
 a=V[V.model_id.eq(ids[0])].sort_values(['REF_AREA','period']);b=V[V.model_id.eq(comp)].sort_values(['REF_AREA','period']);assert a[['REF_AREA','period']].reset_index(drop=True).equals(b[['REF_AREA','period']].reset_index(drop=True))
 cl=a.direction.to_numpy(dtype=int);mov=cl!=0;one=np.eye(3)[cl+1]
 def arrays(d):
  pp=d[vals[:3]].to_numpy();pm=pp[:,0]+pp[:,2];pp=np.maximum(pp,c['score_eps']);pp/=pp.sum(1)[:,None];return -np.log(pp[np.arange(len(cl)),cl+1]),((pp-one)**2).sum(1),pm
 l1,b1,p1=arrays(a);l0,b0,p0=arrays(b)
 for axis in ['REF_AREA','period']:
  cats,inv=np.unique(a[axis],return_inverse=True);rng=np.random.default_rng(2026);draws=[]
  for _ in range(1999):
   w=np.bincount(rng.integers(0,len(cats),len(cats)),minlength=len(cats))[inv];nz=w>0
   ap=np.nan if len(np.unique(mov[nz]))<2 else average_precision_score(mov[nz],p1[nz],sample_weight=w[nz])-average_precision_score(mov[nz],p0[nz],sample_weight=w[nz])
   draws.append([np.average(l1-l0,weights=w),np.average(b1-b0,weights=w),ap])
  D=np.array(draws)
  for j,m in enumerate(['logloss','brier','move_ap']):
   ok=D[:,j][np.isfinite(D[:,j])];B.append([comp,axis,len(cats),m,len(ok),float(np.quantile(ok,.025)),float(np.quantile(ok,.975))])
csv('paired_cluster_descriptive_intervals.csv',pd.DataFrame(B,columns=['comparator','cluster_axis','clusters','metric','valid_draws','p025','p975']))
coverage=F.groupby(['scope','REF_AREA']).size().rename('predicted').reset_index().merge(T.groupby(['scope','REF_AREA']).eligible_outcome.sum().rename('scored').reset_index(),how='left')
csv('country_coverage.csv',roster[['REF_AREA','iso3_candidate']].merge(a24[['REF_AREA','eligible']],on='REF_AREA').merge(coverage,on='REF_AREA',how='left'))
# Replay persisted predictions and metrics; no outcome-based model edits.
V2=pd.read_csv(R/'scored_predictions.csv.gz',float_precision='round_trip');assert len(V2)==len(V)
errs=[]
for _,row in M.iterrows():
 d=V2[V2.model_id.eq(row.model_id)];d=d if row.scope=='ALL' else d[d.scope.eq(row.scope)];q=metric(d)
 for k,v in q.items():
  if pd.notna(v):errs.append(abs(v-row[k]))
assert max(errs)<1e-12
dd=drift.dropna(subset=['new_minus_old']);oo=over.dropna(subset=['difference'])
audit={'status':'PASS_BOUNDED_2025_TEMPORAL_STRESS_TEST_NOT_FULL_EXTERNAL_GATE','model_archive_members':len(manifest),'historical_predictions_replayed':len(replay),'historical_max_prediction_error':max(err.values()) if isinstance(err,dict) else json.loads((R/'model_replay.json').read_text())['maximum_abs_error'],'models':7,'fits':0,'old_roster':37,'eligible_countries':int(a24.eligible.sum()),'event_months':len(event),'candidate_feature_rows':len(F),'scored_rows':len(V)//7,'prediction_rows':len(P),'scored_prediction_rows':len(V),'supported_jurisdictions':int(T[T.eligible_outcome].REF_AREA.nunique()),'missing_target_rows':int((~T.eligible_outcome).sum()),'metric_replay_max_abs_error':float(max(errs)),'shock_overlap_months':len(dd),'shock_drift_max_abs':float(dd.new_minus_old.abs().max()),'shock_drift_nonzero_gt1e_12':int(dd.new_minus_old.abs().gt(1e-12).sum()),'policy_overlap_numeric_rows':len(oo),'policy_drift_max_abs':float(oo.difference.abs().max()),'full_temporal_gate_pass':False,'independent_producer_validation':'NOT_ESTABLISHED; same BIS and SF Fed source family; 2025 outcomes new in time only','causal_prevention':'NOT_ESTABLISHED'}
save('audit.json',audit)
print('AUDIT',json.dumps(audit,default=str),flush=True);print(G.to_string(index=False),flush=True);print(M[M.scope.eq('ALL')][['model_id','rows','down','zero','up','logloss','brier','move_ap','mean_mae']].to_string(index=False),flush=True)
