import os
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
import hashlib, json, zipfile,io,sys, pathlib,shutil
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score
from pathlib import Path
B=Path(sys.argv[1]);R=Path(sys.argv[2]);OUT=Path(sys.argv[3]);R.mkdir(exist_ok=True,parents=True);OUT.mkdir(exist_ok=True,parents=True)
PIN='0bd78070b8977c07ddc0e5f71a2a8616e14a4128d8f5b5f9083a4a0eadb3896f'
def sha(b):return hashlib.sha256(b).hexdigest()
def write(n,d):d.to_csv(R/n,index=False,compression={'method':'gzip','mtime':0} if n.endswith('.gz') else None)
def js(n,obj):(R/n).write_text(json.dumps(obj,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x),allow_nan=False))
assert sha(B.read_bytes())==PIN
bundle=zipfile.ZipFile(B);mb=json.loads(bundle.read('source_manifest.json'))
assert set(bundle.namelist())=={x['path'] for x in mb}|{'source_manifest.json'}
for m in mb:
 b=bundle.read(m['path']);assert sha(b)==m['sha256'] and len(b)==m['bytes']
zs={x['path']:zipfile.ZipFile(io.BytesIO(bundle.read(x['path']))) for x in mb if x['path'].endswith('.zip')}
def zget(name):return zs[name]
def frame(z,n):return pd.read_csv(io.BytesIO(z.read(n)),compression='gzip' if n.endswith('.gz') else None,float_precision='round_trip')
def audit(z):return json.loads(z.read('audit_report.json' if 'audit_report.json' in z.namelist() else 'audit.json'))
inventory=[];members=[];decisions=[];summaries=[]
for name,z in zs.items():
 assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
 mn='review_manifest.json' if 'review_manifest.json' in z.namelist() else 'artifact_manifest.json'
 m=json.loads(z.read(mn));present=0;missing=0;bad=0
 expected={x.get('path',x.get('file')) for x in m};assert len(expected)==len(m)
 for e in m:
  p=e.get('path',e.get('file'))
  if p not in z.namelist():status='NOT_IN_REVIEW';missing+=1
  else:
   b=z.read(p);status='PASS' if sha(b)==e['sha256'] and len(b)==e['bytes'] else 'FAIL';present+=status=='PASS';bad+=status=='FAIL'
  members.append([name,p,status,e['sha256'],e['bytes']])
 extra=set(z.namelist())-expected-{mn}
 inventory.append([name,sha(bundle.read(name)),len(m),present,missing,bad,len(extra),'COMPLETE' if missing==0 else 'REVIEW_SUBSET'])
 assert bad==0 and not extra,(name,bad,extra)
 if 'audit_report.json' in z.namelist() or 'audit.json' in z.namelist():
  q=audit(z);summaries.append({'archive':name,'audit':q})
 if 'decision_registry.csv' in z.namelist():
  d=frame(z,'decision_registry.csv')
  decisions += [{'archive':name,'row':int(i),'record_json':json.dumps({k:str(v) for k,v in q.items()},ensure_ascii=False)} for i,q in d.iterrows()]
I=pd.DataFrame(inventory,columns=['archive','sha256','declared_manifest_members','authenticated_present','manifest_members_not_in_review','bad','unmanifested','scope'])
write('archive_manifest_audit.csv',I);write('archive_member_audit.csv',pd.DataFrame(members,columns=['archive','member','status','expected_sha256','expected_bytes']))
write('historical_decision_registry.csv',pd.DataFrame(decisions));js('historical_audit_reports.json',summaries)
print('ARCHIVES',len(I),'present',I.authenticated_present.sum(),'missing',I.manifest_members_not_in_review.sum(),flush=True)
U=zget('returned/M0H_R4C23_REVIEW(1).zip');L=zget('workspace/M0H_R4C23_REVIEW.zip');H=zget('workspace/M0H_R4C17_FULL_LOCAL.zip');J=zget('workspace/M0H_R4C23_FULL_LOCAL.zip')
assert U.namelist()==L.namelist()
checks=[]
for n in U.namelist():
 if n=='review_manifest.json':continue
 if U.read(n)==L.read(n):checks.append([n,'BYTE_IDENTICAL',0.0]);continue
 if n.endswith('.csv'):
  a=frame(U,n);b=frame(L,n);assert a.shape==b.shape and a.columns.equals(b.columns)
  vals=[]
  for k in a:
   if pd.api.types.is_numeric_dtype(a[k]) and pd.api.types.is_numeric_dtype(b[k]) and not pd.api.types.is_bool_dtype(a[k]):
    assert a[k].isna().equals(b[k].isna())
    vals.append(float(np.nanmax(np.abs(a[k]-b[k]))) if a[k].notna().any() else 0)
   else:assert a[k].equals(b[k]),k
  err=max(vals,default=0);assert err<1e-10
  checks.append([n,'NUMERIC_REPLAY',err])
 elif n in ['audit.json','model_replay.json']:
  a=json.loads(U.read(n));b=json.loads(L.read(n))
  key='historical_max_prediction_error' if n=='audit.json' else 'maximum_abs_error'
  ea=a.pop(key);eb=b.pop(key);assert a==b and set(ea)==set(eb);err=max(abs(ea[k]-eb[k]) for k in ea);assert err<1e-10
  checks.append([n,'FLOATING_POINT_MODEL_REPLAY',err])
 elif n=='pre_label_receipt.json':
  a=json.loads(U.read(n));b=json.loads(L.read(n));ap=a.pop('prediction_sha256');bp=b.pop('prediction_sha256');assert a==b
  checks.append([n,'PREDICTION_HASH_DIFF_REPORTED_FULL_COLAB_PREDICTIONS_NOT_PRESENT',np.nan])
 else:raise ValueError(n)
write('C23_returned_replay.csv',pd.DataFrame(checks,columns=['member','comparison','max_abs_difference']))
# National producer validation, separately sourced decision date/value rows.
d=pd.read_csv(bundle.open('documentary/national_bank_decisions_transcribed.csv'));d['decision_date']=pd.to_datetime(d.decision_date)
assert len(d)==28 and not d.duplicated(['REF_AREA','decision_date']).any();write('national_bank_decisions_transcribed.csv',d)
rat=pd.read_csv(bundle.open('documentary/producer_rationale_transcribed.csv'));write('producer_rationale_transcribed.csv',rat)
levels=frame(J,'qualified_policy_rates.csv');levels=levels[levels.REF_AREA.isin(['ID','MY','TH'])].copy()
assert len(levels)==39
rr=[]
for _,x in levels.iterrows():
 e=pd.Period(x.period,'M').end_time
 q=d[(d.REF_AREA.eq(x.REF_AREA))&d.decision_date.le(e)].sort_values('decision_date').iloc[-1]
 rr.append([x.REF_AREA,x.period,x.rate_qualified_pct,q.policy_rate_pct,q.decision_date.date().isoformat(),q.source_url,float(q.policy_rate_pct-x.rate_qualified_pct),'DECISION_IN_MONTH' if q.decision_date.strftime('%Y-%m')==x.period else 'CARRY_LAST_EFFECTIVE_DECISION'])
P=pd.DataFrame(rr,columns=['REF_AREA','period','BIS_rate','producer_rate','source_decision_date','source_url','difference_pp','mapping'])
write('producer_month_end_concordance.csv',P)
T=frame(U,'outcome_eligibility.csv');T=T[T.REF_AREA.isin(['ID','MY','TH'])&T.eligible_outcome].copy()
assert len(T)==24
tmap=P.set_index(['REF_AREA','period']).producer_rate
T['end_period']=T.period.map(lambda x:str(pd.Period(x,'M')+1))
T['producer_target']=[tmap.loc[(a,e)]-tmap.loc[(a,p)] for a,p,e in zip(T.REF_AREA,T.period,T.end_period)]
T['difference_pp']=T.producer_target-T.target;T['target_match']=T.difference_pp.abs().le(1e-12)
write('producer_event_outcome_concordance.csv',T)
print('PRODUCER',len(P),int(P.difference_pp.abs().le(1e-12).sum()),len(T),int(T.target_match.sum()),flush=True)
# Replay archived row-level scores, using frozen C17 objects only as stored predictions, no fitted models.
p17=frame(H,'scored_reserved_predictions.csv.gz');p23=frame(J,'scored_predictions.csv.gz')
models=sorted(p17.model_id.unique());assert models==sorted(p23.model_id.unique()) and len(models)==7
candidate='HURDLE__state_macro_geo__HGB__4__42';macro='HURDLE__state_macro__HGB__4__42';clim='BASELINE__NONE__NO_CHANGE__0__0'
for p,n in [(p17,1595),(p23,243)]:
 assert len(p)==7*n and not p.duplicated(['REF_AREA','period','model_id']).any()
 assert p[['REF_AREA','period']].drop_duplicates().shape[0]==n
 assert p.groupby(['REF_AREA','period']).model_id.nunique().eq(7).all()
 assert p.groupby(['REF_AREA','period']).direction.nunique().eq(1).all() and p.groupby(['REF_AREA','period']).target.nunique().eq(1).all()
 assert np.allclose(p[['p_down','p_zero','p_up']].sum(1),1,atol=1e-12)
 assert (p[['p_down','p_zero','p_up']]>=0).all().all() and np.isfinite(p[['p_down','p_zero','p_up']]).all().all()
 assert np.array_equal(p.direction.to_numpy(),np.sign(np.where(p.target.abs()>1e-8,p.target,0)))
assert set(zip(p17.REF_AREA,p17.period)).isdisjoint(set(zip(p23.REF_AREA,p23.period)))
scopes={f'C17_{s.upper()}':g.copy() for s,g in p17.groupby('scope')}
scopes.update({'C23_ALL':p23,'C23_ASEAN':p23[p23.scope.eq('ASEAN4')],'C23_NON_ASEAN':p23[p23.scope.eq('NON_ASEAN')],'C17_INDONESIA':p17[p17.REF_AREA.eq('ID')],'C23_INDONESIA':p23[p23.REF_AREA.eq('ID')]})
def score(d):
 cl=d.direction.to_numpy(dtype=int);mov=cl!=0;prob=d[['p_down','p_zero','p_up']].to_numpy();pm=prob[:,0]+prob[:,2];pp=np.maximum(prob,1e-12);pp/=pp.sum(1)[:,None]
 ll=-np.log(pp[np.arange(len(cl)),cl+1]);br=((pp-np.eye(3)[cl+1])**2).sum(1)
 return dict(rows=len(d),jurisdictions=d.REF_AREA.nunique(),months=d.period.nunique(),down=int((cl==-1).sum()),up=int((cl==1).sum()),logloss=ll.mean(),brier=br.mean(),move_ap=average_precision_score(mov,pm) if len(np.unique(mov))==2 else np.nan,mean_mae=(d.mean_prediction-d.target).abs().mean(),move_brier=((pm-mov)**2).mean()),ll,br,pm
M17=frame(H,'reserved_metrics.csv');M23=frame(U,'metrics.csv');replay=[]
for name,d in scopes.items():
 if 'INDONESIA' in name:continue
 old=M17 if name.startswith('C17') else M23
 key=name.split('_',1)[1];key=key.lower() if name.startswith('C17') else ('ASEAN4' if key=='ASEAN' else key)
 for mid,g in d.groupby('model_id'):
  q,_,_,_=score(g);r=old[(old.scope==key)&(old.model_id==mid)].iloc[0]
  for k,v in q.items():
   if k in r:replay.append([name,mid,k,v,r[k],abs(v-r[k])])
Rep=pd.DataFrame(replay,columns=['scope','model_id','metric','recomputed','archived','abs_diff'])
assert Rep.abs_diff.max()<1e-10
write('archived_metric_replay.csv',Rep)
# Post-hoc descriptive monitoring scenario, not preventive intervention; fixed hypothetical miss/false-alert cost ratios.
ratios=[1,2,4,9]
proto={'purpose':'retrospective hypothetical alert triage for next-month policy movement; NOT recommended intervention and NOT real-time deployment','scopes':list(scopes),'overlap':'C17 reserved scopes disjoint; C23 ALL overlaps two C23 subscopes; Indonesia subsets overlap parent. No summing overlapping scopes.','rules':'alert if p_move >= 1/(1+r); r=relative missed-movement cost; false alert cost=1; for correctness cost=0; no threshold fitting or selection; constant alert-all and alert-none benchmarks','ratios':ratios,'paired_bootstrap':'1999 separate country or month cluster draws (not two-way joint); all intervals descriptive; support gate original >=10 jurisdictions >=20 months >=200 rows; no post-hoc significance claims','models':models,'data':'all already-scored and consumed 2020-24/2006-19 holdouts and 2025 retrospective stress test; no untouched evaluation','fit_count':0}
js('monitoring_protocol.json',proto)
def action_loss(y,alert,r):return ((~y)&alert).astype(float)+r*(y&(~alert))
metrics=[]; pair=[]; groups=[]; timing=[]; allrows=[]; scoretab=[]
for si,(name,d) in enumerate(scopes.items()):
 key=['REF_AREA','period'];d=d.sort_values(key+['model_id'])
 cand=d[d.model_id.eq(candidate)].sort_values(key);y=cand.direction.to_numpy()!=0
 ids=cand[key].reset_index(drop=True)
 base={'ALERT_ALL':np.ones(len(cand)),'ALERT_NONE':np.zeros(len(cand))}; preds={}; losses={}
 for mid,g in d.groupby('model_id'):
  g=g.sort_values(key);assert g[key].reset_index(drop=True).equals(ids)
  q,ll,br,pm=score(g);scoretab.append(dict(scope=name,model_id=mid,**q));preds[mid]=pm;losses[mid]=(ll,br)
 act={**preds,**base}
 # Per-country and month contributions (paired probability losses still descriptive).
 ll0,br0=losses[macro];ll1,br1=losses[candidate]
 f=ids.copy();f['scope']=name;f['y_move']=y;f['shock_sign']=np.where(cand.S.to_numpy()>0,'POS',np.where(cand.S.to_numpy()<0,'NEG','ZERO'));f['delta_ll']=ll1-ll0;f['delta_brier']=br1-br0;f['p_geo']=preds[candidate];f['p_macro']=preds[macro]
 for axis in ['REF_AREA','period','shock_sign']:
  for k,g in f.groupby(axis):
   groups.append([name,axis,k,len(g),int(g.y_move.sum()),g.delta_ll.mean(),g.delta_brier.mean(),g.p_geo.mean(),g.p_macro.mean()])
 # Generate separate dimension bootstrap weight matrices ONCE per cohort.
 W={}
 for axis in ['REF_AREA','period']:
  categories,inv=np.unique(ids[axis],return_inverse=True);rg=np.random.default_rng(202624+si)
  w=rg.multinomial(len(categories),np.ones(len(categories))/len(categories),size=1999)
  # Cluster means via aggregation and denominator, no iid event bootstrap.
  ns=np.bincount(inv,minlength=len(categories))
  W[axis]=(w,inv,ns,len(categories))
 def ci(v,axis):
  w,inv,ns,k=W[axis];s=np.bincount(inv,weights=v,minlength=k);a=(w@s)/(w@ns)
  return [k,float(np.quantile(a,.025)),float(np.quantile(a,.975))]
 for r in ratios:
  t=1/(1+r);AL={}
  for mid,pp in act.items():
   a=pp>=t; l=action_loss(y,a,r);AL[mid]=l
   tp=int((a&y).sum());fp=int((a&~y).sum());fn=int((~a&y).sum());tn=int((~a&~y).sum());assert tp+fp+fn+tn==len(y)
   metrics.append([name,mid,r,t,len(y),ids.REF_AREA.nunique(),ids.period.nunique(),tp,fp,fn,tn,a.mean(),tp/y.sum() if y.sum() else np.nan,tp/(tp+fp) if tp+fp else np.nan,l.mean(),float(l.sum())])
  for comp in [macro,clim,'ALERT_ALL','ALERT_NONE']:
   delta=AL[candidate]-AL[comp]
   for axis in W:
    k,lo,hi=ci(delta,axis)
    if k<2:lo=hi=np.nan
    pair.append([name,r,comp,axis,k,len(y),delta.mean(),lo,hi,(lo<=0<=hi) if k>=2 else np.nan,'DESCRIPTIVE' if k>=2 else 'HOLD_SINGLE_CLUSTER'])
  ar=ids.copy();ar['scope']=name;ar['ratio']=r;ar['movement']=y;ar['p_geo']=preds[candidate];ar['p_macro']=preds[macro];ar['geo_alert']=preds[candidate]>=t;ar['macro_alert']=preds[macro]>=t;ar['geo_cost']=AL[candidate];ar['macro_cost']=AL[macro];allrows.append(ar)
stat=pd.DataFrame(metrics,columns=['scope','rule','miss_cost_ratio','threshold','observations','countries','months','TP','FP','FN','TN','alert_rate','recall','precision','mean_cost','total_cost'])
write('monitoring_cost_scenarios.csv',stat)
pairs=pd.DataFrame(pair,columns=['scope','miss_cost_ratio','comparator','cluster_axis','clusters','observations','candidate_minus_comparator_cost','p025','p975','interval_contains_zero','interval_status'])
write('monitoring_paired_descriptive_intervals.csv',pairs)
write('country_month_sign_paired_losses.csv',pd.DataFrame(groups,columns=['scope','axis','group','observations','moves','delta_logloss','delta_brier','mean_geo_pmove','mean_macro_pmove']))
write('all_scope_model_metrics.csv',pd.DataFrame(scoretab));write('monitoring_row_level.csv.gz',pd.concat(allrows,ignore_index=True))
# Compacted point comparison per scope/scenario, never choose new winner to promote.
rows=[]
for (s,r),g in stat.groupby(['scope','miss_cost_ratio']):
 a=g.set_index('rule');x=a.loc[candidate];m=a.loc[macro];cc=a.loc[clim]
 rows.append([s,r,x.observations,x.countries,x.months,x.TP,x.FP,x.FN,x.mean_cost,m.mean_cost,cc.mean_cost,a.loc['ALERT_NONE'].mean_cost,a.loc['ALERT_ALL'].mean_cost,x.mean_cost-m.mean_cost,x.mean_cost-cc.mean_cost,x.mean_cost-min(a.loc['ALERT_NONE'].mean_cost,a.loc['ALERT_ALL'].mean_cost),bool(x.observations>=200 and x.countries>=10 and x.months>=20)])
C=pd.DataFrame(rows,columns=['scope','ratio','n','countries','months','geo_TP','geo_FP','geo_FN','geo_cost','macro_cost','climatology_cost','never_alert_cost','always_alert_cost','delta_macro','delta_climatology','delta_best_constant_descriptive','original_support_gate'])
write('monitoring_candidate_summary.csv',C)
# Cohort-level report: all thresholds exposed, not selected.
C.to_csv(R/'monitoring_candidate_summary.csv',index=False)
# Evidence chain and claim permissions. Preserve counts per distinct estimand, never sum as independent experiments.
A15=audit(zget('returned/M0H_R4C15_REVIEW(1).zip'));A16=audit(zget('returned/M0H_R4C16_REVIEW(1).zip'));A17=audit(zget('returned/M0H_R4C17_REVIEW(1).zip'));A18=audit(zget('returned/M0H_R4C18_REVIEW(1).zip'));A19=audit(zget('workspace/M0H_R4C19_REVIEW.zip'));A20=audit(zget('returned/M0H_R4C20_R2_REVIEW(1).zip'));A21=audit(zget('returned/M0H_R4C21_REVIEW(1).zip'));A22=audit(zget('workspace/M0H_R4C22_REVIEW.zip'));A23=audit(U)
contr=frame(H,'reserved_association_contrasts.csv');primary=contr[contr.role.eq('PRIMARY_ONE_TEST')].iloc[0];dev=contr[contr.role.eq('development_replay')].iloc[0]
assert A17['global_risk_gate_pass'] and not A17['global_incremental_geo_gate_pass'] and not A23['full_temporal_gate_pass']
# Country and provider-specific comparison not generalized outside matched support.
claims=[
['Q01','WHAT / exposure','C7-C12','BOUNDED_MEASUREMENT','BACI political-distance trade exposure with source-specific coverage and mapping; retain native monetary instruments, annual lag and country eligibility.','Not a direct index of monetary sovereignty; no universal balanced population.','Exposure proxy and sample definitions only'],
['Q02','WHEN / asymmetric association','C15-C17','NOT_CONFIRMED',f'Development estimate {dev.estimate:.6f} (p={dev.p_two_way:.6f}); locked temporal estimate {primary.estimate:.6f} (p={primary.p_two_way:.6f}, CI {primary.ci_low:.6f}, {primary.ci_high:.6f}).','Same-source retrospective holdout, sign consistency insufficient; no causal transfer.','Development association and failed confirmation'],
['Q03','WHAT / predictive discrimination','C16-C17','PASS_BOUNDED',f'Frozen risk model passed C17 climatology comparison in all 3 reserve scopes; {A17["reserved_scored_rows"]} observed rows; matched geo increment passed none.','No independent data producer/model advantage over macro-only established; no point candidate.','Report risk-vs-climatology only; preserve all comparators'],
['Q04','HOW / transmission','C18','NOT_ESTABLISHED',f'{A18["focal_coefficients"]} focal coefficients; {A18["holm_post_event"]} post-event Holm hits, {A18["holm_pre_event"]} pre-event hits; {A18["all_three_post"]} all-method post hits.','Inference specifications dependent; placebo positives and covariance failures.','No verified channel'],
['Q05','WHEN / documented trade episode','C19 revised','NOT_ESTABLISHED',f'{A19["coefficient_count"]} coefficients; {A19["unique_coefficient_count"]} after duplicate design accounting; {A19["post_country_holm"]} post country Holm hits; {A19["post_all_diagnostics"]} robust post hits.','Local revised archive, not user-returned review; legal episodes not random assignments.','Document episode and failure to identify response'],
['Q06','HOW / listed product exposure','C20R2','BOUNDED_DATA_NOT_CAUSAL',f'{A20["raw_rows"]:,} raw product records reported in authenticated returned review; {A20["dynamic_coefficients"]} dynamic coefficients; {A20["post_implementation_holm_rejections"]} post implementation Holm rejections.','Archive reports raw verification; C24 did not replay raw data; exposure not effective tariff.','Measurement and nonconfirmation'],
['Q07','PREVENTION / intervention and resilience','C21','NOT_ESTABLISHED',f'{A21["planned_focal"]} focal estimates; {sum(q["robust_all_three"] for q in A21["family_summary"])} all-three robust rejections; 816 paired source observations.','FXI source definitions differ, endogenous intervention, no actual policy counterfactual.','No intervention effectiveness claim'],
['Q08','HOW / products and provider','C22','MEASUREMENT_CONCORDANCE_ONLY',f'{A22["product_estimated"]} product strata contrasts and {A22["Census_monthly_estimated"]} Census contrasts; robust all methods 0 and 0; {A22["Census_annual_pairs"]} annual pairs.','Workspace archive only; same underlying customs records and development cohort; provider concordance does not identify causal mechanism.','Report cross-provider concordance and null robustness'],
['Q09','WHEN / newer temporal performance','C23','PASS_BOUNDED_HOLD_FULL_GATE',f'{A23["scored_rows"]} rows / {A23["supported_jurisdictions"]} jurisdictions / {A23["event_months"]} event months; 7 models, no fits.','Only 8 of 20 required months, hindsight vintages; incremental descriptive intervals all include zero.','Report 2025 bounded stress test, no global gate promotion'],
['Q10','WHAT / direct producer','C24','PASS_BOUNDED_MEASUREMENT' if P.difference_pp.abs().le(1e-12).all() and T.target_match.all() else 'HOLD_DISCORDANCE',f'{int(P.difference_pp.abs().le(1e-12).sum())}/{len(P)} month-end rates and {int(T.target_match.sum())}/{len(T)} next-month target changes match BI/BNM/BOT source transcriptions.','Manual verified public source transcriptions, no raw page-byte archive; BIS and central bank same underlying outcome; only 3 jurisdictions.','National-producer measurement agreement, NOT independent predictive test'],
['Q11','WHY / stated policy rationale','C24','DOCUMENTARY_CONTEXT_ONLY',f'{len(rat)} selected dated producer statements describe inflation, growth, FX stability or trade uncertainty.','Selective descriptive excerpts paraphrased; no exhaustive coding or identification; policymakers provide stated rationale not causal attribution.','Direct documentary context with citation, not effect'],
['Q12','PREVENTION / monitoring scenarios','C24','HYPOTHETICAL_ONLY',f'{len(stat)} rule-scenario conditions and {len(pairs)} descriptive paired interval conditions; no new fitting.','Cost ratios assumed, not valued operationally; already scored data; monitored movement not economic harm; no demonstrated prevention.','Retrospective monitoring-cost sensitivity only']]
CL=pd.DataFrame(claims,columns=['claim_id','question','evidence_stage','decision','evidence','limitation','permitted_manuscript_claim']);write('claim_permission_ledger.csv',CL)
js('coverage_gaps.json',{'review_partial_members':int(I.manifest_members_not_in_review.sum()),'missing_historical_stages':['C3/C4/C5 not present in selected source inventory; no claim of complete M0H historical coverage','C19 and C22 local workspace archive; no user-returned review inspected'],'data_ancestry':'BIS publishes original central bank rate data; SF Fed event shocks; CEPII harmonizes UN customs trade, Census also customs related; national statement check not statistically independent outcome','raw_BACI_replay_C24':False,'raw_producer_files':'BNM CSV direct HTTP fetch blocked (403); documentary web-source extraction used, no original page bytes archived','new_holdout_or_model_fits':0})
A={'status':'PASS_CONSOLIDATED_BOUNDED_EVIDENCE_NO_CAUSAL_OR_PREVENTIVE_CLAIM','source_bundle_members':len(mb),'archives_authenticated':len(I),'present_manifest_members_verified':int(I.authenticated_present.sum()),'declared_members_absent_from_reviews':int(I.manifest_members_not_in_review.sum()),'C23_review_manifest_checks':int(len(checks)),'C23_return_current_max_model_delta':max(audit(U)['historical_max_prediction_error'].values()),'C23_review_prediction_hash_diff_full_colab_unavailable':True,'historical_decision_rows':len(decisions),'claim_permissions':len(CL),'unique_scored_observations_C17_C23':1838,'scored_prediction_events':12866,'archived_metric_checks':len(Rep),'archived_max_absolute_metric_error':float(Rep.abs_diff.max()),'producer_decision_rows':len(d),'producer_crosschecked_levels':len(P),'producer_matched_levels':int(P.difference_pp.abs().le(1e-12).sum()),'producer_scored_outcomes':len(T),'producer_matched_outcomes':int(T.target_match.sum()),'monitoring_conditions':len(stat),'paired_interval_conditions':len(pairs),'paired_intervals_computed':int(pairs.interval_status.eq('DESCRIPTIVE').sum()),'paired_intervals_single_cluster_hold':int(pairs.interval_status.eq('HOLD_SINGLE_CLUSTER').sum()),'monitoring_scopes':len(scopes),'hypothetical_cost_ratios':ratios,'C17_C23_no_new_fit':True,'causal':'NOT_ESTABLISHED','actual_prevention':'NOT_ESTABLISHED','external_independent':'NOT_ESTABLISHED'}
# fix variable shadowing d from scope loop; source count from retained table
A['producer_decision_rows']=len(pd.read_csv(bundle.open('documentary/national_bank_decisions_transcribed.csv')))
js('audit_report.json',A);print(json.dumps(A),flush=True)
# Evidence report stored inside both archives.
(R/'README.md').write_text("""# GEO-MONETARY M0H-R4C24 — Consolidated research evidence and bounded monitoring assessment

This milestone audits available historical reviews and selected full model archives, reproduces archived aggregate metrics using row-level predictions from the workspace C17 and C23 full archives, authenticates the returned C23 review (except byte-identical prediction hash, which differs because of runtime floating-point; full Colab predictions are not included), cross-checks ASEAN outcome levels and endpoint changes against direct central-bank decision publications, and estimates retrospective hypothetical alert costs. Source bundle retains the exact archived inputs and manually transcribed numeric decision dates/values with source URLs. The direct source is a measurement cross-check: BIS has the same underlying central bank policy data. The manually extracted dates and values were verified on official source pages, not raw-page archive replay; where no meeting occurred the last documented decision is carried to month-end. The BNM raw CSV fetch was blocked. The producer statements are selected documentary context, NOT exhaustive coded evidence or evidence of causality. Historical reports are authenticated as available, not independently rerun in their entirety. Review-subset missing full-only members are quantified. C19 and C22 use workspace archives; no new independent user return for these. No model fitting, no threshold optimization, no untouched new holdout and no prevention claim. The C17 locked risk gate passes climatology not geopolitical increment; C23 2025 is limited to 8 event months. See claim_permission_ledger.csv for manuscript limits. See monitoring_protocol.json for assumed cost ratios. The separate country and month resampling axes give descriptive intervals only; a single country cluster is explicitly held, not treated as a zero-width uncertainty interval. Never add overlapping subscopes, and do not count coefficient conditions as independent studies.

Policy monitoring scenario: predict next-month rate movement, not exchange-rate instability or a welfare loss. A false alert cost is one assumed unit; missing a movement costs r assumed units. Alert iff p>=1/(1+r), no selection. Evaluate all fixed models and constant alert policies. Values are hypothetical misclassification penalties, not fiscal costs or effectiveness of policy intervention. Do not recommend policy rate setting from this exercise. 
""")
report=['# C24 research evidence synthesis','', '## Scope and verification',f'{len(I)} available archives, {int(I.authenticated_present.sum())} authenticated present manifest entries, {int(I.manifest_members_not_in_review.sum())} full-only entries absent from review copies (not unique missing files). C23 returned review 18/18. C17/C23 1,838 unique country-event observations, 12,866 model-level prediction rows; 420 archived metrics recomputed.','', '## What, how, why, when, and prevention','','The evidence supports bounded measurement, a risk-vs-climatology relationship, and direct national-producer concordance. It does not support independently established incremental geopolitical information, causal transmission, a generalized monetary-sovereignty index or effective prevention. The selected official policy statements contextualize mechanisms but do not identify causal contributions.','', '## Direct producer measurement',f'{int(P.difference_pp.abs().le(1e-12).sum())}/{len(P)} monthly levels and {int(T.target_match.sum())}/{len(T)} event outcomes matched. Three ASEAN jurisdictions only; same underlying rate as BIS. The Philippines is outside the matched 2025 exposure eligibility cohort.','', '## Hypothetical monitoring loss (2025 aggregate and ASEAN)','', '| Scope | Miss-cost ratio | Geo | Macro-only | Climatology | False alerts (geo) | Missed movements (geo) |','|---|---:|---:|---:|---:|---:|---:|']
for _,x in C[C.scope.isin(['C23_ALL','C23_ASEAN'])].iterrows():report.append(f'| {x.scope} | {x.ratio} | {x.geo_cost:.4f} | {x.macro_cost:.4f} | {x.climatology_cost:.4f} | {int(x.geo_FP)} | {int(x.geo_FN)} |')
report+=['','All ratios are hypothetical misclassification costs, not observed welfare impacts. No policy recommendation, optimal threshold or new fitted model. The 2025 sample has eight event months, below the original 20-month requirement. At the aggregate 2025 level, the model has lower hypothetical cost for some loss ratios; country-resampled incremental intervals include zero at all four ratios. ASEAN results are marked limited and no country-cluster interval is provided for single-country cohorts.','', '## Manuscript permissions',CL[['claim_id','question','decision','permitted_manuscript_claim']].to_csv(index=False),'','## Remaining validation','Need a temporally untouched, genuinely distinct outcome dataset or prospectively frozen design; a credible policy identification strategy before causal or preventive claims; official source coverage and chronology for every eligible jurisdiction. Do not reselect models using consumed evaluations.']
(R/'C24_EVIDENCE_SYNTHESIS.md').write_text('\n'.join(report))
(R/'reproduction').mkdir(exist_ok=True);shutil.copy2(Path(__file__),R/'reproduction'/'run_c24.py')
def pack(name,files,manifest_name):
 entries=[{'path':str(p.relative_to(R)),'bytes':p.stat().st_size,'sha256':sha(p.read_bytes())} for p in files]
 with zipfile.ZipFile(OUT/name,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,str(p.relative_to(R)))
  z.writestr(manifest_name,json.dumps(entries,indent=2))
 with zipfile.ZipFile(OUT/name) as z:
  assert z.testzip() is None
  for x in entries:assert sha(z.read(x['path']))==x['sha256']
 print(name,(OUT/name).stat().st_size,sha((OUT/name).read_bytes()),flush=True)
fl=sorted(p for p in R.rglob('*') if p.is_file() and not p.name.endswith('.zip'))
pack('M0H_R4C24_FULL_LOCAL.zip',fl,'artifact_manifest.json')
pack('M0H_R4C24_REVIEW.zip',[p for p in fl if p.name not in ['monitoring_row_level.csv.gz','archive_member_audit.csv','historical_decision_registry.csv','country_month_sign_paired_losses.csv'] and 'reproduction' not in p.parts],'review_manifest.json')
