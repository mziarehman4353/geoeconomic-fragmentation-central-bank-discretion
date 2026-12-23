from pathlib import Path
import pandas as pd, numpy as np, json,zipfile,hashlib,sys
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def finalize(run, script, output):
 R=Path(run); OUT=Path(output);OUT.mkdir(parents=True,exist_ok=True)
 V=pd.read_csv(R/'scored_predictions.csv.gz',float_precision='round_trip')
 A=json.loads((R/'audit.json').read_text()); G=pd.read_csv(R/'locked_gates.csv'); M=pd.read_csv(R/'metrics.csv')
 C=pd.read_csv(R/'country_coverage.csv'); t=pd.read_csv(R/'outcome_eligibility.csv')
 inds=V[V.REF_AREA.eq('ID')].copy();inds.to_csv(R/'indonesia_scored_predictions.csv',index=False)
 s=t[t.eligible_outcome].copy();s['shock_sign']=np.where(s.S>0,'POSITIVE',np.where(s.S<0,'NEGATIVE','ZERO'))
 s.groupby(['scope','shock_sign']).agg(rows=('target','size'),countries=('REF_AREA','nunique'),months=('period','nunique'),rate_decreases=('direction',lambda x:(x==-1).sum()),unchanged=('direction',lambda x:(x==0).sum()),rate_increases=('direction',lambda x:(x==1).sum()),mean_change_pp=('target','mean')).reset_index().to_csv(R/'shock_sign_descriptive.csv',index=False)
 s.groupby(['period','S']).agg(rows=('target','size'),countries=('REF_AREA','nunique'),rate_decreases=('direction',lambda x:(x==-1).sum()),unchanged=('direction',lambda x:(x==0).sum()),rate_increases=('direction',lambda x:(x==1).sum()),mean_change_pp=('target','mean')).reset_index().to_csv(R/'event_timing_descriptive.csv',index=False)
 decisions=[
 ('C23-D01','Historical artifact identity','PASS','C17 manifest 37/37; exact replay 11480 predictions, five numeric fields; no new fits','No historical model reselection'),
 ('C23-D02','Source vintage and scope','PASS_BOUNDED','2025 dates absent from C17 panel; 154 historical shock months unchanged within 1e-12; 144 numeric overlap rates unchanged','Retrospective inputs acquired Dec 2026; not real-time forecast; same source family'),
 ('C23-D03','Coverage','PASS_BOUNDED','37 roster; 32 annual feature eligible; 256 candidates; 243 valid outcomes, 31 jurisdictions, 8 event months','13 withheld: Argentina no policy rate July 2025 onward including June endpoint; Croatia pre-existing non-policy; five countries fail annual rule'),
 ('C23-D04','Geopolitical incremental predictive information','HOLD','Pointwise 3/3 overall, intervals span zero for both clustering axes','Do not claim stable improvement; 8 months < locked 20; consumed 2025 development test'),
 ('C23-D05','Probability vs magnitude','DO_NOT_PROMOTE','Candidate point MAE exceeds no-change; direct comparator wins pointwise probability metrics','No new selection on test'),
 ('C23-D06','ASEAN applicability','HOLD','24 rows across ID MY TH; PH excluded for coverage; Brier worse vs climatology','No ASEAN-wide claim; 0 hikes in cohort, low support'),
 ('C23-D07','Causal mechanism and prevention','NOT_ESTABLISHED','C22 128 product tests/40 Census tests no all-method robust rejection; C23 is prediction only','No intervention benefit, policy prescription or causal identification'),
 ('C23-D08','External validation','HOLD','Fresh temporal outcomes but same statistical publisher and model source family; national bank source direct check not executed','Independent country/producer and prospective vintage needed'),
 ('C23-D09','Submission readiness','GO_BOUNDED_EVIDENCE_SYNTHESIS','Negative and mixed results are informative; distinguish external predictive value from causal mechanism','Do not inflate contribution; need consolidated claim ledger before manuscript; no new user C22 review independently replayed')]
 pd.DataFrame(decisions,columns=['id','question','decision','evidence','constraint']).to_csv(R/'decision_registry.csv',index=False)
 (R/'README.md').write_text("""# GEO-MONETARY C23 — bounded 2025 temporal stress test

All seven C17 model objects were frozen before scoring. No fitting, tuning, threshold or feature selection occurred. The latest-vintage SF Fed ME release and BIS end-period rate series are combined with the historical C9 2024 exposure panel. Model replay exactly reproduces 11,480 predictions. The 2024-vintage exposure is a retrospective predictive input, not guaranteed information available at the event date; thus this is an out-of-time retrospective exercise, not a prospective real-time trading/policy tool.

A full external gate is impossible with 8 event months (original rule >=20). Pointwise overall results favor the candidate against climatology and matched macro-only hurdle, but all descriptive cluster intervals for the incremental comparison span zero. The direct frozen comparator has stronger overall probability metrics. No-change is better in mean MAE; ASEAN Brier is worse than climatology. Class imbalance: 49 cuts, 192 unchanged, 2 hikes; ASEAN no hikes. No evaluation of contemporaneous response or causal counterfactual. The Philippines is excluded, not assumed representative. The national central bank is the original rate producer where listed in the BIS metadata; BIS remains the statistical publisher. Comparison to direct national-bank source and distinct outcome corpus are not established. C22 null product and Census robust contrasts must remain visible; no causal/prevention claim.

Outputs: policy-source metadata, archived-vintage overlap, historical feature replay, 2025 annual input and coverage, frozen features and predictions, qualified outcomes, all model scores, six gates, paired country/month intervals (separate axes, descriptive), Indonesia diagnostic records, sign/month descriptions, claim decision ledger and reproducibility script. Source archive stored separately with historical fingerprints and official release bytes. Source archive requires permission to reuse according to respective source terms; no publication or redistribution rights are asserted.

Run via supplied Colab notebook. The review archive is compact, the complete archive remains on Drive; the source inputs archive is separate for reproducibility. Archive content is authenticated by SHA-256 manifests. Local workspace result executed; Colab replication is pending until user returns its review.
""")
 rep=R/'reproduction';rep.mkdir(exist_ok=True)
 (rep/'run_c23.py').write_text(Path(script).read_text())
 (rep/'finalize_c23.py').write_text(Path(__file__).read_text())
 # Exactly versioned manifests; exclude recursively generated archives.
 members=sorted(p for p in R.rglob('*') if p.is_file() and p.name not in {'artifact_manifest.json','review_manifest.json'} and not p.name.endswith('.zip'))
 def pack(name,items,manifestname):
  lines=[{'path':str(p.relative_to(R)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in items]
  mf=R/manifestname;mf.write_text(json.dumps(lines,indent=2))
  dst=OUT/name
  with zipfile.ZipFile(dst,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
   for p in [*items,mf]:z.write(p,str(p.relative_to(R)))
  with zipfile.ZipFile(dst) as z:
   assert z.testzip() is None
   for q in lines: assert hashlib.sha256(z.read(q['path'])).hexdigest()==q['sha256']
  print(dst,dst.stat().st_size,sha(dst),flush=True)
 pack('M0H_R4C23_FULL_LOCAL.zip',members,'artifact_manifest.json')
 review=[p for p in members if 'reproduction' not in p.parts and not p.name.endswith('.gz') and p.name not in {'all_event_feature_eligibility.csv','policy_source_metadata.csv','qualified_policy_rates.csv','shock_vintage_overlap.csv','rate_vintage_overlap.csv'}]
 pack('M0H_R4C23_REVIEW.zip',review,'review_manifest.json')
if __name__=='__main__':finalize(*sys.argv[1:])
