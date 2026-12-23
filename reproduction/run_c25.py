from pathlib import Path
import argparse, hashlib, io, json, zipfile, shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
P=argparse.ArgumentParser(); P.add_argument('--source',required=True); P.add_argument('--out',required=True); P.add_argument('--export',required=True); args=P.parse_args()
root=Path(args.out); root.mkdir(parents=True,exist_ok=False); export=Path(args.export); export.mkdir(parents=True,exist_ok=True)
tables=root/'tables';tables.mkdir(); figs=root/'figures';figs.mkdir(); traces=root/'trace';traces.mkdir()
sha=lambda b:hashlib.sha256(b).hexdigest()
PIN='5db09dc53c2502569d0de3e23cbd3b8e2d5d0c3cd00873685e91c40be2839f64'
blob=Path(args.source).read_bytes();assert sha(blob)==PIN
src=zipfile.ZipFile(io.BytesIO(blob)); assert src.testzip() is None
def verify(z, manifest):
    m=json.loads(z.read(manifest)); assert len(set(x['path'] for x in m))==len(m)
    assert set(z.namelist())=={x['path'] for x in m}|{manifest}
    for x in m:
        b=z.read(x['path']); assert len(b)==x['bytes'] and sha(b)==x['sha256'],x
    return len(m)
source_n=verify(src,'source_manifest.json')
def unpack(name):return zipfile.ZipFile(io.BytesIO(src.read(name)))
ret=unpack('returned/C24_REVIEW.zip'); old=unpack('workspace/C24_REVIEW.zip')
assert verify(ret,'review_manifest.json')==18; assert verify(old,'review_manifest.json')==18
assert set(ret.namelist())==set(old.namelist())
assert all(ret.read(n)==old.read(n) for n in ret.namelist())
c24=unpack('workspace/C24_FULL.zip'); c17=unpack('workspace/C17_FULL.zip'); c23=unpack('workspace/C23_FULL.zip')
counts={k:verify(z,'artifact_manifest.json') for k,z in [('C17',c17),('C23',c23),('C24',c24)]}
for n in ret.namelist():
    if n!='review_manifest.json':assert ret.read(n)==c24.read(n),n
def df(z,n): return pd.read_csv(io.BytesIO(z.read(n)),compression='gzip' if n.endswith('.gz') else None)
def write(d,n):d.to_csv(tables/n,index=False)
def cp(z,name,dest):dest.write_bytes(z.read(name))
a24=json.loads(c24.read('audit_report.json')); a23=json.loads(c23.read('audit.json'))
cp(c24,'historical_decision_registry.csv',traces/'historical_decision_registry.csv')
cp(c24,'archive_manifest_audit.csv',traces/'historical_archive_audit.csv')
cp(c24,'coverage_gaps.json',traces/'coverage_gaps.json')
cp(c17,'frozen_evaluation_protocol.json',traces/'C17_protocol.json'); cp(c23,'evaluation_protocol.json',traces/'C23_protocol.json')
cp(src,'source_manifest.json',traces/'source_manifest.json')
cp(src,'documentary/literature.csv',tables/'T01_literature_comparison.csv')
cp(src,'documentary/institutional_sources.csv',tables/'T02_institutional_sources.csv')
hist=unpack('workspace/C24_HISTORICAL_SOURCES.zip')
for file,member,out in [('returned/M0H_R4C18_REVIEW(1).zip','source_lineage_and_roles.csv','source_lineage_and_roles.csv'),('returned/M0H_R4C18_REVIEW(1).zip','literature_novelty_boundary.csv','C18_literature_novelty_boundary.csv'),('returned/M0H_R4C15_REVIEW(1).zip','literature_boundary.csv','C15_literature_boundary.csv'),('returned/M0H_R4C12_REVIEW.zip','h1_country_roster.csv','C12_country_roster.csv')]:
    zz=zipfile.ZipFile(io.BytesIO(hist.read(file)));cp(zz,member,traces/out)
metrics=df(c24,'all_scope_model_metrics.csv'); write(metrics,'T03_all_model_metrics.csv')
support=df(c17,'reserved_support_summary.csv');write(support,'T04a_C17_support.csv')
roster=df(c23,'country_coverage.csv');write(roster,'T04b_C23_roster.csv')
assoc=df(c17,'reserved_association_contrasts.csv');write(assoc,'T05_all_association_contrasts.csv')
g17=df(c17,'locked_gates.csv');g23=df(c23,'locked_gates.csv');write(g17,'T06a_C17_gates.csv');write(g23,'T06b_C23_gates.csv')
geo='HURDLE__state_macro_geo__HGB__4__42'; macro='HURDLE__state_macro__HGB__4__42'; clima='BASELINE__NONE__NO_CHANGE__0__0'
focus=metrics[metrics.model_id.isin([geo,macro,clima])].copy()
focus['movement_n']=focus.down+focus.up;focus['unchanged_n']=focus.rows-focus.movement_n
write(focus,'T07_key_comparators.csv')
monitor=df(c24,'monitoring_candidate_summary.csv');write(monitor,'T08_monitoring_sensitivity.csv')
cp(c24,'monitoring_cost_scenarios.csv',tables/'S01_all_monitoring_scenarios.csv')
cp(c24,'monitoring_paired_descriptive_intervals.csv',tables/'S02_monitoring_intervals.csv')
levels=df(c24,'producer_month_end_concordance.csv'); events=df(c24,'producer_event_outcome_concordance.csv'); dec=df(c24,'national_bank_decisions_transcribed.csv')
assert len(levels)==39 and levels.difference_pp.abs().max()<1e-8
assert len(events)==24 and events.difference_pp.abs().max()<1e-8
write(levels,'T09_producer_levels.csv');write(events,'T10_producer_outcomes.csv');write(dec,'S03_documented_decisions.csv')
cp(c24,'producer_rationale_transcribed.csv',tables/'S04_selected_policy_rationale.csv')
# Retrospective calendar diagnostic: exact documentary month-end mapping, not a model input.
dec['decision_month']=dec.decision_date.str[:7]
assert not dec.duplicated(['REF_AREA','decision_month']).any()
calendar=events[['REF_AREA','period','end_period','producer_target']].merge(dec[['REF_AREA','decision_month','decision_date','source_url']],left_on=['REF_AREA','end_period'],right_on=['REF_AREA','decision_month'],how='left',validate='many_to_one')
calendar['documented_endpoint_decision']=calendar.decision_date.notna()
calendar['movement']=calendar.producer_target.abs()>1e-8
calendar['group']=np.where(calendar.documented_endpoint_decision,'Documented decision month','No documented decision month')
assert calendar.documented_endpoint_decision.sum()==16 and calendar.movement.sum()==6 and calendar.loc[~calendar.documented_endpoint_decision,'movement'].sum()==0
write(calendar,'T11_calendar_outcomes.csv')
summary=calendar.groupby(['REF_AREA','group'],as_index=False).agg(n=('movement','size'),moves=('movement','sum'))
write(summary,'T12_calendar_by_country.csv')
pred=df(c23,'scored_predictions.csv.gz')
joined=pred.merge(calendar,on=['REF_AREA','period'],how='inner',validate='many_to_one')
assert len(joined)==168 and joined.groupby('model_id').size().eq(24).all();assert np.allclose(joined.target,joined.producer_target)
joined['p_move']=joined.p_down+joined.p_up
assert np.allclose(joined[['p_down','p_zero','p_up']].sum(axis=1),1)
prob=joined[['p_down','p_zero','p_up']].to_numpy()
truth=np.array([0,1,2])[joined.direction.astype(int).to_numpy()+1]
one=np.eye(3)[truth]; joined['logloss']=-np.log(np.maximum(prob[np.arange(len(prob)),truth],1e-12));joined['brier']=((prob-one)**2).sum(1)
joined['move_brier']=(joined.p_move-joined.movement.astype(int))**2
joined['alert_example_ratio2']=joined.p_move>=1/3
joined['false_alert_ratio2']=joined.alert_example_ratio2 & ~joined.movement
write(joined,'S05_calendar_prediction_rows.csv')
calmetics=joined.groupby(['model_id','group'],as_index=False).agg(n=('movement','size'),moves=('movement','sum'),mean_p_move=('p_move','mean'),logloss=('logloss','mean'),brier=('brier','mean'),move_brier=('move_brier','mean'),alerts=('alert_example_ratio2','sum'),false_alerts=('false_alert_ratio2','sum'))
write(calmetics,'T13_calendar_loss_decomposition.csv')
claims=df(c24,'claim_permission_ledger.csv')
claims.loc[len(claims)]=['Q13','WHEN / institutional decision cadence','C25','DESCRIPTIVE_ONLY','16/24 endpoint months with documented decisions, all 6 changes in those 16; 0/8 in other endpoint months; 168 already-scored predictions joined.','Retrospective transcription, three jurisdictions; no meeting-rule prediction, policy schedule completeness guarantee, causal inference or emergency-decision exclusion.','Document observed cadence and propose prospective calendar-aware verification only']
claims.loc[len(claims)]=['Q14','WHY / institutional scope','C25','DOCTRINAL_CONTEXT_ONLY','Comparative official BI/BNM/BOT governance sources and bounded 12-paper comparison.','Not a comparative legal coding exercise or exhaustive novelty survey; current law/pages not archived 2025 vintage.','Separate legal sovereignty, policy discretion, realized rate changes and decision cadence']
write(claims,'T14_claim_permission_ledger.csv')
decision=pd.DataFrame([
 ['C25-D01','GO','Returned C24 18/18 and 3 full manifests checked','Lock available bounded evidence','Full raw history remains incomplete'],
 ['C25-D02','GO_DESCRIPTIVE','24 producer-linked outcomes and 168 exact frozen predictions','Calendar-aware error decomposition, no new fits','Realized calendar reused retrospectively'],
 ['C25-D03','HOLD','C17 matched increment failed 3/3; C23 support below original gate','No promotion or threshold tuning','Use negative findings as evidence'],
 ['C25-D04','HOLD','No causal channel or intervention effectiveness confirmed','Institutional monitoring proposals only','Future scheduled-calendar prospective validation and identification needed'],
 ['C25-D05','GO_DRAFT_BOUNDED','Claim ledger and matched law/economics literature','Write bounded institutional-empirical contribution','Complete source and formal legal citation checks before submission']
],columns=['decision_id','status','evidence','action','limitation'])
write(decision,'T15_C25_decisions.csv')
# Figures: editable SVG text, vector PDF, PNG previews; raw plotting tables above.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#263547','axes.edgecolor':'#64748b','xtick.color':'#334155','ytick.color':'#334155','svg.fonttype':'none','pdf.fonttype':42})
blue='#136F8A'; orange='#C56B27'; gray='#7D8996'; navy='#20344C'
def save(fig,name):
    for ext in ['svg','pdf','png']:fig.savefig(figs/f'{name}.{ext}',dpi=180,bbox_inches='tight',facecolor='white')
    plt.close(fig)
fig,ax=plt.subplots(figsize=(9,4.2),layout='constrained')
f=focus[focus.model_id.eq(geo)].set_index('scope').loc[['C17_GEOGRAPHIC','C17_TEMPORAL','C17_JOINT','C23_ALL']]
labs=['Geographic\nreserve','Temporal\nreserve','Joint\nreserve','2025\nstress test']
x=np.arange(4)
ax.bar(x,f.unchanged_n,color='#D6E4E8',label='Unchanged');ax.bar(x,f.down,bottom=f.unchanged_n,color=blue,label='Cut');ax.bar(x,f.up,bottom=f.unchanged_n+f.down,color=orange,label='Increase')
for i,(_,r) in enumerate(f.iterrows()):ax.text(i,r.rows+20,f'{int(r.rows):,} rows\n{int(r.jurisdictions)} jurisdictions',ha='center',fontsize=9)
ax.set_ylim(0,1350);ax.set_xticks(x,labs);ax.set_ylabel('Country–event observations');ax.legend(frameon=False,ncol=3,loc='upper left');ax.set_title('Reserved evaluation support and outcome imbalance',loc='left',fontweight='bold');save(fig,'F01_evaluation_support')
fig,axs=plt.subplots(1,3,figsize=(12,4.4),layout='constrained');scopes=list(f.index);names=['Geographic','Temporal','Joint','2025 all']
for ax,field,sign,title in zip(axs,['logloss','brier','move_ap'],[-1,-1,1],['Log loss','Multiclass Brier','Movement average precision']):
    w=focus.pivot(index='scope',columns='model_id',values=field).loc[scopes]
    for j,(m,col,label) in enumerate([(clima,blue,'vs climatology'),(macro,orange,'vs macro only')]):
        vals=sign*(w[geo]-w[m]);ax.barh(np.arange(4)+(j-.5)*.32,vals,height=.28,color=col,label=label)
    ax.axvline(0,color=navy,lw=.8);ax.set_yticks(range(4),names if ax is axs[0] else ['']*4);ax.invert_yaxis();ax.set_title(title,fontweight='bold');ax.set_xlabel('Improvement (positive = better)');ax.grid(axis='x',alpha=.2)
axs[0].legend(frameon=False,loc='lower right',fontsize=9);fig.suptitle('Frozen geopolitical-risk model: benefit depends on comparator',fontweight='bold');save(fig,'F02_predictive_comparison')
fig,ax=plt.subplots(figsize=(8,3.4),layout='constrained')
a=assoc.iloc[:2];y=[1,0]
ax.errorbar(a.estimate,y,xerr=[a.estimate-a.ci_low,a.ci_high-a.estimate],fmt='o',capsize=4,color=blue,markersize=7)
ax.axvline(0,color=navy,ls='--');ax.set_yticks(y,['Development (exploratory)','Temporal (locked primary)']);ax.set_xlabel('Signed interaction contrast (original model scale; 95% CI)');ax.set_title('Exploratory association did not confirm in the locked reserve',loc='left',fontweight='bold');ax.grid(axis='x',alpha=.2);save(fig,'F03_association_confirmation')
fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained',gridspec_kw={'width_ratios':[1.5,1]})
for c,color,name in [('ID',blue,'Indonesia'),('MY',orange,'Malaysia'),('TH','#60844C','Thailand')]:
    sub=levels[levels.REF_AREA.eq(c)].sort_values('period'); dates=pd.to_datetime(sub.period)
    axs[0].step(dates,sub.producer_rate,where='post',color=color,label=name,lw=2)
    md=sub.mapping.eq('DECISION_IN_MONTH');axs[0].scatter(dates[md],sub.producer_rate[md],color=color,s=24,zorder=3)
axs[0].set_ylabel('Policy instrument rate (%)');axs[0].set_title('A. Direct producer rate paths',loc='left',fontweight='bold');axs[0].legend(frameon=False);axs[0].tick_params(axis='x',rotation=30);axs[0].grid(axis='y',alpha=.2)
ss=calendar.groupby('documented_endpoint_decision').movement.agg(['size','sum']).reindex([True,False]); yy=np.arange(2)
axs[1].barh(yy,ss['size']-ss['sum'],color='#D6E4E8',label='No change');axs[1].barh(yy,ss['sum'],left=ss['size']-ss['sum'],color=blue,label='Movement')
for i,(n,m) in enumerate(zip(ss['size'],ss['sum'])):axs[1].text(n+.2,i,f'{m}/{n} moved',va='center')
axs[1].set_xlim(0,20);axs[1].set_yticks(yy,['Documented\ndecision','No documented\ndecision']);axs[1].invert_yaxis();axs[1].set_xlabel('Endpoint observations');axs[1].set_title('B. Realized decision cadence',loc='left',fontweight='bold');axs[1].legend(frameon=False,loc='lower right');save(fig,'F04_direct_rates_and_calendar')
fig,axs=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
for ax,scope,title in zip(axs,['C23_ALL','C23_ASEAN'],['2025 all jurisdictions (n=243)','2025 ASEAN three (n=24)']):
    d=monitor[monitor.scope.eq(scope)].sort_values('ratio')
    for col,label,color,style in [('geo_cost','Geo hurdle',blue,'-'),('macro_cost','Macro hurdle',orange,'--'),('climatology_cost','Climatology',gray,':')]:
        ax.plot(d.ratio,d[col],marker='o',label=label,color=color,ls=style)
    ax.set_xticks(d.ratio);ax.set_xlabel('Assumed miss / false-alert cost ratio');ax.set_ylabel('Mean hypothetical loss');ax.set_title(title,fontsize=10,fontweight='bold');ax.grid(alpha=.2)
axs[0].legend(frameon=False);fig.suptitle('Retrospective alert costs are assumption-sensitive',fontweight='bold');save(fig,'F05_monitoring_cost')
# Audit and handoff
audit={'status':'PASS_BOUNDED_MANUSCRIPT_READINESS_NOT_CAUSAL_VALIDATION','source_sha256':PIN,'source_members':source_n,'returned_C24_sha256':sha(src.read('returned/C24_REVIEW.zip')),'returned_C24_verified_members':18,'returned_byte_identical_including_manifest':True,'full_manifests_verified':counts,'calendar_matched_outcomes':len(calendar),'calendar_documented_decision_months':int(calendar.documented_endpoint_decision.sum()),'calendar_no_documented_decision_months':int((~calendar.documented_endpoint_decision).sum()),'calendar_moves_with_documented_decision':int(calendar.loc[calendar.documented_endpoint_decision,'movement'].sum()),'calendar_moves_without_documented_decision':int(calendar.loc[~calendar.documented_endpoint_decision,'movement'].sum()),'calendar_prediction_events':len(joined),'new_model_fits':0,'new_independent_predictive_validation':False,'causality_established':False,'prevention_effectiveness_established':False,'figures':5,'literature_comparator_rows':len(pd.read_csv(tables/'T01_literature_comparison.csv')),'historical_C24_audit':a24}
(root/'audit.json').write_text(json.dumps(audit,indent=2,default=str))
print(json.dumps({k:v for k,v in audit.items() if k!='historical_C24_audit'},indent=2))
# Static research handoff text prepared below.
# Drafting guidance is a bounded interpretation, not a completed legal opinion or literature systematic review.
(root/'START_HERE.md').write_text("""# GEO-MONETARY C25 — bounded manuscript lock

**Status:** PASS for drafting bounded institutional-empirical findings; HOLD for causal transmission, independent predictive validation, real-time deployment, prevention efficacy and legal-sovereignty quantification. No models refitted and no reserve outcome used for selection.

Read MANUSCRIPT_BLUEPRINT.md, then EVIDENCE_NARRATIVE.md, SUBMISSION_CHECKLIST.md, and tables/T14_claim_permission_ledger.csv. All tables are editable CSVs; five figures are supplied as vector SVG/PDF and PNG previews. The complete source input archive is separately pinned by SHA-256 in audit.json; it includes the returned C24 archive, the local full C17/C23/C24 archives, the selected historical source bundle and source comparison CSVs. It does NOT include all original raw observations. Review omissions and local-only historical stages are enumerated in trace/coverage_gaps.json. The full lock includes the Python generator but not the much larger historical raw corpus.

The literature comparison is a targeted set of 12 relevant journal articles (plus historical literature ledgers and legal sources), not a systematic search, full-text critical appraisal of every article, or proof of global novelty. Abstract/metadata and directly relevant institutional pages were inspected; verify full text and Chicago notes during manuscript drafting. The 2026 JCLI conference best paper announcement is evidence of thematic fit, not a list of all published proceedings.
""")
(root/'MANUSCRIPT_BLUEPRINT.md').write_text("""# Manuscript blueprint | JCLI 5th International Conference

## Proposed title
Geoeconomic Fragmentation and Monetary Policy Discretion: Empirical Boundaries and Institutional Implications for ASEAN

## Central question
When US monetary surprises coincide with geopolitical trade exposure, does the exposure provide distinct information about domestic policy-rate changes beyond conventional macroeconomic information, and what can this evidence legitimately imply for central bank discretion and institutional resilience?

## Draft abstract (under 150 words)
Geoeconomic fragmentation raises questions about monetary policy discretion, yet realized policy-rate adjustments need not reveal legal monetary sovereignty. This study integrates lagged bilateral trade-weighted political distance, US monetary surprises, and monetary-jurisdiction policy rates to assess asymmetric associations and conditional movement risk. A frozen evaluation separates temporal, geographic, and joint reserve samples, followed by a 2025 stress test and documentary comparison of three ASEAN central banks. The candidate improves against climatology in all three historical reserve scopes but fails the matched macro-only incremental gate; the primary temporal association is not confirmed. The 2025 evaluation remains below the prespecified temporal-support requirement. All six verified ASEAN movements occur in documented decision months. These results distinguish documentary measurement agreement from independent predictive validation and causal identification. Calendar-aware prospective monitoring and transparent institutional safeguards are proposed as testable directions rather than proven interventions.

Keywords: geoeconomic fragmentation; monetary policy discretion; central bank independence; monetary spillovers; ASEAN.

## Six-section manuscript plan (target 8,500 words including references)
I. Introduction (1,100). Establish fragmentation, policy discretion and why rates cannot identify legal sovereignty. Define research questions, preview negative and bounded findings, cite JCLI doctrinal studies and conference relevance.
II. Related Work (1,200). Distinguish monetary sovereignty/autonomy, geopolitical trade realignment, monetary spillovers and institutional accountability. Contrast the 12 targeted works in T01; use historical literature ledgers for widening, and verify original full papers. Cite JCLI and BMEB as distinct venues.
III. Methodology (1,900). Source ancestry, jurisdiction/instrument mapping, exact time lag, data attrition, imbalance and event-conditioned horizon; formal association contrast and frozen hurdle/benchmark design; reserve chronology, independent-producer distinction, prespecified gates, uncertainty clustering, 2025 extension, documentary protocol. Cite T02–T06; Figure 1. Equations only when needed, numbered; reproduce original definitions from frozen protocols.
IV. Results (1,700). T05 and Figure 3 development versus temporal nonconfirmation; T06–T07 Figure 2 comparator-dependent prediction; T04 2025 scope and support; T09–T13 Figure 4 observed policy rates and time-of-decision decomposition; T08 Figure 5 hypothetical alert cost. Do not discard negative or non-confirmed outcomes; retain all seven models in supplementary table.
V. Discussion (1,300). Interpret what, how, why and when with diagnostic versus causal distinction. Discuss BI, BNM and BOT governance constraints, distinct decision calendars, independence versus policy choices. Mechanism tests and FX intervention failed confirmation: no deterministic policy prescription. Recommend calendar-aware preregistered validation, transparency/accountability and robust communication as institutional considerations. Explain why separate provider is not independent ancestry; explicitly note 2026 legal changes are beyond empirical endpoint. T14 claim permissions.
VI. Conclusion (500). State narrow contribution, comparator-dependent risk and boundaries, future prospective and causal design.
References/footnotes and abstract (approximately 800). Total 8,500 words; verify actual accounting and conference template.

## Claim/evidence routing
What: exposure is a trade-weighted political-distance proxy; realized monthly movement is not sovereignty (Q01, T03–T04, source lineage).
How: exploratory interaction, transmission, tariff/product and intervention analyses do not identify a mechanism (Q02, Q04–Q08).
Why: selected official bank statements contextualize inflation, growth and FX stability; rationale is not causal attribution (Q11, S04, T02).
When: only 8 event months in 2025; documented decisions give a bounded ex-post timing diagnostic (Q09, Q13, T11–T13).
Prevention: hypothetical alert costs are not welfare or intervention effects (Q07, Q12); propose future testing, not guaranteed prevention.

## Figures and tables
F01 sample support and class imbalance; F02 model increment relative to each comparator, positive improvement; F03 exploratory vs locked interaction with original CI; F04 producer monthly rates and realized meeting status; F05 assumed monitoring misclassification cost. Figures are data-driven; plot code in reproduction. Main manuscript table selection should be compact and renumbered in order of first citation; full tables and all scenarios remain supplementary. All captions below; adjust conference note placement per template.

F01. Country–event observation support and direction balance in the three C17 reserve scopes and C23 2025 stress test. Samples are not a balanced panel.
F02. Improvement of the frozen geopolitical hurdle model relative to climatology and matched macro-only hurdle model across three reserves and the 2025 stress test. Positive values indicate improved score; no uncertainty is implied by bars. The 2025 original support gate fails.
F03. Development and locked temporal signed interaction contrasts, with two-way clustered 95% confidence intervals, on original regression scale. Exploratory estimate is not independent confirmation.
F04. Three direct central-bank policy rate series and observed endpoint decision cadence in the 24 matched event outcomes. Markers denote documented decisions in month; carry-forward is not proof of legally impossible decisions.
F05. Mean retrospective alert loss under assumed costs of missing movements relative to false alerts, not welfare. ASEAN scope is three jurisdictions only; full uncertainty and constant-rule comparators in S01–S02.

## Alternatives rejected
Do not market the article as a sovereignty index, superior AI algorithm, proof that fragmentation causes monetary policy responses, general ASEAN causal analysis, or an intervention-prevention model. No new training, model selection, thresholds or confirmatory tests on consumed reserves. A stronger causal paper requires new identification and independent data and is beyond this evidence lock.
""")
values=calmetics[calmetics.model_id.eq(geo)].set_index('group')
yes=values.loc['Documented decision month'];no=values.loc['No documented decision month']
(root/'EVIDENCE_NARRATIVE.md').write_text(f"""# Evidence synthesis and publication boundaries

C25 authenticated 18/18 C24 review members, the manifest itself, 37 C17 full members, 28 C23 full members and 23 C24 full members. C24 audited 25 historical archives: 481 present manifested entries, 728 review-absent entries (not unique missing datasets), 139 historical decision rows. Across C17 and C23, 1,838 distinct held-out country-event rows, 12,866 model prediction events, 420 metrics were replayed in C24. These are not 12,866 independent samples. C25 does not rerun every original raw dataset or refit anything.

## Empirical results
C17 development signed contrast -4.735411 (p=.012234), locked temporal -3.246322 (p=.403823, 95% CI -11.083312 to 4.590668). Exploratory negative association not confirmed. Frozen candidate beat climatology on log loss, Brier and movement AP in all three reserves (335 geographic, 120 joint, 1,140 temporal). Against exact macro-only comparator it failed the all-three gate in each. C23 243 scored rows across 31 jurisdictions and eight 2025 event months, 7 models, no fits; candidate-vs-macro point deltas -0.004053 log loss, -0.000336 Brier, +0.010134 movement AP, but original support gate fails and incremental descriptive intervals include zero. Different vintages are not independent producers. All comparators and gates preserved.

## New institutional diagnostic
39/39 direct monthly rate levels and 24/24 direct outcomes matched. Among the 24, 16 endpoint months contained a documented decision and 8 lacked one in the transcribed chronology. Six moved, all in documented-decision months. The frozen geopolitical candidate's mean movement probability was {yes.mean_p_move:.4f} in documented-decision months and {no.mean_p_move:.4f} in the others; movement Brier scores {yes.move_brier:.4f} and {no.move_brier:.4f}. The illustrative threshold of 1/3 generated {int(yes.alerts)} alerts ({int(yes.false_alerts)} false) in documented months and {int(no.alerts)} in the other months. The matched macro model also generated five alerts (three false) in documented months and zero in others. Thus this diagnostic does not demonstrate extra alerts could have been avoided by calendar gating at this threshold. No model was changed or re-evaluated with an oracle. Observed cadence is not necessarily a preannounced schedule; no reported decision is not proof that emergency decisions were impossible. Three jurisdictions, 24 observations, no inferential p-value or independence assumption.

## Mechanisms, reasons, prevention
C18 672 focal coefficients, 0 all-method post hits; C19 1,664 coefficient rows / 1,152 distinct design rows with zero robust post hits; C20R2 reported 53,832,619 raw product records, 512 dynamic coefficients, zero post Holm hits (raw records not replayed now); C21 344 focal estimates, zero all-three robust rejections; C22 product and customs-provider checks zero all-method robust contrasts. All imply nonconfirmation under tested designs, not proof of zero effect. Seven selected official bank statements provide context around inflation, growth, stability and trade uncertainty, not causal weights. C24 288 hypothetical monitoring cost scenarios and 256 interval conditions (224 computed; 32 single-cluster held) do not establish avoided economic harm. At 2025 aggregate ratios 1, 2, 4, 9, country-resampled incremental intervals include zero.

## Research contribution
Institutional and predictive distinctions are the contribution: compare geopolitical information with matched macro state, freeze evaluation out-of-time and out-of-geography, hold claims at defined gates, contextualize realized decisions with central-bank producer documents. For law-and-institutions venue, relate findings to governance and decision discretion, not a numeric legal sovereignty claim. The bounded 12-article literature comparison is positioned against published research, not an exhaustive review or first-ever claim. Current statutory context must not be retroactive. New prospective design needs published schedules known at the prediction cutoff, archived macro vintages, truly new event windows, pre-agreed loss with institutional stakeholders, and untouched independent outcome assessment; causal mechanisms need credible exogenous identification.
""")
(root/'SUBMISSION_CHECKLIST.md').write_text("""# Submission control | checked 21 December 2026

Official CFP: https://www.jcli-bi.org/jcli/announcement/view/16
5th JCLI International Conference, Bali, 13 May 2027. Submission 12 Feb 2027; acceptance notification 5 Mar 2027. Free registration; selected papers considered for JCLI after regular peer review, not guaranteed publication. English 7,000–10,000 words including references. Chicago Manual of Style 17 full-note. Roman numbered sections and journal template. Conference CFP states abstract maximum 300 words; apply stricter journal guideline maximum 150 as conservative planning. Up to five keywords; verify current template and anonymization/title-page requirements before submission. Editable tables and sequential figures/notes; inspect final manuscript Word formatting. 
Author guidelines: https://jcli-bi.org/jcli/author-guidelines
2026 awards announcement: https://www.jcli-bi.org/jcli/announcement/view/14. Best-paper titles concerning BI personal independence and institutional design for consumer redress show legal/institutional emphasis. Not an exhaustive list of presented or published papers.
 
Before submission: confirm exact bibliographic titles, pages, DOI and full-text passages for all cited comparisons; review evaluation-period statutes and current 2026 amendments with primary texts; use Chicago footnotes; preserve blind-review version; make data and code availability precise and respect provider terms; provide balanced narrative on failed gates; ensure every figure, table and equation is cited; disclose retrospective designs, missing source history, same-ancestry validation and no intervention-effect claim; verify CFP dates again. Do not claim completed external validation, novelty superiority, causal mechanisms or prevention.
""")
(root/'reproduction').mkdir()
shutil.copyfile(Path(__file__),root/'reproduction/run_c25.py')
def package(path, files, manifest):
    rows=[]
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(files):
            name=f.relative_to(root).as_posix();b=f.read_bytes();z.writestr(name,b);rows.append({'path':name,'bytes':len(b),'sha256':sha(b)})
        z.writestr(manifest,json.dumps(rows,indent=2))
    with zipfile.ZipFile(path) as z:assert verify(z,manifest)==len(rows)
full=list(f for f in root.rglob('*') if f.is_file())
review=[f for f in full if f.suffix in ('.md','.json','.csv','.png') and not f.name.startswith('S05') and 'reproduction' not in f.parts]
package(export/'M0H_R4C25_FULL_LOCAL.zip',full,'artifact_manifest.json')
package(export/'M0H_R4C25_REVIEW.zip',review,'review_manifest.json')
print('C25 COMPLETE; FULL and REVIEW manifest replay PASS')
