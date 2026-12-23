"""Render final JCLI figures from the frozen extracts in source_data.
Requires Python, numpy, pandas, matplotlib and Pillow. No network or fitting.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, ticker
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch, Polygon, Patch
from matplotlib.lines import Line2D
from PIL import Image

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'source_data'
OUT=ROOT/'figures'; OUT.mkdir(exist_ok=True)
plt.rcParams.update({
    'font.family':'Liberation Sans','font.size':7.5,'axes.labelsize':7.5,
    'axes.titlesize':8.5,'axes.titleweight':'bold','xtick.labelsize':7,
    'ytick.labelsize':7,'axes.linewidth':.65,'xtick.major.width':.65,
    'ytick.major.width':.65,'xtick.major.size':2.8,'ytick.major.size':2.8,
    'legend.fontsize':7,'legend.frameon':False,'pdf.fonttype':42,
    'ps.fonttype':42,'svg.fonttype':'none','figure.facecolor':'white',
    'axes.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,
    'axes.labelpad':3,'savefig.facecolor':'white','text.color':'#172A3A',
    'axes.labelcolor':'#172A3A','xtick.color':'#172A3A','ytick.color':'#172A3A'
})
INK='#172A3A'; BLUE='#31688E'; TEAL='#208A87'; ORANGE='#C76F35'; LIGHT='#DCE3E7'; GRAY='#677987'; PALE='#ECF5F4'; AMBER='#A55D19'; AMBER_BG='#FBF0DE'; NAVY='#203E56'
def read(n): return pd.read_csv(DATA/n)
def panel(ax,l,title):
    ax.text(-.03,1.14,l,transform=ax.transAxes,ha='left',va='bottom',weight='bold',fontsize=11,color=INK)
    ax.text(.065,1.14,title,transform=ax.transAxes,ha='left',va='bottom',weight='bold',fontsize=8.5,color=INK)
def clean(ax,axis='x'):
    ax.grid(axis=axis,color='#DBE2E5',linewidth=.45,zorder=0)
    ax.set_axisbelow(True)
def save(fig,stem):
    fig.savefig(OUT/(stem+'.pdf'))
    fig.savefig(OUT/(stem+'.png'),dpi=600)
    with Image.open(OUT/(stem+'.png')) as im:
        im.convert('RGB').save(OUT/(stem+'.tif'),compression='tiff_lzw',dpi=(600,600))
    plt.close(fig)

metrics=read('T03_all_model_metrics.csv')
assoc=read('T05_all_association_contrasts.csv')
cost=read('MANUSCRIPT_COST_TABLE_2025.csv')
levels=read('T09_producer_levels.csv')
calendar=read('T11_calendar_outcomes.csv')
scopes=['C17_TEMPORAL','C17_GEOGRAPHIC','C17_JOINT','C23_ALL']
names=['Temporal','Geographical','Joint','2025†']
base='BASELINE__NONE__NO_CHANGE__0__0'
geo='HURDLE__state_macro_geo__HGB__4__42'
macro='HURDLE__state_macro__HGB__4__42'
rows=metrics[metrics.model_id.eq(base)].set_index('scope').loc[scopes]
assert rows.rows.tolist()==[1140,335,120,243]
assert len(calendar)==24 and calendar.movement.sum()==6 and calendar.documented_endpoint_decision.sum()==16
assert calendar.loc[~calendar.documented_endpoint_decision,'movement'].sum()==0
assert len(levels)==39 and np.allclose(levels.BIS_rate,levels.producer_rate)
assert len(cost)==16 and cost.loc[cost.scope.isin(['C23_ASEAN','C23_INDONESIA']),'delta_mean'].eq(0).all()

# Figure 1 — seven related, auditable empirical panels at 183 mm width.
fig=plt.figure(figsize=(7.20,9.12))
a=fig.add_axes([.133,.799,.335,.131]); b=fig.add_axes([.608,.799,.355,.131])
c=fig.add_axes([.133,.579,.335,.153]); d=fig.add_axes([.608,.579,.355,.153])
e=fig.add_axes([.133,.312,.335,.139]); f=fig.add_axes([.608,.312,.355,.139])
g=fig.add_axes([.133,.065,.830,.155])
panel(a,'a','Evaluation support')
for t in a.texts:t.set_y(1.30)
N=rows.rows.to_numpy()
direction=np.c_[rows.down,N-rows.down-rows.up,rows.up]/N[:,None]*100
left=np.zeros(4)
for i,(label,color) in enumerate([('Decrease',ORANGE),('Unchanged',LIGHT),('Increase',TEAL)]):
    a.barh(np.arange(4),direction[:,i],left=left,height=.58,color=color,edgecolor='white',linewidth=.4,label=label,zorder=3); left+=direction[:,i]
for i,n in enumerate(N): a.text(102,i,f'{n:,}',va='center',fontsize=7,color=INK)
a.set_xlim(0,122); a.set_xticks([0,25,50,75,100]); a.set_xlabel('Outcome composition (%)')
a.set_yticks(range(4),names);a.invert_yaxis();a.spines['left'].set_visible(False);a.tick_params(axis='y',length=0)
a.legend(loc='lower left',bbox_to_anchor=(-.018,1.015),ncol=3,handlelength=1.0,columnspacing=.65,borderaxespad=0,fontsize=6.5)
clean(a)

panel(b,'b','Signed association')
for t in b.texts:t.set_y(1.30)
spec=['development_replay','primary_signed_contrast','state_macro_adjusted','country_year_adjusted']
ar=assoc.set_index('spec').loc[spec]
y=np.arange(len(ar))
b.axvline(0,ls=(0,(3,2)),lw=.8,color=GRAY,zorder=1)
for i,(_,r) in enumerate(ar.iterrows()):
    col=BLUE if i==0 else ORANGE if i==1 else GRAY
    b.errorbar(r.estimate,i,xerr=[[r.estimate-r.ci_low],[r.ci_high-r.estimate]],fmt='o' if i!=1 else 'D',mfc=col if i<2 else 'white',mec=col,ms=4.5,ecolor=col,elinewidth=1.05,capsize=2,zorder=3)
b.set_yticks(y,['Development','Temporal','State adjusted','Country-year FE']);b.invert_yaxis()
b.set_xlim(-16,16);b.set_xticks([-15,-10,-5,0,5,10,15]);b.set_xlabel('Signed contrast (95% CI)')
b.tick_params(axis='y',length=0);b.spines['left'].set_visible(False);clean(b)

# Both heatmaps report the same directed raw metric differences and share a scale.
# Positive = improvement for all columns; no post-holdout candidate reselection.
m=metrics.set_index(['scope','model_id'])
def improvement(comp):
    v=[]
    for s in scopes:
        r=m.loc[(s,geo)];q=m.loc[(s,comp)]
        v.append([q.logloss-r.logloss,q.brier-r.brier,r.move_ap-q.move_ap])
    return np.array(v)
cm=colors.LinearSegmentedColormap.from_list('improve',[ORANGE,'#FCFCFC',TEAL])
# Symmetric nonlinear normalization allows small incremental losses/gains to remain visible.
norm=colors.SymLogNorm(linthresh=.008,linscale=.65,vmin=-.22,vmax=.22,base=10)
def heat(ax,arr,l,title):
    panel(ax,l,title)
    for t in ax.texts:t.set_y(1.075)
    ax.imshow(arr,cmap=cm,norm=norm,aspect='auto',interpolation='nearest')
    ax.set_xticks(range(3),['Log loss','Brier','Move AP'])
    ax.set_yticks(range(4),names);ax.tick_params(length=0,pad=3)
    for r in range(4):
        for q in range(3):
            v=arr[r,q]
            shade=cm(norm(v))
            lum=.2126*shade[0]+.7152*shade[1]+.0722*shade[2]
            ax.text(q,r,f'{v:+.4f}',ha='center',va='center',fontsize=7.15,color='white' if lum<.49 else INK,weight='bold' if v<0 else 'normal')
    for k in np.arange(-.5,4,1):ax.axhline(k,color='white',lw=.8)
    for k in np.arange(-.5,3,1):ax.axvline(k,color='white',lw=.8)
    for sp in ax.spines.values():sp.set_visible(False)
heat(c,improvement(base),'c','Against climatology')
heat(d,improvement(macro),'d','Against matched macro model')
# A single color key for both heatmaps; sign is encoded numerically and by a diverging scale.
cax=fig.add_axes([.351,.535,.285,.012])
cb=fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm,cmap=cm),cax=cax,orientation='horizontal',ticks=[-.1,-.01,0,.01,.1])
cb.ax.set_xticklabels(['−0.10','−0.01','0','+0.01','+0.10'],fontsize=6)
cb.outline.set_linewidth(.35);cb.ax.tick_params(length=2,pad=1)
fig.text(.338,.541,'Directed score improvement',ha='right',va='center',fontsize=6.7)

panel(e,'e','2025 monitoring-cost difference')
for t in e.texts:t.set_y(1.35)
co=cost[cost.scope.eq('C23_ALL')].sort_values('ratio')
x=np.arange(4);v=co.delta_mean.to_numpy()
e.axhline(0,ls=(0,(3,2)),lw=.75,color=GRAY)
for offset,prefix,col,marker in [(-.09,'country',BLUE,'o'),(.09,'month',ORANGE,'s')]:
    low=co[prefix+'_lo'].to_numpy();high=co[prefix+'_hi'].to_numpy()
    e.errorbar(x+offset,v,yerr=[v-low,high-v],fmt=marker,ms=3.8,color=col,mfc='white',mew=.9,elinewidth=1.0,capsize=2,zorder=4,label='Country' if prefix=='country' else 'Month')
e.plot(x,np.zeros(4),linestyle='none',marker='D',ms=3.25,mfc=TEAL,mec=TEAL,zorder=5,label='ASEAN / ID tie')
e.set_xticks(x,['1:1','2:1','4:1','9:1']);e.set_xlabel('Miss : false-alert cost')
e.set_ylabel('Geo − macro loss');e.set_ylim(-.12,.09);e.set_yticks([-.10,-.05,0,.05]);clean(e,'y')
e.legend(loc='lower left',bbox_to_anchor=(-.02,1.02),ncol=3,handletextpad=.28,columnspacing=.7,fontsize=6.3,borderaxespad=0)

# Calendar panel: use 24 actual matched endpoints, not all monthly policy moves.
panel(f,'f','Matched decision-month outcomes')
for t in f.texts:t.set_y(1.35)
ends=sorted(calendar.end_period.unique()); country=['ID','MY','TH']
assert len(ends)==8
for i,cc in enumerate(country):
    dd=calendar[calendar.REF_AREA.eq(cc)].set_index('end_period').loc[ends]
    for j,(per,r) in enumerate(dd.iterrows()):
        decision=bool(r.documented_endpoint_decision); movement=bool(r.movement)
        fc=ORANGE if movement else TEAL if decision else LIGHT
        f.add_patch(Rectangle((j-.43,i-.34),.86,.68,facecolor=fc,edgecolor='white',linewidth=.3))
        if movement:f.plot(j,i,marker='v',mfc='white',mec='white',ms=4.5,linestyle='none')
f.set_xlim(-.5,7.5);f.set_ylim(2.7,-.65)
f.set_xticks(range(8),[pd.Period(x,'M').strftime('%b')+("'26" if x[:4]=='2026' else '') for x in ends],rotation=0)
f.set_yticks(range(3),['Indonesia','Malaysia','Thailand']);f.tick_params(length=0,pad=4)
for sp in f.spines.values():sp.set_visible(False)
f.legend(handles=[Patch(facecolor=ORANGE,label='Decision + cut'),Patch(facecolor=TEAL,label='Decision + hold'),Patch(facecolor=LIGHT,label='No documented decision')],loc='lower left',bbox_to_anchor=(-.01,1.01),ncol=2,handlelength=1,columnspacing=.6,fontsize=6.05,borderaxespad=0)

panel(g,'g','Direct central-bank policy-rate observations')
periods=sorted(levels.period.unique()); xx=np.arange(len(periods))
for cc,col,lab in [('ID',BLUE,'Indonesia'),('MY',TEAL,'Malaysia'),('TH',ORANGE,'Thailand')]:
    r=levels[levels.REF_AREA.eq(cc)].set_index('period').loc[periods]
    val=r.producer_rate.to_numpy()
    g.step(xx,val,where='post',lw=1.35,color=col,label=lab)
    g.scatter(xx,val,s=10,facecolor='white',edgecolor=col,linewidth=.7,zorder=3)
    mark=r.mapping.eq('DECISION_IN_MONTH').to_numpy()
    g.scatter(xx[mark],val[mark],s=16,facecolor=col,edgecolor=col,linewidth=.7,zorder=4)
    g.text(12.18,val[-1]+.025,lab,fontsize=7,color=col,ha='left',va='center',weight='bold')
g.set_xlim(-.18,14.0);g.set_ylim(.85,6.05);g.set_yticks([1,2,3,4,5,6]);g.set_ylabel('Policy rate (%)')
g.set_xticks(xx,[pd.Period(x,'M').strftime('%b')+("'26" if x.startswith('2026') else ("'25" if x=='2025-01' else '')) for x in periods]);clean(g,'y')
g.legend(handles=[Line2D([0],[0],marker='o',color=GRAY,markerfacecolor=GRAY,ls='none',markersize=4,label='Documented decision'),Line2D([0],[0],marker='o',color=GRAY,markerfacecolor='white',ls='none',markersize=4,label='Carry-forward')],loc='upper center',bbox_to_anchor=(.53,-.22),ncol=2,handletextpad=.4,columnspacing=1.4,fontsize=7)
save(fig,'Figure_1_Empirical_Evidence')

# Figure 2 — compact original visual encoding of the M1B conceptual procedure.
# Only short functional labels; no explanatory paragraphs or decorative imagery.
def canvas(fig,rect,l,title):
    ax=fig.add_axes(rect);ax.set_xlim(0,100);ax.set_ylim(0,100);ax.axis('off')
    ax.text(0,103,l,fontsize=11,weight='bold',ha='left',va='bottom')
    ax.text(7 if rect[2]<.6 else 3.5,103,title,fontsize=8.5,weight='bold',ha='left',va='bottom')
    return ax
def node(ax,x,y,w,h,label,fc=PALE,ec=TEAL,tc=INK,sz=7.5,weight='normal',style='round'):
    box=FancyBboxPatch((x,y),w,h,boxstyle=f'{style},pad=0.25,rounding_size=1.7' if style=='round' else 'square,pad=0.25',fc=fc,ec=ec,lw=.85,zorder=3)
    ax.add_patch(box);ax.text(x+w/2,y+h/2,label,ha='center',va='center',color=tc,fontsize=sz,weight=weight,linespacing=1.08,zorder=4)
    return box
def arr(ax,x1,y1,x2,y2,col=TEAL,ls='-',rad=0,lw=1.0):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=8,lw=lw,color=col,linestyle=ls,connectionstyle=f'arc3,rad={rad}',shrinkA=0,shrinkB=0,zorder=2))
def label(ax,x,y,s,**kw):ax.text(x,y,s,fontsize=6.8,ha='center',va='center',color=kw.pop('color',GRAY),**kw)
def diamond(ax,cx,cy,w,h,s):
    ax.add_patch(Polygon([(cx-w/2,cy),(cx,cy+h/2),(cx+w/2,cy),(cx,cy-h/2)],closed=True,fc='white',ec=TEAL,lw=.95,zorder=3))
    ax.text(cx,cy,s,ha='center',va='center',fontsize=7.1,zorder=4)

fig=plt.figure(figsize=(7.20,5.85))
a=canvas(fig,[.045,.687,.91,.249],'a','Evidence qualification and abstention')
# Input streams, independent gate and assistance/bypass
node(a,1,62,17,25,'Macro + trade\nexposure')
node(a,1,25,17,25,'Policy records')
diamond(a,36,56,23,55,'Quality +\nauthority')
node(a,53,65,20,26,'Matched risk\nscreen',fc='#E7F0F8',ec=BLUE)
node(a,53,16,20,26,'Withhold model\nassistance',fc=AMBER_BG,ec=AMBER)
node(a,81,65,18,26,'Evidence\nbrief',fc='#E7F0F8',ec=BLUE,weight='bold')
node(a,81,16,18,26,'Ordinary\nmonitoring',fc='white',ec=GRAY)
arr(a,18,74.5,24.5,60);arr(a,18,37.5,24.5,51)
arr(a,47.5,56,53,78,col=BLUE);label(a,44.5,90,'Qualified',color=BLUE)
arr(a,47.5,56,53,29,col=AMBER);label(a,40,15,'Unqualified',color=AMBER)
arr(a,73,78,81,78,col=BLUE);arr(a,73,29,81,29,col=GRAY)
# Limits attached to the risk branch, not asserted as deployment.
label(a,63,57,'If validated + authorized',color=BLUE)

b=canvas(fig,[.045,.377,.91,.252],'b','Decision routing and statutory authority')
# separation between information review and lawfully empowered decisions
b.add_patch(Rectangle((66,3),33,91,facecolor='#EDF2F6',edgecolor='none',zorder=0))
b.plot([65,65],[3,94],color=NAVY,lw=1,ls=(0,(3,2)))
label(b,82.5,98,'Statutory authority',color=NAVY,weight='bold')
node(b,1,65,20,25,'Evidence brief /\nordinary review',fc='white',ec=GRAY)
node(b,29,65,27,25,'Calendar +\nexpert context')
node(b,70,65,19,25,'Board / MPC',fc=NAVY,ec=NAVY,tc='white',weight='bold')
node(b,1,13,20,25,'Exceptional\nfacts',fc=AMBER_BG,ec=AMBER)
node(b,29,13,27,25,'Verify legal\nconditions',fc=AMBER_BG,ec=AMBER)
node(b,70,13,19,25,'Authorized\nexceptional body',fc=NAVY,ec=NAVY,tc='white',sz=7)
arr(b,21,77.5,29,77.5,col=GRAY);arr(b,56,77.5,70,77.5,col=NAVY)
arr(b,21,25.5,29,25.5,col=AMBER);arr(b,56,25.5,70,25.5,col=AMBER)
label(b,43,48,'Independent statutory route',color=AMBER)
# Both pathways are subject to authorized action or inaction; not a model output.
# right-side decision terminators
arr(b,89,77.5,94,77.5,col=NAVY);arr(b,89,25.5,94,25.5,col=NAVY)
b.scatter([96,96],[77.5,25.5],marker='o',s=28,facecolor='white',edgecolor=NAVY,lw=1.1,zorder=4)
label(b,95,54,'Action /\ninaction',color=NAVY)

c=canvas(fig,[.045,.065,.445,.242],'c','Accountability loop')
node(c,2,60,41,26,'Timestamped\nevidence',fc='white',ec=GRAY)
node(c,56,60,41,26,'Reasons +\nalternatives',fc='white',ec=GRAY)
node(c,56,11,41,26,'Authorized\nrecord / disclosure',fc='white',ec=GRAY,sz=7)
node(c,2,11,41,26,'Audit +\ncorrection',fc='white',ec=GRAY)
arr(c,43,73,56,73,col=GRAY);arr(c,76.5,60,76.5,37,col=GRAY);arr(c,56,24,43,24,col=GRAY);arr(c,22.5,37,22.5,60,col=GRAY)

d=canvas(fig,[.522,.065,.433,.242],'d','Institutional adaptation')
node(d,24,72,52,22,'Shared evidence protocol',fc=PALE,ec=TEAL,weight='bold',sz=7)
xs=[1,34.5,68]
labels=['BI','BNM','BOT']
body=['Board of\nGovernors','MPC','MPC']
for x,cc,bo in zip(xs,labels,body):
    node(d,x,36,31,20,cc,fc='#EDF2F6',ec=NAVY,weight='bold',sz=8)
    node(d,x,5,31,20,bo,fc=NAVY,ec=NAVY,tc='white',sz=7.2)
    arr(d,50,72,x+15.5,56,col=TEAL)
    arr(d,x+15.5,36,x+15.5,25,col=NAVY)
save(fig,'Figure_2_Mandate_Preserving_Governance')
