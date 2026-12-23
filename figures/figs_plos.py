"""Figures 1-4 in PLOS format: Arial 8 pt or larger, TIFF at 300 dpi, plus every plotted point. usage: python figures/figs_plos.py"""
import json, glob, numpy as np, pandas as pd, matplotlib as mpl
mpl.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
R='runs/'; F='figures/'; J=lambda p: json.load(open(p)); INK,MUTE='#191919','#666666'; BLUE,ORANGE,GREEN,GREY='#257de0','#f47230','#00b894','#8c8c8c'
mpl.rcParams.update({'font.family':'Arial','font.size':8,'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.edgecolor':MUTE,'axes.linewidth':.6,'xtick.color':MUTE,'ytick.color':MUTE,'text.color':INK,'axes.labelcolor':INK,'axes.spines.top':False,'axes.spines.right':False,'xtick.major.width':.6,'ytick.major.width':.6,'xtick.major.size':2.5,'ytick.major.size':2.5,'legend.frameon':False,'pdf.fonttype':42,'axes.titlelocation':'left'})
DASH=(0,(6,4)); rng=np.random.default_rng(0)
def panel(ax,l,t,dx=-26): ax.set_title(t,pad=6); ax.annotate(l.upper(),(0,1),xycoords='axes fraction',xytext=(dx,8),textcoords='offset points',fontsize=10,fontweight='bold')
def dots(ax,x,y,c,w=.13,s=12): y=np.asarray(y); ax.scatter(x+(rng.uniform(-w,w,len(y)) if w else 0),y,s=s,color=c,lw=.4,edgecolor='white',zorder=3,clip_on=False)
def bar(ax,x,v,w=.26): ax.plot([x-w,x+w],[v,v],color=INK,lw=1.5,zorder=5,solid_capstyle='butt')
PT=[]
def pts(fig,panel,item,s,unit):
    """record every plotted value; s is indexed by embryo or by a tuple starting with embryo"""
    PT.extend(dict(figure=f'Fig {fig}',panel=panel,item=item,record=k if isinstance(k,str) else ' | '.join(map(str,k)),value=v,unit=unit) for k,v in s.items())
def save(fig,n,tab):
    import io; from PIL import Image
    b=io.BytesIO(); fig.savefig(b,dpi=300); b.seek(0); im=Image.open(b).convert('RGB'); assert im.width<=2250 and im.height<=2625,im.size
    im.save(F+f'Fig{n}.tif',dpi=(300,300),compression='tiff_lzw'); im.save(F+f'Fig{n}.png',dpi=(300,300)); pd.DataFrame(tab).to_csv(F+f'Fig{n}_summary.csv',index=False); plt.close(fig)
WIN={'10–40':range(10,41,10),'50–90':range(50,91,10),'100–200':range(100,201,10)}
def rows(fs): return pd.DataFrame([r for f in sorted(fs) for r in J(f)['rows']])
def paired(d,a='L0_corr',b='L0_causal'):
    """per embryo (mean over blocks) of a minus b, overall and by time window"""
    o={}
    for k in ['all',*WIN]: s=d.p3_local_by_stage.map(lambda q:np.mean([v for t,v in q.items() if k=='all' or int(t) in WIN[k]])); w=d.assign(s=s).groupby(['embryo','generator']).s.mean().unstack(); o[k]=w[a]-w[b]
    return pd.DataFrame(o)
def lines():
    return dict(probe=paired(rows(glob.glob(R+'after_m2_l0_corr_probe/*/block_*.json'))),duc=paired(rows(glob.glob(R+'du_confirmation/run/20261209T204531Z/main_block_*.json'))),duu=paired(rows(glob.glob(R+'du_uncompressed_confirmation/run/20261210T061314Z/fold_*.json'))),cmap=paired(rows(glob.glob(R+'cmap_confirmation_v2/run/20261219T220144Z/fold_*.json'))))
def fig1():
    p=pd.read_csv(R+'h1_dataset_differences/per_embryo.csv',low_memory=False); g=pd.read_csv(R+'h1_dataset_differences/per_stage.csv',low_memory=False); S=[('CS','CShaper\n(n = 17)'),('DUc','Li 2019\ncompressed\n(n = 6)'),('ZD','Zenodo\n(n = 5)'),('DUu','Li 2019\nuncompressed\n(n = 2)')]; col=dict(CS=BLUE,DUc=BLUE,ZD=BLUE,DUu=GREEN); tab=[]
    fig=plt.figure(figsize=(7.5,5.0)); gs=fig.add_gridspec(2,2,left=.075,right=.985,top=.95,bottom=.12,hspace=.27,wspace=.24,height_ratios=[1.05,1])
    a=fig.add_subplot(gs[0,:]); a.axis('off'); a.set(xlim=(0,100),ylim=(8.3,-.9)); a.annotate('A',(0,1),xycoords='axes fraction',xytext=(-26,2),textcoords='offset points',fontsize=10,fontweight='bold')
    H=[(0,'Source'),(20,'Open'),(27,'Evaluation'),(37.5,'Mounting'),(50,'Role in this study'),(90,'Decision')]; [a.text(x,-.25,t,fontweight='bold',va='center') for x,t in H]; a.plot([0,100],[.35]*2,color=INK,lw=.8)
    T=[('CShaper Sample04–20','17','–','compressed','training; internal comparisons','see Table 1'),('Li 2019, compressed','6','21 (+1)','compressed','description; external test','not met'),('Li 2019, uncompressed','2','8','uncompressed','method development, training; within-source test','met'),('CMap wild type','–','8','uncompressed','within-source test','met'),('CMap mutants','4','–','uncompressed','description','–'),('Zenodo','5','45','compressed','description; within-source test planned','not run'),('Standard Dataset 1','46','–','compressed','description; includes the 17 CShaper embryos','–'),('Total records','80','82 (+1)','','','')]
    for i,r in enumerate(T):
        y=1+i*.97
        if i%2==0: a.add_patch(Rectangle((-.5,y-.48),100.5,.96,color='#f4f4f4',lw=0))
        [a.text(x,y,t,va='center',fontweight='bold' if i==7 else 'normal') for (x,_),t in zip(H,r)]
    a=fig.add_subplot(gs[1,0])
    for j,k in enumerate((24,50,100)):
        for i,(s,l) in enumerate(S):
            v=pd.to_numeric(p[p.dataset==s].set_index('embryo')[f't_since_4_{k}']).dropna(); pts(1,'B',f'{s}, {k} nuclei',v,'min'); x=j+(i-1.5)*.2; dots(a,x,v,col[s],.045,10); bar(a,x,v.median(),.08); tab.append(dict(panel='b',item=k,source=s,n=len(v),median=v.median()))
    a.set(xticks=range(3),xlabel='Nuclei reached',ylabel='Time since the 4-cell stage (min)',ylim=(0,None)); a.set_xticklabels(['24','50','100']); panel(a,'b','Developmental clock'); a.text(2.42,8,'left to right in each group:\nCShaper, Li compressed,\nZenodo, Li uncompressed',ha='right',color=MUTE,fontsize=8)
    a=fig.add_subplot(gs[1,1])
    for i,(s,l) in enumerate(S): v=pd.to_numeric(g[(g.dataset==s)&(g.stage==100)].set_index('embryo').range_lr).dropna(); pts(1,'C',s,v,'um'); dots(a,i,v,col[s]); bar(a,i,v.median()); tab.append(dict(panel='c',item='LR width',source=s,n=len(v),median=v.median()))
    a.set(xticks=range(4),ylabel='Left–right width of nuclei (µm)',ylim=(0,None)); a.set_xticklabels([l for _,l in S]); panel(a,'c','Width at 100 nuclei')
    [a.scatter([],[],color=c,s=12,label=l) for c,l in((BLUE,'compressed'),(GREEN,'uncompressed'))]; a.legend(loc='lower right',handletextpad=.2); save(fig,1,tab); return tab
def fig2():
    g=rows([f for f in glob.glob(R+'run_m2_gate/gate_20261205_003000_PST/fold_*.json')]); c=rows(glob.glob(R+'run_m2_l0_causal_diag/diag_*/fold_*.json')); A=[('R','Real embryos'),('L0','Lookup, known'),('L0_causal','Lookup, causal'),('c60','Learned model')]; print('gate',g.generator.value_counts().to_dict(),'diag',c.generator.value_counts().to_dict())
    u=pd.concat([g[g.generator!='L0_causal'],c[c.generator=='L0_causal']]).groupby(['generator','fold_id','embryo']).p3_local_macro.mean().unstack(0); u=u[[k for k,_ in A]]; assert len(u)==51 and u.notna().all().all(); tab=[dict(panel='a',item=k,n=51,mean=u[k].mean()) for k,_ in A]; ov=pd.concat([g[g.generator!='L0_causal'],c[c.generator=='L0_causal']]).groupby('generator').overlap_lt_p01_real_macro.mean()
    fig,ax=plt.subplots(1,3,figsize=(7.5,2.9),gridspec_kw=dict(width_ratios=[1.15,1.5,1.05],wspace=.45)); fig.subplots_adjust(left=.075,right=.99,top=.87,bottom=.25); C=dict(R=INK,L0=GREY,L0_causal=GREY,c60=BLUE); m=u.groupby('embryo').mean(); [pts(2,'A',k,m[k],'normalised score') for k,_ in A]; q2=pd.concat([g[g.generator!='L0_causal'],c[c.generator=='L0_causal']]).groupby(['generator','embryo']).overlap_lt_p01_real_macro.mean(); [pts(2,'C',k,100*q2[k],'%') for k,_ in A]
    a=ax[0]
    for i,(k,l) in enumerate(A): dots(a,i,m[k],C[k]); bar(a,i,u[k].mean())
    a.set(xticks=range(4),xlim=(-.5,3.5),ylabel='Local layout error (lower is better)'); a.set_xticklabels([l for _,l in A],rotation=45,ha='right',rotation_mode='anchor'); panel(a,'a','Error by predictor')
    a=ax[1]; d=(u.c60-u.L0); e=d.groupby('embryo').mean().sort_values(); pts(2,'B','learned minus lookup',e,'normalised score'); a.axhline(0,color=MUTE,lw=.8); a.vlines(range(17),0,e,color='#cccccc',lw=1); a.scatter(range(17),e,s=16,color=[BLUE if v<0 else ORANGE for v in e],lw=.4,edgecolor='white',zorder=3); a.axhspan(*J(R+'run_m2_gate/gate_20261205_003000_PST/gate_summary.json')['bootstrap_interval'],color='#ececec',lw=0,zorder=0); a.set(xticks=range(17),ylabel='Learned minus lookup'); a.set_xticklabels([x[-2:] for x in e.index],fontsize=8,rotation=90); a.set_xlabel('Embryo (Sample number)'); a.axhline(d.mean(),color=INK,lw=1.1,ls=DASH); a.text(0,d.mean()+.0008,f'mean +{d.mean():.4f}',va='bottom'); a.text(16.4,-.0062,'lookup better: 10 of 17',color=INK,ha='right'); panel(a,'b','Difference by embryo',-30)
    s=J(R+'run_m2_gate/gate_20261205_003000_PST/gate_summary.json'); tab+=[dict(panel='b',item='c60-L0',n=51,mean=d.mean(),low=s['bootstrap_interval'][0],high=s['bootstrap_interval'][1]),dict(panel='b',item='embryos lookup better',n=17,mean=int((e>0).sum()))]
    a=ax[2]
    for i,(k,l) in enumerate(A): a.bar(i,100*ov[k],color=C[k],width=.62); a.text(i,100*ov[k]+.4,f'{100*ov[k]:.1f}',ha='center'); tab.append(dict(panel='c',item=k,mean=100*ov[k]))
    a.set(xticks=range(4),ylabel='Nuclei too close (%)'); a.set_xticklabels([l for _,l in A],rotation=45,ha='right',rotation_mode='anchor'); panel(a,'c','Crowding'); save(fig,2,tab); return tab
def fig3():
    L=lines(); tab=[]; K=[('probe','CShaper\ninternal\nprobe\n(n = 13)',GREY),('duc','Li 2019,\ncompressed,\nexternal\n(n = 21)',ORANGE),('duu','Li 2019,\nuncompressed,\nwithin-source\n(n = 8)',BLUE)]; cm=pd.DataFrame([x for f in glob.glob(R+'cmap_confirmation_v2/run/20261219T220144Z/fold_*.json') for x in J(f)['deltas']]).groupby('embryo')[['local_um','local_normalized']].mean(); assert np.allclose(cm.local_normalized,L['cmap']['all'].loc[cm.index])
    fig,ax=plt.subplots(1,3,figsize=(7.5,3.3),gridspec_kw=dict(width_ratios=[1.75,.85,1.45],wspace=.52)); fig.subplots_adjust(left=.1,right=.975,top=.9,bottom=.24)
    a=ax[0]; a.axhline(0,color=MUTE,lw=.8)
    for i,((k,l,c),th) in enumerate(zip(K,(-.010,-.005,-.002))): v=L[k]['all']; pts(3,'A',k,v,'normalised score'); dots(a,i,v,c); bar(a,i,v.mean()); a.plot([i-.36,i+.36],[th]*2,color=INK,lw=.9,ls=(0,(2,1.5)),zorder=4); a.text(i,.0232,f'{(v<0).sum()}/{len(v)} lower',ha='center'); tab.append(dict(panel='a',item=k,n=len(v),mean=v.mean(),lower=(v<0).sum()))
    a.set(xticks=range(3),xlim=(-.5,2.5),ylim=(-.031,.026),ylabel='Neighbour-correlated minus causal\nlookup (normalised error)'); a.set_xticklabels([l for _,l,_ in K]); panel(a,'a','Three tests, normalised score',-34)
    a=ax[1]; a.axhline(0,color=MUTE,lw=.8); v=cm.local_um; pts(3,'B','cmap',v,'um'); GP=[['WT_Sample7'],['WT_Sample1','WT_Sample8'],['WT_Sample4','WT_Sample5'],['WT_Sample2'],['WT_Sample3'],['WT_Sample6']]; [a.scatter([i]*len(q),v[q],s=14,color=BLUE,lw=.4,edgecolor='white',zorder=3) for i,q in enumerate(GP)]; a.axhline(v.mean(),color=INK,lw=1.5,zorder=2); a.plot([-.5,5.5],[-.02]*2,color=INK,lw=.9,ls=(0,(2,1.5)),zorder=4); a.text(2.5,.0045,'8/8 lower',ha='center'); a.set(xticks=range(6),xlim=(-.6,5.6),xlabel='Imaging-date group',ylim=(-.06,.0105),ylabel='Difference (µm)'); a.set_xticklabels(range(1,7)); panel(a,'b','CMap, within-source',-34); tab.append(dict(panel='b',item='cmap um',n=8,mean=v.mean(),lower=(v<0).sum()))
    a=ax[2]; a.axhline(0,color=MUTE,lw=.8); C=[('probe',GREY,'CShaper probe','o'),('duc',ORANGE,'Li compressed, external','s'),('duu',BLUE,'Li uncompressed','^'),('cmap',BLUE,'CMap','D')]
    for j,(k,c,l,mk) in enumerate(C):
        y=[L[k][w].mean() for w in WIN]; [pts(3,'C',f'{k}, {w} min',L[k][w],'normalised score') for w in WIN]; a.plot(range(3),y,color=c,lw=1.5,marker=mk,ms=5,mec='white',mew=.5,label=l,ls='-' if k!='cmap' else (0,(4,1.5))); tab+=[dict(panel='c',item=k,window=w,n=len(L[k]),mean=q,lower=(L[k][w]<0).sum()) for w,q in zip(WIN,y)]
    a.set(xticks=range(3),xlim=(-.2,2.2),ylim=(-.021,.045),xlabel='Time since the 4-cell stage (min)',ylabel='Mean difference (normalised)'); a.set_xticklabels(list(WIN)); a.legend(loc='upper right',labelspacing=.25,borderaxespad=0,handlelength=2); panel(a,'c','By time window',-34); save(fig,3,tab); return tab
EM=lambda d: 'embryo' if 'embryo' in d else 'fold'
def fig4():
    tab=[]; fig=plt.figure(figsize=(7.5,5.4)); gs=fig.add_gridspec(2,6,left=.095,right=.99,top=.94,bottom=.1,hspace=.55,wspace=1.5)
    d=pd.read_csv(R+'three_arm_eval/main.csv'); s=pd.read_csv(R+'three_arm_eval/summary.csv'); a=fig.add_subplot(gs[0,:3]); a.axhline(0,color=MUTE,lw=.8)
    for i,(k,l) in enumerate((('d_early','26–28 nuclei'),('d_late','44–45 nuclei'),('d','Mean of both\n(primary)'))): pts(4,'A',k,d.set_index(EM(d))[k],'normalised score'); dots(a,i,d[k],BLUE if k=='d' else GREY); bar(a,i,d[k].mean()); tab.append(dict(panel='a',item=k,n=17,mean=d[k].mean(),lower=(d[k]<0).sum()))
    a.set(xticks=range(3),xlim=(-.5,2.5),ylabel='Force model minus projection\n(normalised error)'); a.set_xticklabels(['26–28 nuclei','44–45 nuclei','Mean of both\n(primary)']); panel(a,'a','Forces between nuclei',-34)
    q=pd.read_csv(R+'l2b_static/frames.csv'); q=q[(q.condition=='c1')&(q.status=='converged')]; f=pd.read_csv(R+'fg_screen/frames.csv'); ST=['4–11','12–23','24–49']
    for ax_,t,col,th,l,yl,pp in((q,'dice_med','dice_med',.85,'b','Cell overlap (Dice)','Cell shapes from segmented cells'),(f,'d_fg','d_fg',.94,'c','Whole-embryo overlap (Dice)','Occupied space')):
        a=fig.add_subplot(gs[0,3:] if l=='b' else gs[1,:3])
        for i,x in enumerate(ST): v=ax_[ax_.stage==x][col]; pts(4,l.upper(),f'{x} nuclei',ax_[ax_.stage==x].set_index([EM(ax_),'frame'])[col],'Dice'); dots(a,i,v,BLUE); bar(a,i,v.median()); tab.append(dict(panel=l,item=x,n=len(v),median=v.median()))
        a.axhline(th,color=INK,lw=.9,ls=(0,(2,1.5))); a.text(2.48,th+.001,'required',ha='right',va='bottom'); a.set(xticks=range(3),xlim=(-.5,2.5),xlabel='Nuclei',ylabel=yl); a.set_xticklabels(ST); a.set_ylim(None,th+(.018 if l=='b' else .008)); panel(a,l,pp,-34)
    m=pd.read_csv(R+'shape_feedback/main.csv'); r=m.iloc[0]; b=pd.read_csv(R+'shape_feedback/by_fold.csv'); re=pd.read_csv(R+'three_arm_eval/r_by_embryo.csv')
    tab+=[dict(panel='d',item='spread ratio, '+k,n=17,mean=v) for k,v in (('no feedback',r.r_n),('feedback',r.r_f))]
    a=fig.add_subplot(gs[1,3:]); w=b.pivot_table(index=['fold','landmark'],columns='arm',values=['a','e']); z={k:w[k]['F']-w[k]['N'] for k in 'ea'}; a.axhline(0,color=MUTE,lw=.8)
    for i,k in enumerate('ea'): pts(4,'D','sample to observation' if k=='e' else 'sample to sample',z[k],'normalised distance'); dots(a,i,z[k],ORANGE); bar(a,i,z[k].mean()); tab.append(dict(panel='d',item={'e':'distance to observation','a':'distance between samples'}[k],n=34,mean=z[k].mean(),lower=int((z[k]<0).sum())))
    a.set(xticks=[0,1],xlim=(-.5,1.5),ylabel='Feedback minus no feedback\n(normalised distance)'); a.set_xticklabels(['Sample to\nobservation','Sample to\nsample']); a.text(1.48,-.03,f'spread ratio {r.r_n:.2f} without,\n{r.r_f:.2f} with feedback\n(0.50 required)',ha='right',va='top'); panel(a,'d','Effect of shape feedback',-34); save(fig,4,tab); return tab
if __name__=='__main__':
    import os; os.makedirs(F,exist_ok=True); [f() for f in (fig1,fig2,fig3,fig4)]; q=pd.DataFrame(PT); NM=dict(CS='CShaper',DUc='Li 2019 compressed',DUu='Li 2019 uncompressed',ZD='Zenodo',R='Real embryos',L0='Lookup, known division times',L0_causal='Lookup, causal',c60='Learned model',probe='CShaper internal probe',duc='Li 2019 compressed, external',duu='Li 2019 uncompressed, within-source',cmap='CMap, within-source',d_early='26-28 nuclei',d_late='44-45 nuclei',d='Mean of both (primary)'); q['item']=[', '.join([NM.get(x.split(', ')[0],x.split(', ')[0]),*x.split(', ')[1:]]) for x in q['item']]; q.to_csv(F+'S1_Data.csv',index=False); print(q.groupby(['figure','panel','item'],sort=False).value.agg(['size','mean','median']).round(5).to_string())
