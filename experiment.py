from pathlib import Path
from itertools import combinations
import io, zipfile, json, platform, hashlib
import numpy as np
import pandas as pd
from scipy.stats import norm, binomtest
from sklearn.model_selection import train_test_split
import sklearn, scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent
OUT=ROOT/'results'; FIG=ROOT/'figures'
OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
CLASSES=['DERMASON','SIRA']; FEATURES=['Area','AspectRation','Solidity']
SHORT=['Area','Aspect ratio','Solidity']; NAMES=['Full','Drop area','Drop aspect','Drop solidity','Random drop','Prior only']
SEED=20261225; ALPHA=0.5
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def ingest():
    src=ROOT/'data/uci_dry_bean_original.zip'
    with zipfile.ZipFile(src) as z:
        path=[f for f in z.namelist() if f.endswith('.xlsx')][0]
        raw=pd.read_excel(io.BytesIO(z.read(path)))
    features=[x for x in raw if x!='Class']
    assert raw.shape==(13611,17) and raw.isna().sum().sum()==0 and len(features)==16
    df=raw.assign(source_row=np.arange(len(raw))+2)
    dupl=int(raw.duplicated().sum())
    df=df.drop_duplicates(subset=features+['Class']).copy()
    conflict=df.groupby(features,dropna=False)['Class'].transform('nunique')>1
    conflict_count=int(conflict.sum())
    clean=df.loc[~conflict & df.Class.isin(CLASSES)].copy()
    train,test=train_test_split(clean,test_size=.30,random_state=SEED,stratify=clean.Class)
    assert not set(train.source_row)&set(test.source_row)
    assert not set(map(tuple,train[features].to_numpy()))&set(map(tuple,test[features].to_numpy()))
    clean[['source_row','Class']+FEATURES].to_csv(OUT/'clean_selected.csv',index=False)
    pd.concat([train.assign(split='train'),test.assign(split='test')])[['source_row','Class','split']].sort_values('source_row').to_csv(OUT/'split.csv',index=False)
    audit=dict(raw_rows=len(raw),raw_features=len(features),raw_labels=raw.Class.value_counts().to_dict(),null_cells=int(raw.isna().sum().sum()),exact_duplicates=dupl,conflicting_rows=conflict_count,selected_raw=int(raw.Class.isin(CLASSES).sum()),selected_clean=len(clean),clean_class=clean.Class.value_counts().to_dict(),train_class=train.Class.value_counts().to_dict(),test_class=test.Class.value_counts().to_dict(),train=len(train),test=len(test),source_sha256=sha(src),protocol_sha256=sha(ROOT/'protocol.md'))
    return train.reset_index(drop=True),test.reset_index(drop=True),audit
def fit(train,k):
    edges=np.quantile(train[FEATURES].to_numpy(),np.arange(1,k)/k,axis=0).T
    assert np.all(np.diff(edges,axis=1)>0)
    def encode(data): return np.stack([np.searchsorted(edges[j],data[f].to_numpy(),side='right') for j,f in enumerate(FEATURES)],axis=1)
    tr=encode(train); y=np.array([CLASSES.index(c) for c in train.Class])
    count=np.zeros((2,k,k,k),dtype=int); np.add.at(count,(y,tr[:,0],tr[:,1],tr[:,2]),1)
    prior=count.sum(axis=(1,2,3))/len(train)
    prob=(count+ALPHA)/(count.sum(axis=(1,2,3))[:,None,None,None]+ALPHA*k**3)
    assert np.allclose(prob.sum(axis=(1,2,3)),1)
    return edges,encode,prior,count,prob
def posterior(bins,prior,prob,observed):
    # Exact marginalization via slicing & sum, never impute.
    scores=np.empty((len(bins),2))
    for i,row in enumerate(bins):
        idx=tuple(int(row[j]) if j in observed else slice(None) for j in range(3))
        scores[i]=prior*np.array([prob[(c,)+idx].sum() for c in range(2)])
    scores/=scores.sum(axis=1)[:,None]
    assert np.isfinite(scores).all() and np.allclose(scores.sum(axis=1),1)
    return scores
def evaluate(train,test,k,random_seed=20261226):
    edges,encode,prior,count,prob=fit(train,k); te=encode(test)
    allobs=[(0,1,2),(1,2),(0,2),(0,1)]
    post=np.stack([posterior(te,prior,prob,o) for o in allobs],axis=0)
    random=np.random.default_rng(random_seed).integers(0,3,len(test))
    scores={n:p for n,p in zip(NAMES[:4],post)}
    scores['Random drop']=post[random+1,np.arange(len(test)),:]
    scores['Prior only']=np.tile(prior,(len(test),1))
    truth=np.array([CLASSES.index(c) for c in test.Class])
    pred={n:a.argmax(axis=1) for n,a in scores.items()}
    errs={n:(a!=truth).astype(int) for n,a in pred.items()}
    return dict(edges=edges,prior=prior,count=count,prob=prob,bins=te,random=random,truth=truth,pred=pred,errs=errs,post=scores,k=k)
def wilson(x,n):
    z=norm.ppf(.975); p=x/n; den=1+z*z/n
    center=(p+z*z/(2*n))/den; hw=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(center-hw),float(center+hw)]
def compare(x,y,a,b,rng):
    D=x.astype(float)-y; n=len(D); delta=D.mean(); sd=D.std(ddof=1); hw=norm.ppf(.975)*sd/np.sqrt(n)
    # paired bootstrap units: sample beans, not conditions
    boot=np.array([D[rng.integers(0,n,n)].mean() for _ in range(2000)])
    n10=int(np.sum((x==1)&(y==0))); n01=int(np.sum((x==0)&(y==1)))
    p=binomtest(n10,n10+n01,.5).pvalue if n10+n01 else 1.
    assert np.isclose(delta,(n10-n01)/n)
    return dict(A=a,B=b,delta=float(delta),clt_low=float(delta-hw),clt_high=float(delta+hw),boot_low=float(np.quantile(boot,.025)),boot_high=float(np.quantile(boot,.975)),A_wrong_B_right=n10,A_right_B_wrong=n01,p_exact=float(p))
def holm(pvals):
    n=len(pvals); order=np.argsort(pvals); adj=np.zeros(n); mx=0
    for rank,i in enumerate(order):
        mx=max(mx,(n-rank)*pvals[i]);adj[i]=min(1,mx)
    return adj
def summaries(result):
    truth=result['truth']; n=len(truth)
    rows=[]; conf={}
    for name in NAMES:
        err=result['errs'][name]; pred=result['pred'][name]
        cm=np.zeros((2,2),dtype=int);np.add.at(cm,(truth,pred),1)
        assert cm.sum()==n and np.trace(cm)==n-err.sum()
        cerror=[float(err[truth==c].mean()) for c in range(2)]
        lo,hi=wilson(err.sum(),n)
        rows.append(dict(condition=name,n=n,errors=int(err.sum()),error_rate=float(err.mean()),accuracy=float(1-err.mean()),wilson_low=lo,wilson_high=hi,dermason_errors=int(err[truth==0].sum()),sira_errors=int(err[truth==1].sum()),dermason_error=cerror[0],sira_error=cerror[1],balanced_error=float(np.mean(cerror))))
        conf[name]=cm.tolist()
    rng=np.random.default_rng(20261227)
    pairs=[(s,'Full') for s in NAMES[1:4]]+list(combinations(NAMES[1:4],2))
    comp=[compare(result['errs'][a],result['errs'][b],a,b,rng) for a,b in pairs]
    for row,p in zip(comp,holm([r['p_exact'] for r in comp])):row['p_holm']=float(p)
    random_comp=compare(result['errs']['Random drop'],result['errs']['Full'],'Random drop','Full',rng)
    return rows,conf,comp,random_comp
def visuals(train,test,result,rows,conf,comp,sens):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#22343d','xtick.color':'#344b56','ytick.color':'#344b56','text.color':'#183540','axes.titleweight':'bold','figure.dpi':150})
    blue='#27758a'; orange='#d48d44'; gray='#c8d7dc'; dark='#164754'
    fig,ax=plt.subplots(1,3,figsize=(10.2,3.0),layout='constrained')
    for j,(f,s) in enumerate(zip(FEATURES,SHORT)):
        vals=train[f].to_numpy(); bins=np.linspace(vals.min(),vals.max(),35)
        for i,c in enumerate(CLASSES):
            ax[j].hist(train.loc[train.Class==c,f],bins=bins,density=True,alpha=.42,color=[blue,orange][i],label=c)
        for e in result['edges'][j]:ax[j].axvline(e,color=dark,lw=.9,ls='--',alpha=.7)
        ax[j].set_title(s);ax[j].set_xlabel(f if j!=1 else 'Aspect ratio');ax[j].set_ylabel('Density' if j==0 else '')
    ax[0].legend(frameon=False,fontsize=8)
    fig.savefig(FIG/'feature_distributions.png',dpi=220,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.0),layout='constrained')
    r=rows[:5];x=np.arange(len(r));p=np.array([v['error_rate'] for v in r])*100
    lo=np.array([v['wilson_low'] for v in r])*100;hi=np.array([v['wilson_high'] for v in r])*100
    ax.bar(x,p,color=[dark,orange,blue,blue,'#8a9fa6'],width=.62,zorder=2)
    ax.errorbar(x,p,yerr=[p-lo,hi-p],fmt='none',ecolor='#233640',capsize=4,zorder=3)
    for i,v in enumerate(p):ax.text(i,hi[i]+.7,f'{v:.2f}%',ha='center',fontsize=10)
    ax.set_xticks(x,[v['condition'] for v in r]);ax.set_ylabel('Misclassification rate (%)');ax.set_ylim(0,max(hi)+4)
    ax.grid(axis='y',alpha=.19,zorder=0);ax.set_title('Same held-out beans • 95% Wilson intervals',loc='left')
    fig.savefig(FIG/'error_intervals.png',dpi=220,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,5,figsize=(11.4,2.7),layout='constrained')
    for name,ax in zip(NAMES[:5],axes):
        cm=np.array(conf[name]);rat=cm/cm.sum(axis=1,keepdims=True)
        ax.imshow(rat,cmap=LinearSegmentedColormap.from_list('teal',['#eff5f6','#1b6b7b']),vmin=0,vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j,i,f'{cm[i,j]}\n{rat[i,j]*100:.1f}%',ha='center',va='center',fontsize=9,color='white' if rat[i,j]>.55 else '#173d47')
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['D','S'],yticklabels=['D','S'],title=name,xlabel='Predicted')
        if name=='Full':ax.set_ylabel('True')
        for s in ax.spines.values():s.set_visible(False)
    fig.savefig(FIG/'confusions.png',dpi=220,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.7,3.2),layout='constrained')
    a=comp[:3]; x=np.arange(3);d=np.array([i['delta'] for i in a])*100;lo=np.array([i['clt_low'] for i in a])*100;hi=np.array([i['clt_high'] for i in a])*100
    ax.errorbar(d,x,xerr=[d-lo,hi-d],fmt='o',ms=7,color=blue,capsize=4);ax.axvline(0,color='#636e72',ls='--');ax.set_yticks(x,[r['A']+' vs full' for r in a]);ax.invert_yaxis();ax.set_xlabel('Paired change in error rate (percentage points)');ax.grid(axis='x',alpha=.17)
    ax.set_title('Paired CLT intervals, not independent proportions',loc='left')
    fig.savefig(FIG/'paired_changes.png',dpi=220,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.5,3.2),layout='constrained')
    for name,color in zip(NAMES[:5],[dark,orange,blue,'#9d7a6a','#8a9fa6']):
        ax.plot([i['k'] for i in sens],[100*i['rates'][name] for i in sens],marker='o',label=name,color=color)
    ax.set(xticks=[3,4,5],xlabel='Bins per feature (4 = frozen main experiment)',ylabel='Error rate (%)');ax.legend(ncol=3,frameon=False,fontsize=8);ax.grid(alpha=.17)
    fig.savefig(FIG/'bin_sensitivity.png',dpi=220,bbox_inches='tight');plt.close(fig)
def main():
    train,test,audit=ingest(); r=evaluate(train,test,4)
    rows,conf,comp,random_comp=summaries(r)
    audit['bins']=r['edges'].tolist();audit['prior']=r['prior'].tolist();audit['random_drop_counts']=dict(zip(SHORT,np.bincount(r['random'],minlength=3).tolist()))
    audit['train_correlations']={c:train.loc[train.Class==c,FEATURES].corr().round(6).to_dict() for c in CLASSES}
    audit['software']={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'matplotlib':matplotlib.__version__}
    errors=pd.DataFrame({'source_row':test.source_row,'true_class':test.Class,'masked_feature_random':np.array(SHORT)[r['random']]})
    for name in NAMES:
        errors[name+'_pred']=np.array(CLASSES)[r['pred'][name]];errors[name+'_error']=r['errs'][name];errors[name+'_posterior_SIRA']=r['post'][name][:,1]
    errors.to_csv(OUT/'test_predictions.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False)
    pd.DataFrame(comp).to_csv(OUT/'paired_comparisons.csv',index=False)
    np.savez_compressed(OUT/'model.npz',counts=r['count'],prior=r['prior'],probability=r['prob'],edges=r['edges'])
    # pre-specified bin sensitivity; main result unaffected
    sens=[]
    for k in [3,4,5]:
        rk=evaluate(train,test,k);sens.append(dict(k=k,rates={n:float(rk['errs'][n].mean()) for n in NAMES}))
    seeds=[]
    for seed in range(20261226,20261246):
        ids=np.random.default_rng(seed).integers(0,3,len(test)); e=np.stack([r['errs'][n] for n in NAMES[1:4]])[ids,np.arange(len(test))]
        seeds.append(dict(seed=seed,error_rate=float(e.mean())))
    pd.DataFrame(seeds).to_csv(OUT/'random_seed_sensitivity.csv',index=False)
    pd.DataFrame([dict(k=i['k'],**i['rates']) for i in sens]).to_csv(OUT/'bin_sensitivity.csv',index=False)
    doc=dict(audit=audit,metrics=rows,confusion_matrices=conf,comparisons=comp,random_comparison=random_comp,bin_sensitivity=sens,random_sensitivity=seeds)
    (OUT/'summary.json').write_text(json.dumps(doc,indent=2,ensure_ascii=False),encoding='utf-8')
    visuals(train,test,r,rows,conf,comp,sens)
    print(json.dumps(doc,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
