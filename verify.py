"""Independent audit: reconstruct from source spreadsheet, split, and frequency dictionaries."""
from pathlib import Path
from collections import Counter
from itertools import product
import io, json, zipfile, math, hashlib
import numpy as np
import pandas as pd
from scipy.stats import beta
R=Path(__file__).resolve().parent; O=R/'results'
with zipfile.ZipFile(R/'data/uci_dry_bean_original.zip') as z:
    raw=pd.read_excel(io.BytesIO(z.read('DryBeanDataset/Dry_Bean_Dataset.xlsx')))
raw['source_row']=np.arange(2,len(raw)+2)
spl=pd.read_csv(O/'split.csv'); s=json.loads((O/'summary.json').read_text()); p=pd.read_csv(O/'test_predictions.csv')
assert len(spl)==6182 and spl.source_row.is_unique
merged=raw.merge(spl,on=['source_row','Class'],validate='one_to_one')
train=merged[merged.split=='train']; test=merged[merged.split=='test']
fields=['Area','AspectRation','Solidity']; cats=['DERMASON','SIRA']; edges=np.array(s['audit']['bins'])
assert np.allclose(edges,np.array([train[f].quantile([.25,.5,.75]).tolist() for f in fields]))
def cell(row):return tuple(sum(float(row[f])>=q for q in edges[i]) for i,f in enumerate(fields))
counters={c:Counter(cell(row) for _,row in train[train.Class==c].iterrows()) for c in cats}
N={c:sum(counters[c].values()) for c in cats}
def infer(b, obs):
    weighted=[]
    for c in cats:
        match=[cube for cube in product(range(4),repeat=3) if all(cube[i]==b[i] for i in obs)]
        numerator=sum(counters[c][cube] for cube in match)+.5*len(match)
        weighted.append(N[c]/len(train)*numerator/(N[c]+32))
    return weighted[1]/sum(weighted)
lookup={name:obs for name,obs in [('Full',[0,1,2]),('Drop area',[1,2]),('Drop aspect',[0,2]),('Drop solidity',[0,1]),('Prior only',[])]}
random_names={'Area':[1,2],'Aspect ratio':[0,2],'Solidity':[0,1]}
preds=p.set_index('source_row')
for _,row in test.iterrows():
    b=cell(row); t=preds.loc[row.source_row]
    for name,obs in dict(lookup,**{'Random drop':random_names[t.masked_feature_random]}).items():
        post=infer(b,obs)
        assert abs(post-t[name+'_posterior_SIRA'])<1e-12
        pred='SIRA' if post>.5 else 'DERMASON'
        assert pred==t[name+'_pred'] and (pred!=row.Class)==t[name+'_error']
# Score-interval endpoints solve original quadratic; independent paired differences.
n=len(p); z=1.959963984540054
for m in s['metrics']:
    e=p[m['condition']+'_error']; q=e.mean()
    assert int(e.sum())==m['errors'] and abs(q-m['error_rate'])<1e-12
    for b in [m['wilson_low'],m['wilson_high']]:
        assert abs((q-b)**2-z*z*b*(1-b)/n)<1e-12
for c in s['comparisons']:
    d=p[c['A']+'_error']-p[c['B']+'_error']
    assert (d==1).sum()==c['A_wrong_B_right'] and (d==-1).sum()==c['A_right_B_wrong']
    assert abs(d.mean()-c['delta'])<1e-12
    a=int((d==1).sum()); b=int((d==-1).sum()); nt=a+b
    exact=min(1.,2*sum(math.comb(nt,j) for j in range(min(a,b)+1))/2**nt) if nt else 1.
    assert abs(exact-c['p_exact'])<1e-12
# Additional post-hoc check: stratified design variance conditional on fixed test class counts.
# No new model fit; per-class independent beans still a working assumption.
def stratum_se(v):
    return math.sqrt(sum((len(v[p.true_class==cat])/n)**2 * v[p.true_class==cat].var(ddof=1)/len(v[p.true_class==cat]) for cat in cats))
strat=[]
for name in ['Full','Drop area','Drop aspect','Drop solidity','Random drop']:
    err=p[name+'_error'];se=stratum_se(err)
    d=err-p['Full_error']; ds=stratum_se(d)
    strat.append(dict(condition=name,error_se=float(se),error_low=float(err.mean()-z*se),error_high=float(err.mean()+z*se),
                      paired_delta=float(d.mean()),paired_low=float(d.mean()-z*ds),paired_high=float(d.mean()+z*ds)))
pd.DataFrame(strat).to_csv(O/'stratified_precision_check.csv',index=False)
# Predeclared illustrative sample: smallest source_row in test, report all outcomes, no cherry-pick.
row=test.sort_values('source_row').iloc[0]; bins=cell(row); t=preds.loc[row.source_row]
example=dict(source_row=int(row.source_row),truth=row.Class,features={f:float(row[f]) for f in fields},bins=list(map(int,bins)),prior={c:N[c]/len(train) for c in cats},cases={})
for name,obs in lookup.items():
    choices=[cube for cube in product(range(4),repeat=3) if all(cube[i]==bins[i] for i in obs)]
    example['cases'][name]={'compatible_cells':len(choices),'matching_counts':{c:sum(counters[c][cube] for cube in choices) for c in cats},'posterior_sira':infer(bins,obs),'predicted':t[name+'_pred']}
(O/'worked_example.json').write_text(json.dumps(example,ensure_ascii=False,indent=2))
(O/'verification.txt').write_text('PASS: source row linkage and class split, training quantiles, independent frequency dictionary reconstruction for all 1,855 beans × 6 conditions, posterior/prediction/error agreement, Wilson endpoints, paired differences and exact p-values. Supplemental fixed-strata precision check is recorded separately.\n')
print((O/'verification.txt').read_text());print(json.dumps(example,indent=2));print(pd.DataFrame(strat).to_string(index=False))
