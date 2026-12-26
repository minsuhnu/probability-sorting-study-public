"""Second-pass audit; no modification to frozen main protocol or results."""
from pathlib import Path
from collections import Counter
from itertools import product, combinations
import zipfile,io,json,math,hashlib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.model_selection import train_test_split
import experiment as original
R=Path(__file__).resolve().parent; O=R/'results'
s=json.loads((O/'summary.json').read_text())
assert hashlib.sha256((R/'protocol.md').read_bytes()).hexdigest()==s['audit']['protocol_sha256']
assert hashlib.sha256((R/'data/uci_dry_bean_original.zip').read_bytes()).hexdigest()==s['audit']['source_sha256']
with zipfile.ZipFile(R/'data/uci_dry_bean_original.zip') as z:
    raw=pd.read_excel(io.BytesIO(z.read('DryBeanDataset/Dry_Bean_Dataset.xlsx')))
assert raw.shape==(13611,17) and not raw.isna().any().any()
num=raw.drop(columns='Class');assert np.isfinite(num).all().all()
assert (num.Area>0).all() and (num.MajorAxisLength>=num.MinorAxisLength).all() and (num.MinorAxisLength>0).all()
print('raw columns',raw.columns.tolist())
# Original published definitions verified numerically (dataset floating-point precision).
aspect_err=np.abs(num.AspectRation-num.MajorAxisLength/num.MinorAxisLength)
solidity_err=np.abs(num.Solidity-num.Area/num.ConvexArea)
assert aspect_err.max()<1e-6 and solidity_err.max()<1e-6
raw['source_row']=np.arange(2,len(raw)+2); allfeat=list(num.columns)
clean=raw.drop_duplicates(subset=allfeat+['Class']).copy()
assert len(clean)==13543
collision=clean.groupby(allfeat,dropna=False).Class.transform('nunique')>1
assert collision.sum()==0
clean=clean.loc[clean.Class.isin(original.CLASSES)]
assert len(clean)==6182 and clean.duplicated(original.FEATURES).sum()==0
train,test=train_test_split(clean,test_size=.30,random_state=original.SEED,stratify=clean.Class)
actual_split=pd.read_csv(O/'split.csv'); expected=pd.concat([train.assign(split='train'),test.assign(split='test')])[['source_row','Class','split']].sort_values('source_row').reset_index(drop=True)
pd.testing.assert_frame_equal(actual_split,expected)
assert set(train.source_row).isdisjoint(test.source_row)
saved_clean=pd.read_csv(O/'clean_selected.csv').sort_values('source_row').reset_index(drop=True)
expected_clean=clean[['source_row','Class']+original.FEATURES].sort_values('source_row').reset_index(drop=True)
pd.testing.assert_frame_equal(saved_clean,expected_clean,check_exact=False,atol=1e-13,rtol=1e-13)
# Exhaustive check posterior for all 64 bins and all 8 observed subsets, including full and empty.
m=np.load(O/'model.npz')
k=4; cubes=np.array(list(product(range(k),repeat=3)))
assert m['counts'].sum()==len(train) and np.allclose(m['probability'].sum(axis=(1,2,3)),1)
checks=0
for r in range(4):
    for obs in combinations(range(3),r):
        posts=original.posterior(cubes,m['prior'],m['probability'],obs)
        for i,b in enumerate(cubes):
            compatible=np.array([all(c[j]==b[j] for j in obs) for c in cubes])
            flat=m['probability'].reshape(2,-1)
            expected=m['prior']*flat[:,compatible].sum(axis=1);expected/=expected.sum()
            assert np.allclose(posts[i],expected,rtol=1e-12,atol=1e-12)
            checks+=1
assert checks==512
# Training-set summary: means and sample standard deviations, not test-derived selection.
summary=[]
for f in original.FEATURES:
    a=train.loc[train.Class=='DERMASON',f]; b=train.loc[train.Class=='SIRA',f]
    pooled=math.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2))
    summary.append(dict(feature=f,D_mean=float(a.mean()),D_sd=float(a.std(ddof=1)),S_mean=float(b.mean()),S_sd=float(b.std(ddof=1)),standardized_difference=float((b.mean()-a.mean())/pooled)))
pd.DataFrame(summary).to_csv(O/'training_descriptive_audit.csv',index=False)
# Explicit fixed-class-composition variance for ALL six contrasts (post hoc independent sensitivity audit).
p=pd.read_csv(O/'test_predictions.csv'); n=len(p); z=norm.ppf(.975); checks2=[]
for record in s['comparisons']:
    a,b=record['A'],record['B']; d=p[a+'_error']-p[b+'_error']
    strata=[]
    for name in original.CLASSES:
        v=d[p.true_class==name];w=len(v)/n
        strata.append(dict(label=name,n=len(v),weight=w,mean=float(v.mean()),var=float(v.var(ddof=1)),n10=int((v==1).sum()),n01=int((v==-1).sum())))
    delta=sum(v['weight']*v['mean'] for v in strata)
    se=math.sqrt(sum(v['weight']**2*v['var']/v['n'] for v in strata))
    assert abs(delta-record['delta'])<1e-12
    zz=delta/se if se else float('inf') if delta else 0.
    checks2.append(dict(A=a,B=b,delta=delta,stratified_se=se,ci_low=delta-z*se,ci_high=delta+z*se,p_approx=float(2*norm.sf(abs(zz))),D_delta=strata[0]['mean'],S_delta=strata[1]['mean']))
for v,adjusted in zip(checks2,original.holm([x['p_approx'] for x in checks2])): v['p_holm_approx']=float(adjusted)
pd.DataFrame(checks2).to_csv(O/'paired_stratified_all_audit.csv',index=False)
# Post-hoc 5-split check: neither retune nor select a new main model. Shared data so not independent new replications.
rows=[]
for seed in [7,31,123,2026,2027]:
    tr,te=train_test_split(clean,test_size=.30,random_state=seed,stratify=clean.Class)
    result=original.evaluate(tr,te,4)
    rates={name:float(result['errs'][name].mean()) for name in original.NAMES}
    rows.append(dict(seed=seed,n=len(te),**rates,area_delta=rates['Drop area']-rates['Full']))
pd.DataFrame(rows).to_csv(O/'posthoc_split_sensitivity.csv',index=False)
audit=dict(raw_rows=len(raw),finite_values=int(num.size),max_aspect_definition_error=float(aspect_err.max()),max_solidity_definition_error=float(solidity_err.max()),unique_after_dedup=len(raw)-68,selected_features_duplicates=int(clean.duplicated(original.FEATURES).sum()),selected_rows=len(clean),split_exact=True,full_bin_subset_checks=checks,descriptive=summary,stratified=checks2,split_sensitivity=rows,notes='All audits are post hoc; primary results, frozen protocol, and data unchanged. Fixed-stratum CLT approximate; no proof of batch independence.')
(O/'second_review.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
print(json.dumps(audit,ensure_ascii=False,indent=2))
