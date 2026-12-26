"""V3 supplemental course-probability analysis; frozen prediction outputs are unchanged."""
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import binom,norm
import json
from scipy.signal import convolve
R=Path(__file__).resolve().parent
O=R/'results'
x=pd.read_csv(O/'test_predictions.csv')
err=x[['Drop area_error','Drop aspect_error','Drop solidity_error']].to_numpy(dtype=int)
n=len(x); assert n==1855 and np.isin(err,[0,1]).all()
p=err.mean(axis=1)
assert np.allclose(p.sum()/n,err.mean())
cnt=np.bincount(err.sum(axis=1),minlength=4)
# Conditional on fixed test cases and fixed classifier, each mask independently uniformly chosen.
# If k of 3 deletion patterns cause error for a row, the random error indicator has p_i=k/3.
# Group by k, independent groups yield sum of 4 independent binomials.
pmf=np.array([1.])
for k,c in enumerate(cnt):
 y=binom.pmf(np.arange(c+1),int(c),k/3)
 pmf=convolve(pmf,y,method='direct')
assert len(pmf)==n+1 and np.isclose(pmf.sum(),1)
pmf=np.maximum(pmf,0);pmf/=pmf.sum()
v=np.arange(n+1); mu=float(pmf@v); var=float(pmf@((v-mu)**2))
expected=float(p.sum()); variance=float(np.sum(p*(1-p)))
assert abs(mu-expected)<1e-8 and abs(var-variance)<1e-8
q=np.searchsorted(np.cumsum(pmf),[.025,.975]).tolist()
assert np.cumsum(pmf)[q[1]]>=.975
obs=int(x['Random drop_error'].sum())
random=pd.read_csv(O/'random_seed_sensitivity.csv')
result={
 'n':n,'fixed_drop_errors':err.sum(axis=0).tolist(),'fixed_drop_error_rates':err.mean(axis=0).tolist(),
 'row_counts_by_number_of_error_masks':cnt.tolist(),'expected_random_errors':expected,'expected_random_error_rate':expected/n,
 'conditional_variance_count':variance,'conditional_sd_rate':np.sqrt(variance)/n,
 'exact_central_95_count_interval':q,'exact_central_95_rate_interval':[float(v/n) for v in q],
 'interval_mass':float(pmf[q[0]:q[1]+1].sum()),
 'observed_random_error_count':obs,'observed_random_error_rate':obs/n,
 'mean_existing_20_random_seeds':float(random.error_rate.mean()),
 'min_existing_20_random_seeds':float(random.error_rate.min()),'max_existing_20_random_seeds':float(random.error_rate.max()),
 'interpretation':'Conditional distribution of random one-feature deletion on the fixed test set; not a population confidence interval. No model retraining, selection or changes to original protocol.'
}
(O/'total_probability_extension.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
pd.DataFrame({'error_count':v,'conditional_probability':pmf}).to_csv(O/'random_mask_exact_distribution.csv',index=False)
print(json.dumps(result,ensure_ascii=False,indent=2))

# Visualize exact conditional distribution (computed from fixed prediction rows).
import os
os.environ.setdefault('MPLCONFIGDIR',str(R/'.mplcache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(8.6,3.35),layout='constrained')
plt.rcParams.update({'font.family':'DejaVu Sans'})
limit_lo=max(0,int(mu-5*np.sqrt(var))); limit_hi=min(n,int(mu+5*np.sqrt(var)))
show=(v>=limit_lo)&(v<=limit_hi);center=(v>=q[0])&(v<=q[1])
ax.bar(v[show],pmf[show],color=np.where(center[show],'#27758a','#b8c9ce'),width=.92,label='Central 95% range')
ax.axvline(mu,ls='--',color='#153b47',lw=1.8,label=f'Expected count = {mu:.2f}')
ax.axvline(obs,color='#c07a36',lw=2.0,label=f'Observed seed = {obs}')
ax.set_xlabel('Number of misclassified beans (out of 1,855)');ax.set_ylabel('Probability')
ax.set_title('Exact distribution of random deletion error count',loc='left',fontweight='bold')
ax.grid(axis='y',alpha=.18);ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False,fontsize=9,loc='upper left')
fig.savefig(R/'figures'/'random_mask_exact_distribution.png',dpi=220,bbox_inches='tight');plt.close(fig)
