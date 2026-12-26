"""Independent recurrence check of the supplemental conditional distribution."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
R=Path(__file__).resolve().parent
O=R/'results'; p=pd.read_csv(O/'test_predictions.csv')
q=(p['Drop area_error']+p['Drop aspect_error']+p['Drop solidity_error']).to_numpy()/3
# Per-row Bernoulli recurrence; independent of group binomial implementation.
dist=np.array([1.])
for a in q:
    nxt=np.zeros(len(dist)+1);nxt[:-1]+=(1-a)*dist;nxt[1:]+=a*dist;dist=nxt
compare=pd.read_csv(O/'random_mask_exact_distribution.csv').conditional_probability.to_numpy()
assert np.allclose(dist,compare,rtol=1e-10,atol=1e-14)
ref=json.loads((O/'total_probability_extension.json').read_text())
assert np.allclose(np.mean(q),ref['expected_random_error_rate'])
assert np.allclose(np.sum(q*(1-q)),ref['conditional_variance_count'])
assert np.searchsorted(dist.cumsum(),[.025,.975]).tolist()==ref['exact_central_95_count_interval']
assert ref['exact_central_95_count_interval'][0]<=p['Random drop_error'].sum()<=ref['exact_central_95_count_interval'][1]
msg='PASS: 1,855 individual Bernoulli recurrences independently reproduce the grouped-binomial convolution. Mean, variance, discrete central quantiles, and observed random count agree. No population confidence interval is claimed.'
(O/'extension_verification.txt').write_text(msg+'\n',encoding='utf-8')
print(msg)
