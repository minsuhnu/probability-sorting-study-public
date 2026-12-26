"""Check final frozen predictions independently (rational exact p-values and Holm)."""
from pathlib import Path
from fractions import Fraction
import pandas as pd
import math, json
R=Path(__file__).resolve().parent
S=R.parent/'probability_sorting_study' if (R.parent/'probability_sorting_study').exists() else R.parent
P=S/'results'
df=pd.read_csv(P/'test_predictions.csv')
pair=pd.read_csv(P/'paired_comparisons.csv')
pvalues=[]
for _,row in pair.iterrows():
 d=df[row.A+'_error']-df[row.B+'_error']
 a,b=int((d==1).sum()),int((d==-1).sum());m=a+b
 exact=min(Fraction(1),Fraction(2*sum(math.comb(m,j) for j in range(min(a,b)+1)),2**m)) if m else Fraction(1)
 assert a==row.A_wrong_B_right and b==row.A_right_B_wrong
 assert math.isclose(float(exact),row.p_exact,rel_tol=1e-12,abs_tol=0)
 pvalues.append(float(exact))
order=sorted(range(len(pvalues)),key=pvalues.__getitem__)
for i,k in enumerate(order):
 expected=min(1,max((len(pvalues)-j)*pvalues[order[j]] for j in range(i+1)))
 assert math.isclose(expected,pair.iloc[k].p_holm,rel_tol=1e-12,abs_tol=0)
metrics=pd.read_csv(P/'metrics.csv')
for _,row in metrics.iterrows():
 co=row.condition
 assert int(df[co+'_error'].sum())==row.errors
 assert math.isclose(df[co+'_error'].mean(),row.error_rate,abs_tol=1e-12)
 for cl,k in [('DERMASON','dermason'),('SIRA','sira')]:
  d=df[df.true_class==cl]
  assert int(d[co+'_error'].sum())==row[k+'_errors']
  assert math.isclose(d[co+'_error'].mean(),row[k+'_error'],abs_tol=1e-12)
print('PASS: 6 rational exact p-values and Holm corrections; 6 overall and 12 class-specific error counts/rates.')
