import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

data=np.array([[30,25,15],[25,30,25]])
chi2,p,dof,expected=chi2_contingency(data)

print("\nChi sqaure value: ",chi2)
print("\nDegree of freedom ",dof)
print("\nExpected values\n",expected)
print("\np value",p)
#Interpretation
if p < 0.05:
    print("Reject the null hypothesis: There is a significant association between the variables.")
else:
    print("Fail to reject the null hypothesis: There is no significant association between the variables.")

