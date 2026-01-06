import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

import matplotlib.pyplot as plt

month=np.array([1,2,3,4,5,6,7,8])
stockA=np.array([2.1,2.3,1.8,2.6,2.4,2.7,1.9,2.5])
stockB=np.array([3.0,3.5,2.9,3.8,3.3,4.0,2.8,3.6])
df=pd.DataFrame({"months":month,"stock a":stockA,"stock b":stockB})
print("Dataset\n",df)

cov_pandas=df.cov().iloc[0,1]
mean_stockA=np.mean(stockA)
mean_stockB=np.mean(stockB)
cov_manual=np.sum((stockA-mean_stockA)*(stockB-mean_stockB))/(len(stockA)-1)
print("covarience(pandas): ",cov_pandas)
print("Covarience(Manual): ",cov_manual)

corr_pandas = df.corr().iloc[0, 1]

# Manual Correlation
std_stockA = np.std(stockA, ddof=1)
std_stockB = np.std(stockB, ddof=1)
corr_manual = cov_manual / (std_stockA* std_stockB)

print(f"Correlation (Pandas) : {corr_pandas:.4f}")
print(f"Correlation (Manual) : {corr_manual:.4f}")

plt.scatter(stockA, stockB, color='blue')
plt.title("stockA VS stockB")
plt.xlabel("StOCK A")
plt.ylabel("Stock B")
plt.grid(True)
plt.show()
