import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

study_hours=np.array([5,8,6,10,12,14,15,18,20,22])
exam_scores=np.array([55,60,62,70,72,85,88,90,94,96])
df=pd.DataFrame({"Study Hours":study_hours,"Exam Scores":exam_scores})
print("Dataset\n",df)

cov_pandas=df.cov().iloc[0,1]

mean_hours=np.mean(study_hours)
mean_scores=np.mean(exam_scores)
cov_manual=np.sum((study_hours-mean_hours)*(exam_scores-mean_scores))/(len(study_hours)-1)
print("covarience(pandas): ",cov_pandas)
print("Covarience(Manual): ",cov_manual)

corr_pandas = df.corr().iloc[0, 1]

# Manual Correlation
std_hours = np.std(study_hours, ddof=1)
std_scores = np.std(exam_scores, ddof=1)
corr_manual = cov_manual / (std_hours * std_scores)

print(f"Correlation (Pandas) : {corr_pandas:.4f}")
print(f"Correlation (Manual) : {corr_manual:.4f}")


plt.scatter(study_hours, exam_scores, color='blue')
plt.title("Study Hours vs Exam Scores")
plt.xlabel("Study Hours")
plt.ylabel("Exam Scores")
plt.grid(True)
plt.show()
