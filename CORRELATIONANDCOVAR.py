import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
# Data
studyHours = np.array([1,3,4,6,7,9,11,15,21,22])
examScores = np.array([45,56,65,69,73,78,82,85,91,94])

# Create DataFrame
df = pd.DataFrame({'Study Hours':studyHours,'Exam Scores':examScores})
print(df)

# Pandas Covariance
cov_pandas = df.cov().iloc[0, 1]
# Manual Covariance calculation
meanHours = np.mean(studyHours)
meanScores = np.mean(examScores)
cov_manual = np.sum((studyHours - meanHours) * (examScores - meanScores)) / (len(studyHours) - 1)
print(f"Covariance (Pandas) : {cov_pandas:.4f}")
print(f"Covariance (Manual) : {cov_manual:.4f}")
# Pandas Correlation
corr_pandas = df.corr().iloc[0, 1]
# Manual Correlation
stdHours = np.std(studyHours, ddof=1)
stdScores = np.std(examScores, ddof=1)
corr_manual = cov_manual / (stdHours * stdScores)

print(f"Correlation (Pandas) : {corr_pandas:.4f}")
print(f"Correlation (Manual) : {corr_manual:.4f}")

#VISUALIZE
plt.scatter(studyHours, examScores, color='blue')
plt.title("Study Hours vs Exam Scores")
plt.xlabel("Study Hours")
plt.ylabel("Exam Scores")
plt.grid(True)
plt.show()

