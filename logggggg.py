import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

# Load CSV file
df = pd.read_csv('admission_data.csv')

# Use only one feature for simplicity
X = df[['Exam1']]  # Must be 2D
y = df['Admitted']

# Train logistic regression model
model = LogisticRegression()
model.fit(X, y)

# Generate values for plotting the sigmoid curve
X_test_vals = np.linspace(X.min(), X.max(), 300).reshape(-1, 1)
y_prob = model.predict_proba(X_test_vals)[:, 0]

# Plot actual data points
plt.scatter(X, y, color='blue', label='Actual Data', edgecolors='k')

# Plot the logistic regression curve
plt.plot(X_test_vals, y_prob, color='red', label='Logistic Regression Curve')

plt.xlabel('Exam1 Score')
plt.ylabel('Probability of Admission')
plt.title('Logistic Regression (1 Feature)')
plt.legend()
plt.grid(True)
plt.show()
