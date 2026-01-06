import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
# Load dataset
df = pd.read_csv("studentScores.csv")  # <- Save the above CSV as this file
print("Columns:", df.columns)

# Define features and target
X = df[['Hours']]
y = df['Scores']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)
print(y_pred)
# Plot
plt.scatter(X_test, y_test, color='blue', label='Actual')
plt.plot(X_test, y_pred, color='red', label='Prediction')
plt.xlabel('Hours Studied')
plt.ylabel('Scores')
plt.title('Linear Regression Example')
plt.legend()
plt.show()
