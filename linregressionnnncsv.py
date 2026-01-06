import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv('salary_data.csv')
print(df)

# Split features and target
X = df[['Experience']]  # Must be 2D
y = df['Salary']

# Train the model
model = LinearRegression()
model.fit(X, y)

# Predict salaries
y_pred = model.predict(X)

# Print model equation
print("Intercept (β₀):", model.intercept_)
print("Slope (β₁):", model.coef_[0])
print(f"Equation: Salary = {model.intercept_:.2f} + {model.coef_[0]:.2f} * Experience")

# Plot
plt.scatter(X, y, color='blue', label='Actual Salary')
plt.plot(X, y_pred, color='red', label='Predicted Salary')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.title('Experience vs Salary')
plt.legend()
exp = [[12]]
predicted_salary = model.predict(exp)
print(f"Predicted salary for 12 years experience: ₹{predicted_salary[0]:.2f}")

plt.show()
