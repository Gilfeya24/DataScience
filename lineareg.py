import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import seaborn as sns

# Step 1: Load Titanic dataset from seaborn
df = sns.load_dataset('titanic')

# Step 2: Display first few rows
print("Dataset preview:\n", df.head())

# Step 3: Select relevant numeric columns: Age and Fare
# Drop missing values
df = df[['age', 'fare']].dropna()

# Step 4: Define X (input) and y (target)
X = df[['age']]   # Age as input
y = df['fare']    # Fare as output

# Step 5: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 6: Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 7: Predict
y_pred = model.predict(X_test)

# Step 8: Evaluate
print("Intercept:", model.intercept_)
print("Coefficient:", model.coef_[0])
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

# Step 9: Visualization
plt.scatter(X_test, y_test, color='blue', label='Actual')
plt.plot(X_test, y_pred, color='red', label='Regression Line')
plt.xlabel('Age')
plt.ylabel('Fare')
plt.title('Titanic Linear Regression: Age vs Fare')
plt.legend()
plt.grid(True)
plt.show()
