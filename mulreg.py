
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
import pandas as pd
# Sample dataset
data = {
    'Size': [2104, 1600, 2400, 1416, 3000, 1985, 1534, 1427, 1380],
    'Bedrooms': [3, 3, 3, 2, 4, 4, 3, 3, 3],
    'Age': [15, 20, 25, 20, 10, 18, 30, 8, 14],
    'Price': [399, 329, 369, 232, 540, 400, 300, 315, 295]
}

df = pd.DataFrame(data)

# Define features and target
X = df[['Size', 'Bedrooms', 'Age']]
y = df['Price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create model and fit
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluation
print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)
print("Mean Absolute Error (MAE):", mean_absolute_error(y_test, y_pred))
print("Mean Squared Error (MSE):", mean_squared_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

# Predicting for new data (example)
new_house = [[2000, 3, 10]]  # 2000 sqft, 3 bedrooms, 10 years old
predicted_price = model.predict(new_house)
print(f"Predicted Price for 2000 sqft, 3 BHK, 10 yrs old: ₹{predicted_price[0]:.2f} Lakhs")
from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')

# Use only Size and Age for 3D plot
ax.scatter(df['Size'], df['Age'], df['Price'], color='purple')
ax.set_xlabel('Size (sqft)')
ax.set_ylabel('Age (years)')
ax.set_zlabel('Price (Lakhs)')
ax.set_title('3D Plot: Size, Age vs Price')
plt.show()
