# Import required libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# Load the Iris dataset
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

# Display the first five rows
print("First Five Rows of the Iris Dataset:\n", df.head())

# Descriptive statistics
print("\nDescriptive Statistics:\n", df.describe())

# Check for missing values
print("\nMissing Values Count:\n", df.isnull().sum())

# Drop missing values if any (for demonstration, Iris dataset has no NaN values)
df_cleaned = df.dropna()
print("\nDataset after dropna (if any missing values existed):\n", df_cleaned.head())

# Visualize the data using a pairplot
sns.pairplot(df_cleaned, hue='species')
plt.suptitle("Pairplot of Iris Dataset", y=1.02)
plt.show()
