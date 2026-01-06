import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
data={
    "sid":[1,2,3,4,5,6,7],
    "name":["a","b","c","d","e","f","g"],
    "maths":[60,np.nan,75,65,80,45,60],
    "science":[40,50,69,np.nan,np.nan,90,70],
    "english":[50,68,30,45,67,np.nan,80]
    }

df=pd.DataFrame(data)
df_mean=pd.DataFrame(data)
df_med=pd.DataFrame(data)
df_mode=pd.DataFrame(data)

sns.heatmap(df.isnull(),cmap="viridis",cbar="False",yticklabels=False)
plt.title("missing values")
plt.show()

print("orginal data set",df)

print("descriptive statistics\n",df.describe())
print("missing count",df.isnull().sum())
df_dropna=df.dropna()
print("\nafter dropna",df_dropna)
df_fill=df.fillna(0)
print("filled 0",df_fill)

df_mean["maths"]=df_mean["maths"].fillna(df_mean["maths"].mean())
df_mean["science"]=df_mean["science"].fillna(df_mean["science"].mean())
df_mean["english"]=df_mean["english"].fillna(df_mean["english"].mean())
print("\n",df_mean)

df_med["maths"]=df_med["maths"].fillna(df_med["maths"].median())
df_med["science"]=df_med["science"].fillna(df_med["science"].median())
df_med["english"]=df_med["english"].fillna(df_med["english"].median())
print("\n",df_med)

df_mode["maths"]=df_mode["maths"].fillna(df_mode["maths"].mode()[0])
df_mode["science"]=df_mode["science"].fillna(df_mode["science"].mode()[0])
df_mode["english"]=df_mode["english"].fillna(df_mode["english"].mode()[0])
print("\n",df_mode)

sns.boxplot(data=df_mean[["maths","science","english",]])
plt.show()

#teacher given

"""import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Sample student dataset
data = {
    'StudentID': [101, 102, 103, 104, 105, 106, 107, 108],
    'Name': ['Alice', 'Bob', 'Charlie', 'David', 'Eva', 'Frank', 'Grace', 'Helen'],
    'Math': [78, 85, np.nan, 95, 67, 90, np.nan, 88],
    'Science': [82, np.nan, 79, 92, 74, np.nan, 70, 88],
    'English': [85, 89, 76, 94, 69, 85, 73, np.nan]
}

df = pd.DataFrame(data)
df_mean = pd.DataFrame(data)
df_median = pd.DataFrame(data)
df_mode = pd.DataFrame(data)
print("Original Dataset:\n", df)

# Visualize missing data
sns.heatmap(df.isnull(), cmap='viridis', cbar=False, yticklabels=False)
#sns.heatmap(df.isnull(), cmap='viridis', annot=True,fmt='g')

plt.title("Missing Values Heatmap")
plt.show()


# Summary statistics
print("Descriptive Statistics:\n", df.describe())

# Count missing values
print("\nMissing Values Count:\n", df.isnull().sum())

df_dropna = df.dropna()
print("\nAfter Dropna:\n", df_dropna)

df_fill_constant = df.fillna(0)
print("\nAfter Fillna (0):\n", df_fill_constant)

#Mean Imputation
df_mean['Math'] = df_mean['Math'].fillna(df_mean['Math'].mean())
df_mean['Science'] = df_mean['Science'].fillna(df_mean['Science'].mean())
df_mean['English'] = df_mean['English'].fillna(df_mean['English'].mean())
print(df_mean)
# Median Imputation
df_median['Math'] = df_median['Math'].fillna(df_median['Math'].median())
df_median['Science'] = df_median['Science'].fillna(df_median['Science'].median())
df_median['English'] = df_median['English'].fillna(df_median['English'].median())
print(df_median)
# Mode Imputation
df_mode['Math'] = df_mode['Math'].fillna(df_mode['Math'].mode()[0])
df_mode['Science'] = df_mode['Science'].fillna(df_mode['Science'].mode()[0])
df_mode['English'] = df_mode['English'].fillna(df_mode['English'].mode()[0])
print(df_mode)
#sns.heatmap(df, cmap='viridis', cbar=False, yticklabels=False)
# Boxplot after Mean Imputation
plt.figure(figsize=(10,5))
sns.boxplot(data=df_mean[['Math', 'Science', 'English']])
plt.title("Boxplot After Mean Imputation")
plt.show()"""

