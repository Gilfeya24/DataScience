import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

#Sample data
data = {
    'Name': ['Alice', 'Bob', 'Charlie', 'David', 'Eva'],
    'Marks': [85, 92, 78, 88, 76],
    'Subject': ['Math', 'Science', 'Math', 'Science', 'Math']
}
# Convert to DataFrame
df = pd.DataFrame(data)
# Save to CSV
df.to_csv('student_scores.csv', index=False)
# Load CSV file
df_loaded = pd.read_csv('student_scores.csv')
print(df_loaded)
# column wise sorting
column_sorted_df = df_loaded.apply(sorted, axis=0)
print("\nColumn-wise sorted DataFrame:")
print(column_sorted_df)


# Bar plot of marks per student
sns.barplot(x='Name', y='Marks', hue='Subject', data=df_loaded)
plt.title('Student Marks by Subject')
plt.ylabel('Marks')
plt.xlabel('Student Name')
plt.tight_layout()
plt.show()




"""import csv
from operator import itemgetter

# Data to be written
data = [
    ["Name", "Age", "City"],
    ["Alice", 25, "New York"],
    ["Bob", 30, "Los Angeles"],
    ["Charlie", 35, "Chicago"]
]

# Writing to a CSV file
with open('people.csv', 'w', newline='') as file:
    writer = csv.writer(file)
    writer.writerows(data)
with open('people.csv', newline='') as f:
    reader = csv.reader(f)
    header=next(reader)
    sorted_rows = sorted(reader, key=itemgetter(1), reverse=False)
    for row in sorted_rows:
        print(row)


# row sorting
sorted_df = df_loaded.sort_values(by='Marks')
print("\nSorted by Marks:")
print(sorted_df)
"""
