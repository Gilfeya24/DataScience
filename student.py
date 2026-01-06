import pandas as pd
import random
import seaborn as sns
import matplotlib.pyplot as plt
from collections import Counter

# Simulate Survey Responses
def simulate_survey_responses(n=100):
    hours = ['<1','1-2','2-4','>4']
    time = ["morning", "noon", "evening", "night"]
    resource = ["notes", "vidoes", "tutor", "chatGPT"]
    gpa = ["low", "average","good", "outstanding"]

    data = {
        "hour_choices": random.choices(hours, k=n),
        "time_choices": random.choices(time, k=n),
        "resource_choices": random.choices(resource, k=n),
        "gpa_choices": random.choices(gpa, k=n)
    }

    return pd.DataFrame(data)

def survey_plot(df):
    sns.set(style="whitegrid")

    # Plot Study Hours
    hour_count = Counter(df['hour_choices'])
    hour_df = pd.DataFrame(hour_count.items(), columns=["Hours", "Count"])
    plt.figure(figsize=(6, 4))
    sns.barplot(x="Hours", y="Count", data=hour_df, palette="Blues")
    plt.title("Study Hours")
    plt.tight_layout()
    plt.show()

    # Plot Time Preferences
    df['time_choices'].value_counts().plot(kind='pie',autopct='%1.1f%%',title="time")
    plt.ylabel(" ")
    plt.tight_layout()
    plt.show()

    # Plot Resource Usage
    res_count = Counter(df['resource_choices'])
    res_df = pd.DataFrame(res_count.items(), columns=["Resource", "Count"])
    plt.figure(figsize=(6, 4))
    sns.barplot(y="Resource", x="Count", data=res_df, palette="Reds")
    plt.title("Resource Usage")
    plt.tight_layout()
    plt.show()

    # Plot GPA Distribution
    gpa_count = Counter(df['gpa_choices'])
    gpa_df = pd.DataFrame(gpa_count.items(), columns=["GPA", "Count"])
    plt.figure(figsize=(6, 4))
    sns.barplot(x="GPA", y="Count", data=gpa_df, palette="Greens")
    plt.title("GPA Distribution")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    df = simulate_survey_responses(100)
    print("RESULTS\n", df.head())
    survey_plot(df)
