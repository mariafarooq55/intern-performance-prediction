
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("intern_performance_dataset.csv")

# Display basic information
print("Dataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate Records:", df.duplicated().sum())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Department distribution
print("\nDepartment Distribution:")
print(df["Department"].value_counts())

# Set visualization style
sns.set_theme(style="whitegrid")

# 1. Department distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Department")
plt.title("Intern Distribution by Department")
plt.tight_layout()
plt.show()

# 2. Performance score distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Performance_Score"], bins=20, kde=True)
plt.title("Performance Score Distribution")
plt.tight_layout()
plt.show()

# 3. Attendance vs Performance
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="Attendance_Rate",
    y="Performance_Score"
)
plt.title("Attendance vs Performance")
plt.tight_layout()
plt.show()

# 4. Feedback vs Performance
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="Feedback_Rating",
    y="Performance_Score"
)
plt.title("Feedback Rating vs Performance")
plt.tight_layout()
plt.show()

# 5. Correlation heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(
    df.select_dtypes(include="number").corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.show()

print("\nEDA completed successfully!")
