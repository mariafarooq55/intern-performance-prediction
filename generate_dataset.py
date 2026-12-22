
import pandas as pd
import numpy as np

# Reproducible random data
np.random.seed(42)

# Number of interns
n = 500

# Departments
departments = ["IT", "HR", "Marketing", "Finance", "Sales"]

# Generate dataset
data = {
    "Intern_ID": [f"INT{i:03d}" for i in range(1, n + 1)],

    "Department": np.random.choice(departments, n),

    "Total_Tasks": np.random.randint(10, 51, n),

    "Avg_Completion_Time": np.round(
        np.random.uniform(1, 12, n), 2
    ),

    "Feedback_Rating": np.round(
        np.random.uniform(1, 5, n), 1
    ),

    "Total_Working_Days": np.random.randint(20, 31, n),

}

df = pd.DataFrame(data)

# Generate completed tasks
df["Completed_Tasks"] = [
    np.random.randint(0, total + 1)
    for total in df["Total_Tasks"]
]

# Calculate completion rate
df["Completion_Rate"] = (
    df["Completed_Tasks"] / df["Total_Tasks"]
) * 100

df["Completion_Rate"] = df["Completion_Rate"].round(2)

# Generate attendance
df["Present_Days"] = [
    np.random.randint(0, days + 1)
    for days in df["Total_Working_Days"]
]

# Calculate attendance rate
df["Attendance_Rate"] = (
    df["Present_Days"] / df["Total_Working_Days"]
) * 100

df["Attendance_Rate"] = df["Attendance_Rate"].round(2)

# Generate performance score
df["Performance_Score"] = (
    df["Completion_Rate"] * 0.40
    + (df["Feedback_Rating"] / 5 * 100) * 0.30
    + df["Attendance_Rate"] * 0.20
    + (100 - (df["Avg_Completion_Time"] / 12 * 100)) * 0.10
)

# Add small random variation
df["Performance_Score"] += np.random.normal(0, 3, n)

# Keep scores between 0 and 100
df["Performance_Score"] = (
    df["Performance_Score"].clip(0, 100).round(2)
)

# Save CSV
df.to_csv("intern_performance_dataset.csv", index=False)

print("Dataset created successfully!")
print("Total Interns:", len(df))
print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nDataset saved as intern_performance_dataset.csv")
