
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("intern_performance_dataset.csv")

print("Original Dataset Shape:", df.shape)

# Remove duplicate records
df = df.drop_duplicates()

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Encode Department
encoder = LabelEncoder()
df["Department"] = encoder.fit_transform(df["Department"])

# Remove Intern_ID because it is only an identifier
df = df.drop(columns=["Intern_ID"])

# Define features and target
X = df.drop(columns=["Performance_Score"])
y = df["Performance_Score"]

# Save processed dataset
processed_df = X.copy()
processed_df["Performance_Score"] = y

processed_df.to_csv("processed_intern_dataset.csv", index=False)

print("\nPreprocessing completed!")
print("Features:", X.columns.tolist())
print("Target: Performance_Score")
print("Processed Dataset Shape:", processed_df.shape)

print("\nProcessed Dataset Preview:")
print(processed_df.head())
