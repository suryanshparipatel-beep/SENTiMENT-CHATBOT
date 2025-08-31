import pandas as pd

# Load the dataset
df = pd.read_csv("data/data.csv")

print("✅ First 10 rows:")
print(df.head(10))

print("\n✅ Total rows:", len(df))

print("\n✅ Missing values:")
print(df.isnull().sum())

print("\n✅ Class distribution:")
print(df['label'].value_counts())
