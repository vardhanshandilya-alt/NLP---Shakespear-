import pandas as pd

# List your CSV file names here (adjust to your actual file names)
csv_files = ['test.csv', 'train.csv']

# Read and concatenate CSVs
combined_df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)

# Optional: Save the combined data to a new CSV file
combined_df.to_csv('combined_shakespeare.csv', index=False)

# Preview combined dataset
print(combined_df.head())
