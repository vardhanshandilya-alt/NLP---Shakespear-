import pandas as pd
import json

# Load your combined CSV file
df = pd.read_csv("combined_shakespeare.csv")

# Open a new file to write JSONL
with open("shakespeare_modern.jsonl", "w", encoding="utf-8") as jsonl_file:
    for _, row in df.iterrows():
        # Create dictionary with input/output fields (adjust if your headers are different)
        record = {
            "input": row["og_response"],          # Shakespearean text column name
            "output": row["translated_dialog"]   # Modern English column name
        }
        # Write as a JSON line
        jsonl_file.write(json.dumps(record) + "\n")
