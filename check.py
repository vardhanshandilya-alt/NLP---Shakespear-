import json

input_file = "shakespeare_modern.jsonl"
output_file = "shakespeare_modern_cleaned.jsonl"

with open(input_file, "r", encoding="utf-8") as infile, open(output_file, "w", encoding="utf-8") as outfile:
    for line_number, line in enumerate(infile, 1):
        try:
            record = json.loads(line)

            # Ensure 'input' and 'output' fields exist and convert to string
            if "input" in record and "output" in record:
                record["input"] = str(record["input"])
                record["output"] = str(record["output"])

                outfile.write(json.dumps(record) + "\n")
            else:
                print(f"Skipping line {line_number} missing required fields")

        except json.JSONDecodeError as e:
            print(f"Skipping invalid JSON at line {line_number}: {e}")

print(f"Cleaning complete. Cleaned file saved at {output_file}")
