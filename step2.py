from datasets import load_dataset

dataset = load_dataset(
    "json",
    data_files={"train": "shakespeare_modern_cleaned.jsonl"},
    split="train"
)

print(dataset)
print(dataset[0])
