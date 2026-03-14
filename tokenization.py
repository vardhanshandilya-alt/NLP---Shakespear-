from datasets import load_dataset
from transformers import AutoTokenizer

# Step 1: Load your cleaned JSONL dataset locally
dataset = load_dataset(
    "json",
    data_files={"train": "shakespeare_modern_cleaned.jsonl"},
    split="train"
)

print(f"Loaded dataset with {len(dataset)} examples")
print(dataset[0])

# Step 2: Choose a valid tokenizer/model name from Hugging Face Hub
model_name = "t5-small"  # Example: 't5-small', you can switch this as needed

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Step 3: Tokenization and preprocessing function for seq2seq model
def preprocess_function(examples):
    inputs = examples["input"]
    targets = examples["output"]
    model_inputs = tokenizer(
        inputs, max_length=128, truncation=True, padding="max_length"
    )
    
    # Tokenize targets with the same max length and padding
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            targets, max_length=128, truncation=True, padding="max_length"
        )
    
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

# Step 4: Apply tokenization
tokenized_dataset = dataset.map(preprocess_function, batched=True)

# Step 5: Remove original text columns, set format for PyTorch (or TensorFlow)
tokenized_dataset = tokenized_dataset.remove_columns(["input", "output"])
tokenized_dataset.set_format(type="torch")

print(tokenized_dataset[0])

