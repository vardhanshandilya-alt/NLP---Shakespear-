import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# You must be authenticated with Hugging Face and have access to the Mistral model

model_name = "mistralai/Mistral-7B-v0.1"

# Configure quantization with CPU offloading enabled
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    llm_int8_enable_fp32_cpu_offload=True,  # <-- This enables CPU offload
)

# Set a custom device map so the entire model loads on CPU, minimizing RAM issues
device_map = {"": "cpu"}  # You can specify some layers on GPU if enough RAM

# Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left", model_max_length=512)
tokenizer.pad_token = tokenizer.eos_token

# Load model with quantization and CPU offload
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map=device_map,
)

print("Model loaded with CPU offload enabled.")

