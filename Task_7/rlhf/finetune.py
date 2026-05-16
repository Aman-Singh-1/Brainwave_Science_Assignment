import os
import torch
from dotenv import load_dotenv
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer
)
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig 

# Load environment variables (like API keys if needed)
load_dotenv()

# Model we are using
MODEL_ID = "Qwen/Qwen2.5-1.5B"
OUTPUT_DIR = "./qwen-esconv-lora"

# Your local dataset paths
DATA_FILES = {
    "train": "/home/guestid/Laab_saas/module_2/Task_7/data/train.json",
    "validation": "/home/guestid/Laab_saas/module_2/Task_7/data/validation.json",
    "test": "/home/guestid/Laab_saas/module_2/Task_7/data/test.json"
}

# Load dataset from json files
print("Loading dataset...")
dataset = load_dataset("json", data_files=DATA_FILES)
print(f"Loaded {len(dataset['train'])} training samples.")

# If no padding token, use EOS token
print("Loading tokenizer and model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Load model on GPU automatically
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    device_map="auto",
    trust_remote_code=True
)

# LoRA setup 
print("Configuring LoRA...")
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
# Training settings
training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=4,          
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    num_train_epochs=3,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=50,
    save_strategy="steps",
    save_steps=50,
    optim="paged_adamw_32bit",              # Helps save GPU VRAM
    fp16=not torch.cuda.is_bf16_supported(),
    bf16=torch.cuda.is_bf16_supported(),
    max_grad_norm=0.3,
    warmup_ratio=0.03,
    report_to="none",
    
    # TRL specific arguments
    dataset_text_field="text", 
    max_length=1024,
)


# Initialize TRL SFTTrainer
print("Initializing SFTTrainer...")
trainer = SFTTrainer(
# Handing the RAW base model to SFTTrainer
    model=model,                 
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
# SFTTrainer will apply this config for us safely
    peft_config=lora_config,     
    args=training_args,
    processing_class=tokenizer,  
)


#Start Fine-Tuning

print("Starting training on GPU...")
trainer.train()

# Save the final LoRA adapter
trainer.model.save_pretrained(f"{OUTPUT_DIR}/final_adapter")
tokenizer.save_pretrained(f"{OUTPUT_DIR}/final_adapter")
print(f"Training complete! Adapter safely saved to {OUTPUT_DIR}/final_adapter")


# a-
# Mental-T5 and Mental-BART were excluded from LoRA fine-tuning because LoRA is designed for decoder-only Transformer architectures, where linear projections in self-attention layers can be efficiently adapted using low-rank updates. 
# Models like LLaMA, Mistral, Qwen, and Phi follow this decoder-only structure, so LoRA can be injected cleanly into their attention and MLP layers.
#This creates multiple architectural complications:
#1-Parameter placement mismatch becuase  we sepratelyhandle encoder self-attention and decoder self-attention, and cross-attention layers.
# Non-uniform attention flow which break (query,key,value) projection uniformly and it increase complexity across components.So they were excluded to maintain architectural consistency across all LoRA-based experiments.


#b-
# LoRA rank controls how many parameters we train and how flexible the model update can be, these are empathytic conversations that require pattern based behavioral changes not complex reasoning tasks, 
# so the model can already capture necessary changes with low rank, and adding more parameters does not lead to better generalization but just overfitting to training data.
# Higher rank means more trainable parameters and more ability to learn complex changes.# But in this experiment, increasing rank from 8 to 32 does not improve performance.
# This means the task is already easy for the model and does not need high rank. Instead, performance improves more when we adapt more layers (q, k, v, o) than just increasing rank.because:It changes attention formation(q,k),changes value aggregation (v) and 
#It affects output mixing (o), So after rank 8, adding more rank mostly does not help and becomes waste of capacity we see the the low-rank saturation effect 
# where the model can already capture necessary changes with low rank, and adding more parameters does not lead to better generalization but just overfitting to training data.


#c-
# q_proj and v_proj mostly control what tokens the model pays attention to and what info is passed.
# so when we train only q and v, we are basically tweaking "what to look at" and "what to output".

# k_proj changes how tokens match with each other (attention scores).
# so adding k_proj means we are not just changing output, we are changing the whole attention pattern itself.
#
# o_proj is the final mixing step after attention.
# so updating it changes how attention result is combined before going to next layer.
#
# gradient flow idea: q,v only give  gradients mostly adjust selection of info
# - q,k,v,o -> gradients flow through full attention path (match, weight, and output mix)

# this helps when task needs big behavior change or new style and  model needs new attention patterns
# This hurts when task is simple and model just needs to adjust what info to focus on and output, not how to match tokens or mix outputs.
