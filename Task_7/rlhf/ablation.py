import os
import time
import json
import math
import gc
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from dotenv import load_dotenv
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig


# 1. Configuration & Setup

load_dotenv()
os.makedirs("rlhf", exist_ok=True)

MODEL_ID = "Qwen/Qwen2.5-1.5B"
DATA_FILES = {
    "train": "/home/guestid/Laab_saas/module_2/Task_7/data/train.json",
    "validation": "/home/guestid/Laab_saas/module_2/Task_7/data/validation.json",
}

# The 5 fixed prompts for latency testing and before/after comparison
FIXED_PROMPTS = [
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nI feel like I'm not good enough.<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nMy dog just passed away and I don't know what to do.<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nI'm so stressed about my upcoming exams.<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nI had a fight with my best friend.<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nLife just feels incredibly overwhelming right now.<|im_end|>\n<|im_start|>assistant\n"
]

# Ablation Grid
RANKS = [8, 32]
TARGET_MODULE_SETS = [
    ["q_proj", "v_proj"],
    ["q_proj", "k_proj", "v_proj", "o_proj"]
]

# Helper Functions
def load_base_model_and_tokenizer():
    """Loads a fresh copy of the model and tokenizer onto the GPU."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    return model, tokenizer

def run_inference(model, tokenizer, prompts):
    """Measures latency and returns generated texts."""
    model.eval()
    latencies = []
    responses = []
    
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        start_time = time.time()
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_new_tokens=50, 
                temperature=0.7, 
                pad_token_id=tokenizer.pad_token_id
            )
            
        latency = time.time() - start_time
        latencies.append(latency)
        
        response_text = tokenizer.decode(outputs[0], skip_special_tokens=False)
# Extract just the assistant's reply for cleaner logs
        reply = response_text.split("<|im_start|>assistant\n")[-1].replace("<|im_end|>", "").strip()
        responses.append(reply)
        
    avg_latency = sum(latencies) / len(latencies)
    return avg_latency, responses

# Preparation: Load Data & Get 'Before' Inference
print("Loading dataset...")
full_dataset = load_dataset("json", data_files=DATA_FILES)

# Create a 50-sample held-out set for Perplexity evaluation
eval_50 = full_dataset["validation"].select(range(50))

print("Fetching 'Before' inference on base model...")
base_model, tokenizer = load_base_model_and_tokenizer()
_, before_responses = run_inference(base_model, tokenizer, FIXED_PROMPTS)

# Delete base model to free VRAM for the training loops
del base_model
gc.collect()
torch.cuda.empty_cache()

# The Ablation Loop
results = []
best_config = None
best_ppl = float('inf')
best_after_responses = []

run_idx = 1
for r in RANKS:
    for targets in TARGET_MODULE_SETS:
        config_name = f"r{r}_{'-'.join(targets)}"
        output_dir = f"./rlhf/ablation_{config_name}"
        print(f"\n--- Starting Run {run_idx}/4: {config_name} ---")
        
#  Load fresh model
        model, tokenizer = load_base_model_and_tokenizer()
        
# Configure LoRA
        lora_config = LoraConfig(
            r=r,
            lora_alpha=32,
            target_modules=targets,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )
        
#  Configure Trainer
        training_args = SFTConfig(
            output_dir=output_dir,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
 # Ablation loops should be quick; adjusting to 1 epoch
            num_train_epochs=1,          
            logging_steps=10,
# Don't save intermediate checkpoints to save disk space
            save_strategy="no",           
            optim="paged_adamw_32bit",
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            max_grad_norm=0.3,
            report_to="none",
            dataset_text_field="text",
# Keep sequence length manageable for speed
            max_length=512,           
        )
        
        trainer = SFTTrainer(
            model=model,
            train_dataset=full_dataset["train"],
            eval_dataset=eval_50,
            peft_config=lora_config,
            args=training_args,
            processing_class=tokenizer,
        )
        
# Train
        print("Training...")
        train_result = trainer.train()
        final_train_loss = train_result.metrics.get("train_loss", 0.0)
        
# Evaluate Perplexity
        print("Evaluating...")
        eval_metrics = trainer.evaluate()
        eval_loss = eval_metrics.get("eval_loss", 0.0)
        perplexity = math.exp(eval_loss)
        
#  Measure Latency & Get Responses
        print("Measuring latency...")
# trainer.model gives us the LoRA-wrapped model
        avg_latency, after_responses = run_inference(trainer.model, tokenizer, FIXED_PROMPTS)
        
#  Record Results
        config_data = {
            "config_name": config_name,
            "rank": r,
            "targets": targets,
            "final_train_loss": round(final_train_loss, 4),
            "eval_perplexity": round(perplexity, 4),
            "avg_latency_seconds": round(avg_latency, 4)
        }
        results.append(config_data)
# Track best model based on Perplexity
        if perplexity < best_ppl:
            best_ppl = perplexity
            best_config = config_name
            best_after_responses = after_responses
            
#  Aggressive VRAM Cleanup (CRITICAL)
        print("Cleaning up VRAM...")
        del trainer
        del model
        gc.collect()
        torch.cuda.empty_cache()
        
        run_idx += 1

#  Export JSON Results

with open("rlhf/ablation_results.json", "w") as f:
    json.dump(results, f, indent=4)
print(f"\nSaved rlhf/ablation_results.json")


# Export Inference Comparison (Best Config)

inference_comparison = []
for i, prompt in enumerate(FIXED_PROMPTS):
    inference_comparison.append({
        "prompt": prompt.replace("<|im_start|>", "").replace("<|im_end|>", "").strip(),
        "before_base_model": before_responses[i],
        "after_best_model": best_after_responses[i]
    })
    
with open("rlhf/inference_comparison.json", "w") as f:
    json.dump({
        "best_configuration": best_config,
        "validation_perplexity": round(best_ppl, 4),
        "comparisons": inference_comparison
    }, f, indent=4)
print(f"Saved rlhf/inference_comparison.json")


# Generate Heatmap for Perplexity
# Format data for heatmap
heatmap_data = [[0, 0], [0, 0]]  # 2x2 grid
row_labels = ["q, v", "q, k, v, o"]
col_labels = ["r=8", "r=32"]

for res in results:
    row_idx = 0 if len(res["targets"]) == 2 else 1
    col_idx = 0 if res["rank"] == 8 else 1
    heatmap_data[row_idx][col_idx] = res["eval_perplexity"]

plt.figure(figsize=(8, 6))
sns.heatmap(heatmap_data, annot=True, fmt=".3f", cmap="YlGnBu", 
            xticklabels=col_labels, yticklabels=row_labels)
plt.title("Ablation Study: Validation Perplexity")
plt.xlabel("LoRA Rank (r)")
plt.ylabel("Target Modules")
plt.tight_layout()
plt.savefig("rlhf/ablation_heatmap.png", dpi=300)
print(f"Saved rlhf/ablation_heatmap.png")
print("\nAblation study complete! All outputs generated in the 'rlhf' directory.")