# ESConv Fine-Tuning

this task takes a pretrained AI model (Qwen2.5-1.5B) and trains it on emotional support conversations so it learns how to talk to people who are going through tough times. we also run a small experiment to find the best training settings.

two main scripts - finetune.py for actual training, ablation.py for the experiment.



## setup

```bash
pip install torch transformers datasets peft trl accelerate bitsandbytes matplotlib seaborn python-dotenv
```

thats all u need. make sure u have a gpu available.

---

## how to run

**step 1 - run the main training**

```bash
CUDA_VISIBLE_DEVICES=1 python finetune.py
```

this trains the model for 3 epochs. when done it saves the adapter weights to `./qwen-esconv-lora/final_adapter`. 

**step 2 - run the ablation experiment**

```bash
CUDA_VISIBLE_DEVICES=1 python rlhf/ablation.py
```

this runs 4 different configurations back to back and compares them. saves charts and results when done.and save in rlhf folder

---

## how the training works - explained simply

### the data - ESConv dataset

ESConv is a dataset of real emotional support conversations.
the conversations are formatted with special tags so the model knows who is speaking.

```
<|im_start|>user
i lost my job today and i dont know what to do
<|im_end|>
<|im_start|>assistant
that sounds really overwhelming, im here to listen...
<|im_end|>
```

the model reads thousands of these conversations and learns the pattern of how a good supporter responds.

### what fine-tuning actually does

the base Qwen model was trained on the whole internet. it knows everything but it doesnt talk like a therapist or emotional support person.  we show it only emotional support conversations and it gradually adjusts its behavior to match that style.

technically what happens is the model reads a conversation, tries to predict the next word, compares its prediction to the real word, calculates how wrong it was (thats the loss), and adjusts its weights slightly to do better next time. we do this millions of times across the dataset.

### LoRA - why we dont train all 1.5 billion parameters

training all 1.5B parameters would need like 30GB of gpu memory which most people dont have. LoRA is a trick.

instead of changing all the weights we freeze them completely and add tiny extra layers next to them. these tiny layers are called adapters. only the adapters change during training. the original model stays frozen.



### here  4 metrics we use

**training loss** - how wrong the model is on training data. should go down over time.

**validation loss** - how wrong on data it never saw. this is the real test. if this goes up while training loss goes down, the model is memorizing not learning.

**perplexity** - calculated as e^loss. its just another way to measure confusion. lower is better. a perplexity of 10 means the model is choosing between 10 equally likely words on average. perplexity of 2 means its very confident. we want low perplexity.

**loss gap** - difference between training loss and validation loss. if its small, the model is generalizing well. if its big, its overfitting.

---

## the ablation experiment - 

**setting 1 - LoRA rank (r)**

rank controls how big the adapter layers are.

- r=8 means smaller adapters, less memory, learns simpler patterns
- r=32 means bigger adapters, more memory, can learn more complex stuff

usually r=32 wins on perplexity because it has more capacity to learn the nuanced tone of emotional support conversations.

**setting 2 - which layers to modify**

the model has something called attention layers. they are the part that figures out which words in the sentence to focus on when predicting the next word. we can put LoRA adapters on some or all of them.

- q_proj and v_proj only - training 2 out of 4 attention matrices. faster, uses less memory
- q_proj, k_proj, v_proj, o_proj - training all 4 attention matrices. slower but usually better

the query (q) decides what to look for. the key (k) decides what is available to look at. the value (v) is the actual info retrieved. the output (o) combines everything. training all 4 gives the adapter more control over how the model processes context.



we train each one, measure perplexity on validation data, and compare. usually D wins (highest rank, all modules) but sometimes the difference is small.

**output files**

ablation_results.json - raw numbers for all 4 configs. perplexity, loss, training time etc.

ablation_heatmap.png - color chart where darker color = lower perplexity = better. easy to see the winner at a look.

inference_comparison.json - we give all 4 configs the same  predefine test message and save what each one responds. 

---

## results

training loss - starts around 3.0-4.0, should drop to around 2.5-2.7 by end of training

validation loss - should follow training loss closely. if it diverges upward after epoch 2 the model is overfitting

perplexity - anything below 15 on validation set is decent. below 12 is good. the two configs with r=32 should beat r=8 configs.

loss gap - ideally less than 0.3 between train and val loss. if its 1.0+ something went wrong.

---
