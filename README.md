# LoRA Fine-Tuning T5 for Text-to-SQL Generation

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange?logo=pytorch)
![HuggingFace](https://img.shields.io/badge/HuggingFace-PEFT%20%7C%20Transformers-yellow?logo=huggingface)
![WandB](https://img.shields.io/badge/Weights%20%26%20Biases-tracked-blue?logo=weightsandbiases)
![Dataset](https://img.shields.io/badge/Dataset-WikiSQL-green)
![UTBM](https://img.shields.io/badge/UTBM-DS52%20H2025-lightgrey)

> **Parameter-efficient fine-tuning of T5-small for natural language → SQL translation using LoRA (rank-16), evaluated with BLEU score before and after training, tracked on WandB.**

---

## Overview

This project fine-tunes `t5-small` on the [WikiSQL](https://huggingface.co/datasets/wikisql) dataset to translate plain-English questions into SQL queries. Rather than updating all 61M parameters, **LoRA (Low-Rank Adaptation)** is used to inject trainable rank-decomposition matrices into the attention layers — training only **~590K parameters (0.97%)** while preserving the base model weights.

BLEU score is measured before and after fine-tuning to quantify the improvement.

---

## Why LoRA?

Full fine-tuning of a seq2seq model on WikiSQL is expensive and prone to catastrophic forgetting. LoRA:
- **Freezes** the pretrained T5 weights entirely
- **Injects** small trainable matrices `A` and `B` (rank `r=16`) into attention projections
- At inference, the adapted weight is: `W' = W + α/r · (B × A)`

Result: dramatically reduced GPU memory usage and training time, with competitive performance.

---

## Architecture

```
Input: "translate English to SQL: <question>"
    │
    ▼
T5-small encoder (frozen)
    │
    ▼
LoRA-adapted attention layers  ← only these are trained
  (r=16, alpha=32, dropout=0.05)
    │
    ▼
T5-small decoder (frozen)
    │
    ▼
Output: SQL query (e.g. "SELECT count(*) FROM table WHERE ...")
```

---

## LoRA Configuration

```python
lora_config = LoraConfig(
    r=16,               # Rank: controls adapter capacity
    lora_alpha=32,      # Scaling factor (effective LR multiplier)
    task_type=TaskType.SEQ_2_SEQ_LM,
    lora_dropout=0.05,
    bias="none"
)
```

**Trainable parameters:** 589,824 / 61,096,448 total → **0.97%**

---

## Dataset — WikiSQL

- ~80K natural language / SQL pairs
- Split: 80% train / 20% test
- Input prefix: `"translate English to SQL: "` + question
- Target: `sql["human_readable"]` (human-readable SQL string)
- Max token length: 128 (input and target)

**Example:**
```
Input:  "translate English to SQL: How many players have a position of midfielder?"
Target: "SELECT COUNT Player FROM table WHERE Position = midfielder"
```

---

## Results

| Stage | BLEU Score |
|-------|-----------|
| Base T5-small (no fine-tuning) | **0.048** |
| After LoRA fine-tuning (1 epoch) | **logged via WandB** |

WandB project: `text2sql-lora-finetune` · Run: `t5-S-LoRA-r-16-a-32`

---

## Training Setup

| Parameter | Value |
|-----------|-------|
| Model | `t5-small` |
| LoRA rank `r` | 16 |
| LoRA alpha | 32 |
| Epochs | 1 |
| Batch size (train) | 8 |
| Eval strategy | every 500 steps |
| Hardware | CUDA GPU |
| Logging | WandB |

---

## Stack

- `transformers` (T5ForSeq2SeqLM, Trainer, TrainingArguments)
- `peft` (LoraConfig, get_peft_model) — HuggingFace PEFT
- `datasets` — WikiSQL loading
- `evaluate` — BLEU metric
- `wandb` — experiment tracking
- `torch` — CUDA training

---

## How to Run

```bash
# 1. Install dependencies
pip install -U transformers datasets peft accelerate wandb evaluate

# 2. Set WandB API key (do NOT hardcode keys)
export WANDB_API_KEY=your_wandb_api_key

# 3. (Optional) HuggingFace login for gated models
huggingface-cli login

# 4. Run the notebook
jupyter notebook DS52_Lab4_LoRA_Fine_Tune_T5.ipynb
```

The fine-tuned adapter is saved to `./finetuned-lora-t5-sql/` and can be reloaded with:
```python
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

base = AutoModelForSeq2SeqLM.from_pretrained("t5-small")
model = PeftModel.from_pretrained(base, "./finetuned-lora-t5-sql")
tokenizer = AutoTokenizer.from_pretrained("./finetuned-lora-t5-sql")
```

---

## Exploration: LoRA Hyperparameter Tuning

The notebook includes an exploration challenge — try:
- Higher rank (`r=32`, `r=64`) for more capacity
- Alternative initializations (`pissa`)
- Larger base models (`t5-base`, `t5-large`)
- More training epochs

---

## Project Structure

```
lora-t5-sql-generation/
├── DS52_Lab4_LoRA_Fine_Tune_T5.ipynb   # Main training notebook
└── finetuned-lora-t5-sql/              # Saved adapter (auto-generated)
    ├── adapter_config.json
    ├── adapter_model.safetensors
    └── tokenizer_config.json
```

---

## Context

Academic project — **DS52 Lab 4**, UTBM, Winter 2025.
