"""
Train a multi-label DistilBERT classifier on the free Disaster Response Messages dataset.

It learns: is the message disaster-related, does it ask for help, mentions of death,
missing people, search & rescue, medical help, and which supplies (water/food/shelter/
clothing/medical products) are needed, plus disaster type.

Counts (dead / injured / need rescue) and locations are extracted by analyzer.py.

Run from the VS Code terminal (inside the project's virtual environment):
    python train.py --fast      # quick CPU test: ~3000 messages, 1 epoch (minutes)
    python train.py             # full training (needs a GPU, or leave it running for hours on CPU)
Output: extraction/disaster_model/  (hand this folder + analyzer.py to your teammate)
"""
import argparse
import json
import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

BASE_MODEL = "distilbert-base-uncased"   # small, fast, free
import os
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "disaster_model")
DATASET = "community-datasets/disaster_response_messages"  # if the id changes, search "disaster_response_messages" on huggingface.co/datasets
LABELS = [
    "related", "request", "search_and_rescue", "medical_help", "death", "missing_people",
    "water", "food", "shelter", "clothing", "medical_products",
    "floods", "storm", "fire", "earthquake",
]
MAX_LEN = 128

parser = argparse.ArgumentParser()
parser.add_argument("--fast", action="store_true", help="small subset, 1 epoch, for CPU laptops")
parser.add_argument("--epochs", type=int, default=3)
cli = parser.parse_args()
if cli.fast:
    MAX_LEN = 64
if not torch.cuda.is_available():
    print("No GPU found - training on CPU. Use --fast, or train on a free Colab GPU instead.")

ds = load_dataset(DATASET)
if cli.fast:
    ds["train"] = ds["train"].shuffle(seed=0).select(range(3000))
    ds["validation"] = ds["validation"].select(range(500))
    ds["test"] = ds["test"].select(range(500))
tok = AutoTokenizer.from_pretrained(BASE_MODEL)


def prep(batch):
    texts = [m if m else o for m, o in zip(batch["message"], batch["original"])]
    enc = tok(texts, truncation=True, max_length=MAX_LEN)
    # label value 2 in "related" means unrelated/noise, so only ==1 counts as positive
    enc["labels"] = [[float(batch[l][i] == 1) for l in LABELS] for i in range(len(texts))]
    return enc


keep = ds["train"].column_names
ds = ds.map(prep, batched=True, remove_columns=keep)


def metrics(eval_pred):
    logits, y = eval_pred
    pred = (1 / (1 + np.exp(-logits)) >= 0.5).astype(int)
    y = y.astype(int)
    return {
        "f1_micro": f1_score(y, pred, average="micro", zero_division=0),
        "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
    }


model = AutoModelForSequenceClassification.from_pretrained(
    BASE_MODEL, num_labels=len(LABELS), problem_type="multi_label_classification",
    id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)},
)

args = TrainingArguments(
    output_dir="checkpoints",
    num_train_epochs=1 if cli.fast else cli.epochs,
    per_device_train_batch_size=16 if cli.fast else 32,
    per_device_eval_batch_size=64,
    learning_rate=5e-5,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1_micro",
    fp16=torch.cuda.is_available(),
    report_to="none",
)

trainer = Trainer(
    model=model, args=args,
    train_dataset=ds["train"], eval_dataset=ds["validation"],
    data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics,
)
trainer.train()
print("TEST:", trainer.evaluate(ds["test"]))

trainer.save_model(OUT_DIR)
tok.save_pretrained(OUT_DIR)
json.dump(LABELS, open(f"{OUT_DIR}/labels.json", "w"))
print(f"Saved to {OUT_DIR}")
