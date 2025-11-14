# Evaluation script for SST-2 (validation)
import os, glob, torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from transformers import BertTokenizer, BertForSequenceClassification
from datasets import load_dataset
from torch.utils.data import DataLoader

print("\n🚀 RUNNING EVALUATION...\n")

# ======  Locate Best Model Folder ======
OUT_DIR = "./sst2_outputs"

candidates_bin = glob.glob(os.path.join(OUT_DIR, "**", "pytorch_model.bin"), recursive=True)
candidates_safe = glob.glob(os.path.join(OUT_DIR, "**", "model.safetensors"), recursive=True)
candidates = candidates_bin + candidates_safe

if not candidates:
    raise ValueError("❌ No trained model checkpoint found!")

best_model_path = max(candidates, key=os.path.getmtime)
best_dir = os.path.dirname(best_model_path)
print(f"✅ Using best checkpoint: {best_dir}\n")

# ======  Load Model + Tokenizer ======
tokenizer = BertTokenizer.from_pretrained(best_dir)
model = BertForSequenceClassification.from_pretrained(best_dir)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# ====== Load and Tokenize Validation Data ======
dataset = load_dataset("glue", "sst2")
val_data = dataset["validation"]

def tokenize_fn(example):
    return tokenizer(example["sentence"], truncation=True, padding="max_length", max_length=128)

val_data = val_data.map(tokenize_fn, batched=True)
val_data.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
val_loader = DataLoader(val_data, batch_size=32)

# ======  Run Evaluation ======
preds_all, labels_all = [], []

with torch.no_grad():
    for batch in tqdm(val_loader, desc="Evaluating"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        outputs = model(input_ids, attention_mask=attention_mask)
        preds = outputs.logits.argmax(dim=-1)

        preds_all.extend(preds.cpu().numpy())
        labels_all.extend(labels.cpu().numpy())

# ======  Compute Metrics ======
accuracy = accuracy_score(labels_all, preds_all)
f1 = f1_score(labels_all, preds_all)
print(f"\n🎯 FINAL METRICS:")
print(f"   • Accuracy:  {accuracy * 100:.2f}%")
print(f"   • F1-score:  {f1 * 100:.2f}%")

print("\n📊 Classification Report:")
print(classification_report(labels_all, preds_all, target_names=["Negative", "Positive"]))

# ======  Confusion Matrix ======
cm = confusion_matrix(labels_all, preds_all)
disp = ConfusionMatrixDisplay(cm, display_labels=["Negative", "Positive"])
disp.plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix - SST-2 Validation Set")
plt.show()

# ======  Save Metrics ======
os.makedirs("results", exist_ok=True)
np.savez("results/eval_metrics.npz", accuracy=accuracy, f1=f1, cm=cm)
print("\n✅ Evaluation complete. Metrics saved to 'results/eval_metrics.npz'") 
