import os
import json
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (AutoTokenizer,
 AutoModelForSequenceClassification,
  get_linear_schedule_with_warmup)

# ---------------- Config ----------------
MODEL_NAME = "asafaya/bert-base-arabic" # سيقرأه من الكاش المحلي
TRAIN_CSV = "data/processed/train.csv"
TEST_CSV = "data/processed/test.csv"
OUTPUT_DIR = "models/arabertv2-sentiment"
BATCH_SIZE = 8
NUM_EPOCHS = 3 # قللتها قليلاً لتسريع العملية أوفلاين
MAX_LENGTH = 128
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ----------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(SEED)

# كلاس مخصص لتحميل البيانات بدلاً من مكتبة datasets المفقودة
class ArabicSentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, item):
        text = str(self.texts[item])
        label = self.labels[item]
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

# 1. تحميل البيانات وتجهيز الموديل
print(f"--- Loading data and model on {DEVICE} ---")
train_df = pd.read_csv(TRAIN_CSV)
test_df = pd.read_csv(TEST_CSV)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
model.to(DEVICE)

# 2. تجهيز الـ DataLoaders
train_ds = ArabicSentimentDataset(train_df['tweet'].values, train_df['label'].values, tokenizer, MAX_LENGTH)
test_ds = ArabicSentimentDataset(test_df['tweet'].values, test_df['label'].values, tokenizer, MAX_LENGTH)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

# استخدم النسخة الموجودة داخل torch
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

# 4. دورة التدريب (Manual Loop)
print("🚀 Starting Training Offline...")
model.train()

for epoch in range(NUM_EPOCHS):
    total_loss = 0
    for batch in train_loader:
        optimizer.zero_grad()
        
        input_ids = batch['input_ids'].to(DEVICE)
        attention_mask = batch['attention_mask'].to(DEVICE)
        labels = batch['labels'].to(DEVICE)
        
        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(train_loader)
    print(f"✅ Epoch {epoch+1}/{NUM_EPOCHS} | Average Loss: {avg_loss:.4f}")

# 5. حفظ الموديل النهائي
os.makedirs(OUTPUT_DIR, exist_ok=True)
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"🎉 Training complete! Model saved to: {OUTPUT_DIR}")