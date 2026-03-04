import sys, os
sys.path.insert(0, "/workspace/healthai-suite")
os.chdir("/workspace/healthai-suite")
from pathlib import Path
import torch, json, time, numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.metrics import roc_auc_score, f1_score
from PIL import Image
from core.sql.utils.imaging_service import build_master, split_master
from core.commons.config import PROJECT_ROOT

RAW = PROJECT_ROOT / "core/data/raw/imaging/nih"
PROCESSED = PROJECT_ROOT / "core/data/processed/imaging"
ARTIFACTS = PROJECT_ROOT / "core/sql/ml_artifacts/imaging/nih_multilabel"
PROCESSED.mkdir(parents=True, exist_ok=True)
ARTIFACTS.mkdir(parents=True, exist_ok=True)

master_csv = PROCESSED / "nih_master.csv"
split_csv = PROCESSED / "nih_master_split.csv"
if not split_csv.exists():
    print("Building master CSV...")
    build_master(RAW, master_csv)
    split_master(master_csv, split_csv)

df = pd.read_csv(split_csv)
df["path"] = df["path"].str.replace(
    "/Users/deepikavelusamy/Documents/Test/healthcare", "/workspace/healthai-suite"
)

# ── Build binary label columns from pipe-separated "Finding Labels" ───
ALL_LABELS = sorted([
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema",
    "Effusion", "Emphysema", "Fibrosis", "Hernia",
    "Infiltration", "Mass", "No Finding", "Nodule",
    "Pleural_Thickening", "Pneumonia", "Pneumothorax",
])
for label in ALL_LABELS:
    df[label] = df["Finding Labels"].apply(
        lambda x, lb=label: 1.0 if lb in str(x).split("|") else 0.0
    )

label_map = ALL_LABELS
print("Labels:", len(label_map))
print("Total images:", len(df))

# ── compute pos_weight: num_negative / num_positive per label ─────────
def compute_pos_weight(dataframe, label_cols):
    weights = []
    for col in label_cols:
        n_pos = dataframe[col].sum()
        n_neg = len(dataframe) - n_pos
        weights.append(n_neg / max(n_pos, 1))
    return torch.tensor(weights, dtype=torch.float32)

pos_weight = compute_pos_weight(df, label_map)
print("pos_weight:", pos_weight)

# ── Dataset ───────────────────────────────────────────────────────────
class NIHChestDataset(Dataset):
    def __init__(self, dataframe, label_cols, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.label_cols = label_cols
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        labels = torch.tensor(row[self.label_cols].values.astype(np.float32))
        try:
            img = Image.open(row["path"]).convert("RGB")
            if self.transform:
                img = self.transform(img)
        except Exception:
            img = torch.zeros(3, 224, 224)
        return img, labels

train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

train_ds = NIHChestDataset(df[df["split"] == "train"], label_map, train_tf)
val_ds = NIHChestDataset(df[df["split"] == "val"], label_map, val_tf)
test_ds = NIHChestDataset(df[df["split"] == "test"], label_map, val_tf)

train_dl = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=4, pin_memory=True)
val_dl = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
test_dl = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

print("Batches: train=%d val=%d test=%d" % (len(train_dl), len(val_dl), len(test_dl)))

# ── Model ─────────────────────────────────────────────────────────────
def build_model(num_classes):
    model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
    model.classifier = torch.nn.Linear(model.classifier.in_features, num_classes)
    return model

device = torch.device("cuda")
print("Device:", torch.cuda.get_device_name())

model = build_model(num_classes=len(label_map)).to(device)
criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ── Training ──────────────────────────────────────────────────────────
for epoch in range(5):
    model.train()
    rloss, t0 = 0.0, time.time()
    for i, (imgs, labels) in enumerate(train_dl):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(imgs), labels)
        loss.backward()
        optimizer.step()
        rloss += loss.item()
        if (i + 1) % 200 == 0:
            print("  E%d batch %d/%d loss=%.4f" % (epoch + 1, i + 1, len(train_dl), rloss / (i + 1)))
    print("Epoch %d/5 loss=%.4f time=%.0fs" % (epoch + 1, rloss / len(train_dl), time.time() - t0))
    model.eval()
    vloss = 0.0
    with torch.no_grad():
        for imgs, labels in val_dl:
            vloss += criterion(model(imgs.to(device)), labels.to(device)).item()
    print("  val_loss=%.4f" % (vloss / len(val_dl)))

# ── Evaluation ────────────────────────────────────────────────────────
print("Evaluating test set...")
model.eval()
preds, lbls = [], []
with torch.no_grad():
    for imgs, labels in test_dl:
        preds.append(torch.sigmoid(model(imgs.to(device))).cpu().numpy())
        lbls.append(labels.numpy())
preds = np.vstack(preds)
lbls = np.vstack(lbls)

metrics = {}
for i, l in enumerate(label_map):
    try:
        auc = roc_auc_score(lbls[:, i], preds[:, i])
    except Exception:
        auc = 0.0
    f1 = f1_score(lbls[:, i], (preds[:, i] > 0.5).astype(int), zero_division=0)
    metrics[l] = {"auc": round(auc, 4), "f1": round(f1, 4)}
    print("  %s: AUC=%.4f F1=%.4f" % (l, auc, f1))

mean_auc = np.mean([v["auc"] for v in metrics.values()])
print("Mean AUC: %.4f" % mean_auc)

# ── Save artifacts ────────────────────────────────────────────────────
torch.save(model.state_dict(), ARTIFACTS / "weights.pt")
with open(ARTIFACTS / "label_map.json", "w") as f:
    json.dump(label_map, f)
with open(ARTIFACTS / "metrics.json", "w") as f:
    json.dump({"per_class": metrics, "mean_auc": round(mean_auc, 4)}, f, indent=2)
print("Done! Artifacts saved to", ARTIFACTS)
