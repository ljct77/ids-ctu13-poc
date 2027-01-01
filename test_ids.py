import pandas as pd
import joblib
import json

from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from train_ids import build_labels, transform

MODEL_PATH = "ids_rf_model.joblib"
TEST_PATH = "./dataset_other/capture20110817.binetflow"

artifact = joblib.load(MODEL_PATH)
model = artifact["model"]
encoders = artifact["encoders"]
print("[*] Model loaded. Features:", artifact["feature_cols"])

df = pd.read_csv(TEST_PATH, low_memory=False)
print(f"[*] Loaded {len(df)} rows")

y = build_labels(df)
X = transform(df, encoders)

proba = model.predict_proba(X)[:, 1]
pred = (proba >= 0.5).astype(int)

print("\n[*] Threshold sweep:")
for tau in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
    p = (proba >= tau).astype(int)
    tp = ((p == 1) & (y == 1)).sum()
    fp = ((p == 1) & (y == 0)).sum()
    fn = ((p == 0) & (y == 1)).sum()
    tn = ((p == 0) & (y == 0)).sum()
    prec = tp / (tp + fp) if (tp + fp) else 0
    rec = tp / (tp + fn) if (tp + fn) else 0
    fpr = fp / (fp + tn) if (fp + tn) else 0
    print(f"  tau={tau:.1f}  precision={prec:.4f}  recall={rec:.4f}  FPR={fpr:.4f}")

print(f"\n[*] Botnet rows: {int(y.sum())}")
print(f"[*] Flagged (pred=1) at tau=0.5: {int(pred.sum())}")

print(f"[*] Botnet rows: {int(y.sum())}")
print(f"[*] Flagged (pred=1): {int(pred.sum())}")

print("\n[*] Classification report:")
print(classification_report(y, pred, digits=4))

tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
fpr = fp / (fp + tn) if (fp + tn) else 0
tpr = tp / (tp + fn) if (tp + fn) else 0
print(f"TPR/Recall: {tpr:.4f}")
print(f"FPR: {fpr:.4f}")
print(f"ROC AUC: {roc_auc_score(y, proba):.4f}")

flag_cols = [
    c
    for c in ("StartTime", "SrcAddr", "DstAddr", "Sport", "Dport", "Label")
    if c in df.columns
]
print("\n[*] Sample flagged flows:")
print(df[pred == 1][flag_cols].head(20).to_string(index=False))

flagged_ips = set(df.loc[pred == 1, "SrcAddr"].astype(str)) | set(
    df.loc[pred == 1, "DstAddr"].astype(str)
)
with open("./flagged_ips.json", "w") as f:
    json.dump(sorted(flagged_ips)[:50], f, indent=2)
print(f"[*] Saved {min(len(flagged_ips), 50)} flagged IPs to ./flagged_ips.json")
