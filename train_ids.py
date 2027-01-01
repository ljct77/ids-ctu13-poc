import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

TRAIN_PATH = "./dataset/train.binetflow"
TEST_PATH = "./dataset/test.binetflow"
MODEL_PATH = "ids_rf_model.joblib"

FEATURE_COLS = [
    "Dur",
    "Proto",
    "State",
    "sTos",
    "dTos",
    "TotPkts",
    "TotBytes",
    "SrcBytes",
    "PktRate",
    "ByteRate",
    "AvgPktLen",
    "DirRatio",
]
CATEGORICAL_COLS = ["Proto", "State"]


def build_labels(df):
    return df["Label"].str.contains("Botnet|C&C", case=False, na=False).astype(int)


def fit_encoders(df):
    encoders = {}
    for col in CATEGORICAL_COLS:
        enc = LabelEncoder()
        enc.fit(df[col].fillna("unknown").astype(str))
        encoders[col] = enc
    return encoders


def transform(df, encoders):
    df["PktRate"] = df["TotPkts"] / df["Dur"].replace(0, 1)
    df["ByteRate"] = df["TotBytes"] / df["Dur"].replace(0, 1)
    df["AvgPktLen"] = df["TotBytes"] / df["TotPkts"].replace(0, 1)
    df["DirRatio"] = df["SrcBytes"] / df["TotBytes"].replace(0, 1)
    X = df[FEATURE_COLS].copy()

    # Categorical columns: map via training encoders; unseen -> -1
    for col in CATEGORICAL_COLS:
        enc = encoders[col]
        mapping = {v: i for i, v in enumerate(enc.classes_)}
        X[col] = (
            df[col].fillna("unknown").astype(str).map(mapping).fillna(-1).astype(int)
        )

    # Remaining columns: coerce to numeric (handles hex strings like '0x0303')
    for col in FEATURE_COLS:
        if col not in CATEGORICAL_COLS:
            X[col] = pd.to_numeric(X[col], errors="coerce")

    return X.fillna(0)


def main():
    print("[*] Loading train...", flush=True)
    train_df = pd.read_csv(TRAIN_PATH, low_memory=False)
    print(f"[*] Train loaded: {len(train_df)}", flush=True)

    y_train = build_labels(train_df)
    print(f"[*] Train botnet rows: {int(y_train.sum())}", flush=True)

    print("[*] Fitting encoders...", flush=True)
    encoders = fit_encoders(train_df)

    print("[*] Transforming train...", flush=True)
    X_train = transform(train_df, encoders)
    print(f"[*] Train transformed: {X_train.shape}", flush=True)

    print("[*] Loading test...", flush=True)
    test_df = pd.read_csv(TEST_PATH, low_memory=False)
    print(f"[*] Test loaded: {len(test_df)}", flush=True)

    y_test = build_labels(test_df)
    print(f"[*] Test botnet rows: {int(y_test.sum())}", flush=True)

    print("[*] Transforming test...", flush=True)
    X_test = transform(test_df, encoders)
    print(f"[*] Test transformed: {X_test.shape}", flush=True)

    print(f"[*] Train: {len(X_train)} rows, botnet={int(y_train.sum())}", flush=True)
    print(f"[*] Test : {len(X_test)} rows, botnet={int(y_test.sum())}", flush=True)

    if y_test.sum() == 0:
        raise SystemExit("[!] Test set has no botnet rows — adjust split ratio")

    clf = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
        verbose=2,
    )

    print("[*] Starting Random Forest training (100 trees)...", flush=True)
    clf.fit(X_train, y_train)
    print("[*] Training complete.", flush=True)

    print("[*] Predicting...", flush=True)
    pred = clf.predict(X_test)
    proba = clf.predict_proba(X_test)[:, 1]

    print("\n[*] Classification report:")
    print(classification_report(y_test, pred, digits=4))

    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    print(f"TPR/Recall: {tpr:.4f}")
    print(f"FPR: {fpr:.4f}")
    print(f"ROC AUC: {roc_auc_score(y_test, proba):.4f}")

    print("\n[*] Feature importances:")
    for col, imp in sorted(
        zip(FEATURE_COLS, clf.feature_importances_), key=lambda x: -x[1]
    ):
        print(f"  {col:12s} {imp:.4f}")

    joblib.dump(
        {"model": clf, "feature_cols": FEATURE_COLS, "encoders": encoders},
        MODEL_PATH,
    )
    print(f"\n[*] Saved {MODEL_PATH}", flush=True)


if __name__ == "__main__":
    main()
