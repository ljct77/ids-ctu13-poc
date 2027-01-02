# ML IDS — Behavioral Network Flow Detection (CTU-13 PoC)

A basic behavioral Intrusion Detection System (IDS) using traditional machine learning
(Random Forest) on network flow records from CTU-13.

**Scope:** feasibility PoC. It demonstrates feature engineering, class-imbalance handling,
shortcut detection, and cross-capture validation — not a production detector.

---

## What it does

```text
flow records (.binetflow)
  → parse flow features (Dur, Proto, State, TotPkts, TotBytes, SrcBytes, ...)
  → derive behavioral rates/ratios (PktRate, ByteRate, AvgPktLen, DirRatio)
  → binary label: Botnet/C&C = 1, benign = 0
  → chronological train/test split
  → Random Forest (class_weight="balanced")
  → evaluate precision / recall / F1 / FPR / ROC AUC
```

## Dataset

**Not included in this repository.** Download from the official CTU-13 source:

<https://www.stratosphereips.org/datasets-ctu13>

| File | Scenario | Purpose |
|---|---|---|
| `capture20110810.binetflow` | CTU-13 Scenario 1 (Neris, 2011-08-10) | Training + in-split test |
| `capture20110817.binetflow` | different Neris capture (2011-08-17) | unseen-sample cross-capture test |

Place them as:

```text
dataset/capture20110810.binetflow
dataset_other/capture20110817.binetflow
```

Format: Argus bidirectional flow records (`.binetflow`, CSV-like text) with
columns `StartTime`, `Dur`, `Proto`, `SrcAddr`, `Sport`, `Dir`, `DstAddr`, `Dport`,
`State`, `sTos`, `dTos`, `TotPkts`, `TotBytes`, `SrcBytes`, `Label`. Malicious
flows match `Botnet|C&C` in `Label`.

## Features

12 behavioral features after removing port columns (`Sport`, `Dport`) and adding
derived rate/ratio features:

| Feature | Type |
|---|---|
| `Dur`, `TotPkts`, `TotBytes`, `SrcBytes` | raw flow stats |
| `Proto`, `State` | categorical (LabelEncoder, fit on train only) |
| `sTos`, `dTos` | raw TOS fields |
| `PktRate` = `TotPkts / Dur` | derived |
| `ByteRate` = `TotBytes / Dur` | derived |
| `AvgPktLen` = `TotBytes / TotPkts` | derived |
| `DirRatio` = `SrcBytes / TotBytes` | derived |

No IP addresses are used as features (`SrcAddr`/`DstAddr` excluded to avoid
memorization/leakage). No `Label` substrings are used as features.

## Results

### A. With port features (shortcut)

Including `Sport` and `Dport` produced near-perfect metrics:

| Metric | Value |
|---|---|
| Class 1 precision | 0.9884 |
| Class 1 recall | 0.9833 |
| Class 1 F1 | 0.9858 |
| FPR | 0.0002 |
| ROC AUC | 0.9996 |

Feature importance: `Sport` **0.5516**, `Dport` **0.1484** — ~70% of the decision.
The model was learning the infected host's port profile, a dataset-specific
shortcut rather than traffic behavior.

### B. Behavioral features only (no `Sport`/`Dport`)

Removing ports and adding derived rate/ratio features:

| Metric | Value |
|---|---|
| Class 1 precision | 0.7770 |
| Class 1 recall | 0.7951 |
| Class 1 F1 | 0.7860 |
| FPR | 0.0042 |
| ROC AUC | 0.9776 |

Feature importances spread across behavior: `SrcBytes` 0.16, `ByteRate` 0.15,
`PktRate` 0.14, `TotPkts` 0.13, `Dur` 0.11, `TotBytes` 0.09, `DirRatio` 0.09,
`AvgPktLen` 0.08.

### C. Cross-capture test (unseen sample)

The Result B model evaluated on `capture20110817.binetflow` (different capture,
same Neris family, different day/host):

| Metric | Value |
|---|---|
| Class 1 precision | 0.7889 |
| Class 1 recall | 0.3485 |
| Class 1 F1 | 0.4835 |
| FPR | 0.0091 |
| ROC AUC | 0.8522 |

Threshold sweep (τ = 0.2–0.7):

| τ | precision | recall | FPR |
|---|---|---|---|
| 0.2 | 0.7182 | 0.4687 | 0.0179 |
| 0.3 | 0.7477 | 0.4200 | 0.0138 |
| 0.4 | 0.7709 | 0.3796 | 0.0110 |
| **0.5** | **0.7889** | **0.3485** | **0.0091** |
| 0.6 | 0.8021 | 0.3171 | 0.0076 |
| 0.7 | 0.8157 | 0.2882 | 0.0063 |

No threshold yields high recall at acceptable FPR — the gap is a generalization
limitation, not a tuning issue.

## Repository layout

```text
.
├── split_dataset.py     # chronological train/test split of Scenario 1
├── train_ids.py         # train Random Forest, evaluate, save model
├── test_ids.py          # inference on unseen capture + threshold sweep
├── requirements.txt
├── .gitignore
├── README.md
├── dataset/             # CTU-13 Scenario 1 (not committed)
└── dataset_other/       # unseen capture (not committed)
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`requirements.txt`:

```text
pandas>=2.0
scikit-learn>=1.3
joblib>=1.3
```

## Run

```bash
# 1. Chronological 80/20 split of Scenario 1
python split_dataset.py

# 2. Train + evaluate + save ids_rf_model.joblib
python train_ids.py

# 3. Inference on the unseen capture + threshold sweep
python test_ids.py
```

## Design notes

- **Class imbalance**: `class_weight="balanced"`; class-1 recall/precision reported
  per class, not overall accuracy.
- **Chronological split** (`sort_values("StartTime")`, 80/20) rather than random
  split, to avoid temporal leakage.
- **Encoders fit on training only**; unseen categories in test are mapped to `-1`.
- **Numeric coercion**: `pd.to_numeric(..., errors="coerce")` for non-categorical
  features (e.g. hex `0x0303` in TOS fields), then `fillna(0)`.
- **No IP features** — `SrcAddr`/`DstAddr` excluded from the model to prevent
  memorization.
- **Threshold**: kept at 0.5. Lowering it raises recall but also raises FPR and
  alert noise; in a SOC context where alert fatigue is a concern, precision/FPR was
  prioritised. The sweep table documents the trade-off.

## Limitations

- **PoC only** — no real-time ingestion, drift monitoring, or automated response.
- **CTU-13 is 2011 lab data** — one botnet family (Neris), limited background
  diversity; results do not represent modern traffic.
- **Port shortcut** — with `Sport`/`Dport`, F1 0.986 is misleading; the behavioral
  model's in-split F1 is 0.786.
- **Cross-capture recall 0.349 at τ=0.5** — below common sector targets
  (critical infrastructure ≥90%, military ≥98%). Improvement requires multi-capture
  training and/or host-level features, not threshold tuning.
- **IDS only** — detection, not prevention. Blocking/enforcement belongs to an IPS
  or firewall action triggered by the alert.

## Next steps

- Multi-capture training (capture-level split: train on N scenarios, hold out others).
- Host-level aggregate features (flows per source IP per time window, unique dst
  ports, DNS volume).
- Drift detection and retraining policy.