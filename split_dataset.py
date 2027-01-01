import pandas as pd

SRC = "./dataset/capture20110810.binetflow"
TRAIN = "./dataset/train.binetflow"
TEST = "./dataset/test.binetflow"

df = pd.read_csv(SRC, low_memory=False)
df["StartTime"] = pd.to_datetime(df["StartTime"], errors="coerce")
df = df.sort_values("StartTime").reset_index(drop=True)

# Try 80/20 first; if test has no botnet, shift split
for ratio in [0.8, 0.7, 0.75, 0.85]:
    split = int(len(df) * ratio)
    train, test = df.iloc[:split], df.iloc[split:]
    test_bot = test["Label"].str.contains("Botnet|C&C", case=False, na=False).sum()
    train_bot = train["Label"].str.contains("Botnet|C&C", case=False, na=False).sum()
    print(
        f"ratio={ratio}: train={len(train)} (botnet={train_bot}), test={len(test)} (botnet={test_bot})"
    )
    if test_bot > 0 and train_bot > 0:
        break
else:
    # Fallback: use filtered dataset with guaranteed botnet rows
    df = pd.read_csv("./dataset/scenario1_filtered.binetflow", low_memory=False)
    df["StartTime"] = pd.to_datetime(df["StartTime"], errors="coerce")
    df = df.sort_values("StartTime").reset_index(drop=True)
    split = int(len(df) * 0.8)
    train, test = df.iloc[:split], df.iloc[split:]
    print(f"[fallback] train={len(train)}, test={len(test)}")

train.to_csv(TRAIN, index=False)
test.to_csv(TEST, index=False)
print("Saved train/test")
