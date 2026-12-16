import pandas as pd
from pathlib import Path

data_dir = Path("data/adoption")
train_path = data_dir / "train" / "train.csv"
if not train_path.exists():
    train_path = data_dir / "train.csv"

if not train_path.exists():
    print("Could not find train.csv! Files currently in data/adoption:")
    for p in sorted(data_dir.rglob("*.csv")):
        print(" -", p)
    raise SystemExit(1)

df = pd.read_csv(train_path)
print(f"Shape: {df.shape}")
print("\nColumns:", list(df.columns))

print("\n--- AdoptionSpeed Distribution (0=Same Day ... 4=No Adoption >100d) ---")
print(df["AdoptionSpeed"].value_counts(normalize=True).sort_index().round(4) * 100)

print("\n--- Health Status (1=Healthy, 2=Minor Injury, 3=Serious Injury) ---")
print(df["Health"].value_counts(dropna=False))

print("\n--- Sterilized / Vaccinated / Dewormed (1=Yes, 2=No, 3=Not Sure) ---")
for col in ["Vaccinated", "Dewormed", "Sterilized"]:
    print(f"\n{col}:\n", df[col].value_counts())

print("\n--- Fee Summary ---")
print(df["Fee"].describe())
