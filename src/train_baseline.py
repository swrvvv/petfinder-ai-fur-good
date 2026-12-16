import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, log_loss
import lightgbm as lgb

data_dir = Path("data/adoption")
train_path = data_dir / "train" / "train.csv"
if not train_path.exists():
    train_path = data_dir / "train.csv"

df = pd.read_csv(train_path)

# Target: Long-stay risk (AdoptionSpeed == 4: unadopted >100 days)
df["is_long_stay"] = (df["AdoptionSpeed"] == 4).astype(int)

# Feature engineering: Care deficit & listing completeness
df["unvaccinated"] = (df["Vaccinated"] == 2).astype(int)
df["unsterilized"] = (df["Sterilized"] == 2).astype(int)
df["undewormed"] = (df["Dewormed"] == 2).astype(int)
df["care_gap_count"] = df["unvaccinated"] + df["unsterilized"] + df["undewormed"]
df["has_injury"] = (df["Health"] > 1).astype(int)
df["desc_len"] = df["Description"].fillna("").str.len()
df["desc_words"] = df["Description"].fillna("").str.split().str.len()
df["has_name"] = (~df["Name"].fillna("").str.strip().isin(["", "No Name", "Unnamed"])).astype(int)

# Parse Google NLP sentiment JSONs if present
sent_dir = data_dir / "train_sentiment"
sent_scores, sent_mags = [], []
for pet_id in df["PetID"]:
    s_file = sent_dir / f"{pet_id}.json"
    if s_file.exists():
        with open(s_file, "r", encoding="utf-8") as f:
            s_data = json.load(f)
        doc_s = s_data.get("documentSentiment", {})
        sent_scores.append(doc_s.get("score", 0.0))
        sent_mags.append(doc_s.get("magnitude", 0.0))
    else:
        sent_scores.append(np.nan)
        sent_mags.append(np.nan)

df["sentiment_score"] = sent_scores
df["sentiment_mag"] = sent_mags

# Rescuer historical listing volume (high-volume shelters vs individual rescuers)
rescuer_counts = df["RescuerID"].value_counts()
df["rescuer_listing_count"] = df["RescuerID"].map(rescuer_counts)

features = [
    "Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
    "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health",
    "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt",
    "care_gap_count", "has_injury", "desc_len", "desc_words", "has_name",
    "sentiment_score", "sentiment_mag", "rescuer_listing_count"
]

X = df[features]
y = df["is_long_stay"]

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(df))
importances = np.zeros(len(features))

for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
    model = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=31,
        subsample_for_bin=50000,
        random_state=42 + fold,
        verbose=-1
    )
    model.fit(
        X.iloc[tr_idx], y.iloc[tr_idx],
        eval_set=[(X.iloc[val_idx], y.iloc[val_idx])],
        callbacks=[lgb.early_stopping(50, verbose=False)]
    )
    oof_preds[val_idx] = model.predict_proba(X.iloc[val_idx])[:, 1]
    importances += model.feature_importances_ / 5

auc = roc_auc_score(y, oof_preds)
ll = log_loss(y, oof_preds)
print(f"5-Fold OOF ROC-AUC (Long-Stay >100d Risk): {auc:.4f} | LogLoss: {ll:.4f}")

imp_df = pd.DataFrame({"feature": features, "importance": importances}).sort_values("importance", ascending=False)
print("\nTop 12 Drivers of Long-Stay Shelter Risk:")
print(imp_df.head(12).to_string(index=False))
