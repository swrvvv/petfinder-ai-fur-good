import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, log_loss
import lightgbm as lgb

data_dir = Path("data/adoption")
train_path = data_dir / "train" / "train.csv"
if not train_path.exists():
    train_path = data_dir / "train.csv"

df = pd.read_csv(train_path)
df["is_long_stay"] = (df["AdoptionSpeed"] == 4).astype(int)

# Tabular & care-gap features
df["unvaccinated"] = (df["Vaccinated"] == 2).astype(int)
df["unsterilized"] = (df["Sterilized"] == 2).astype(int)
df["undewormed"] = (df["Dewormed"] == 2).astype(int)
df["care_gap_count"] = df["unvaccinated"] + df["unsterilized"] + df["undewormed"]
df["has_injury"] = (df["Health"] > 1).astype(int)
df["desc_len"] = df["Description"].fillna("").str.len()
df["desc_words"] = df["Description"].fillna("").str.split().str.len()
df["has_name"] = (~df["Name"].fillna("").str.strip().isin(["", "No Name", "Unnamed"])).astype(int)

# Sentiment JSON features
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

# Vision Metadata JSON features (primary photo -1.json)
meta_dir = data_dir / "train_metadata"
top_label_score, dom_color_frac, dom_pixel_frac, crop_conf, crop_imp = [], [], [], [], []
for pet_id in df["PetID"]:
    m_file = meta_dir / f"{pet_id}-1.json"
    if m_file.exists():
        with open(m_file, "r", encoding="utf-8") as f:
            m_data = json.load(f)
        labels = m_data.get("labelAnnotations", [])
        top_label_score.append(labels[0]["score"] if labels else np.nan)
        colors = m_data.get("imagePropertiesAnnotation", {}).get("dominantColors", {}).get("colors", [])
        dom_color_frac.append(colors[0]["score"] if colors else np.nan)
        dom_pixel_frac.append(colors[0]["pixelFraction"] if colors else np.nan)
        crops = m_data.get("cropHintsAnnotation", {}).get("cropHints", [])
        crop_conf.append(crops[0].get("confidence", np.nan) if crops else np.nan)
        crop_imp.append(crops[0].get("importanceFraction", np.nan) if crops else np.nan)
    else:
        top_label_score.append(np.nan)
        dom_color_frac.append(np.nan)
        dom_pixel_frac.append(np.nan)
        crop_conf.append(np.nan)
        crop_imp.append(np.nan)

df["top_label_score"] = top_label_score
df["dom_color_frac"] = dom_color_frac
df["dom_pixel_frac"] = dom_pixel_frac
df["crop_conf"] = crop_conf
df["crop_imp"] = crop_imp

features = [
    "Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
    "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health",
    "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt",
    "care_gap_count", "has_injury", "desc_len", "desc_words", "has_name",
    "sentiment_score", "sentiment_mag",
    "top_label_score", "dom_color_frac", "dom_pixel_frac", "crop_conf", "crop_imp"
]

X = df[features]
y = df["is_long_stay"]
groups = df["RescuerID"]

sgkf = StratifiedGroupKFold(n_splits=5)
oof_preds = np.zeros(len(df))
models = []

for fold, (tr_idx, val_idx) in enumerate(sgkf.split(X, y, groups)):
    model = lgb.LGBMClassifier(
        n_estimators=600,
        learning_rate=0.03,
        num_leaves=31,
        colsample_bytree=0.8,
        subsample=0.8,
        random_state=42 + fold,
        verbose=-1
    )
    model.fit(
        X.iloc[tr_idx], y.iloc[tr_idx],
        eval_set=[(X.iloc[val_idx], y.iloc[val_idx])],
        callbacks=[lgb.early_stopping(50, verbose=False)]
    )
    oof_preds[val_idx] = model.predict_proba(X.iloc[val_idx])[:, 1]
    models.append(model)

auc = roc_auc_score(y, oof_preds)
ll = log_loss(y, oof_preds)
print(f"5-Fold Leak-Free GroupKFold OOF ROC-AUC: {auc:.4f} | LogLoss: {ll:.4f}")

Path("models").mkdir(exist_ok=True)
joblib.dump({"models": models, "features": features}, "models/long_stay_lgbm.pkl")
print("Saved trained 5-fold ensemble to models/long_stay_lgbm.pkl")
