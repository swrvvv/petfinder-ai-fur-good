# 🐾 PetFinder.my AI Fur Good — Smart Rescue Sponsorship Engine

An ML-backed digital fundraising and rescue sponsorship system built for the **PetFinder.my – AI Fur Good** hackathon.

## Overview
Nearly 28% of pets in historical PetFinder.my listings remain unadopted past 100 days, and over two-thirds enter listings unsterilized or unvaccinated while over 75% carry zero adoption fees. **Smart Rescue Sponsorship Engine** bridges this funding gap by pairing predictive risk modeling with automated, itemized micro-sponsorship tiers.

## Key Components
- **Leak-Free Long-Stay & Care-Gap Scorer (`src/train_multimodal_v2.py`):** 5-fold `StratifiedGroupKFold` (grouped by `RescuerID`, `0.7591` OOF ROC-AUC) trained on tabular pet attributes, NLP sentiment metadata, and Vision API image properties to flag high-need animals.
- **Interactive Sponsor & Rescuer Demo (`app/demo.py`):** Streamlit application allowing donors to sponsor localized Malaysian Ringgit (`RM`) medical/care bundles and helping rescuers audit listing completeness.
- **Low-Cost Unit Economics:** Designed for CPU tabular inference + cached Gemini Flash generation at **~$3.50/month per 1,000 active users**.
