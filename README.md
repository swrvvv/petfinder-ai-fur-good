# 🐾 petfinder.my.ai

**Live Demo:** [https://petfinder-ai-fur-good-n2dywr2mwaa8y4g2q5c4cz.streamlit.app/](https://petfinder-ai-fur-good-n2dywr2mwaa8y4g2q5c4cz.streamlit.app/)

An AI-powered triage, micro-sponsorship, and rescuer-support platform built on all **14,993 listings** from the PetFinder.my Adoption Prediction dataset. Designed for nationwide reach across Malaysia—connecting **5,595+ rescuers** and **23,600+ animals** with donors, adopters, and zero-overhead automation.

---

## 🎯 Verified Pain Points & Data Discoveries (14,993 Listings)

Every feature in **petfinder.my.ai** maps directly to a verified pattern in the full `train.csv` dataset:

| Pain Point | Verified Metric (14,993 Rows) | How We Solve It |
| :--- | :--- | :--- |
| **No-Photo & 1-Photo Penalty** | **62.5%** of 0-photo pets wait 100+ days vs. **32.8%** (1 photo) and **22.9%** (4+ photos). **22.8%** of all listings (3,416) have 0–1 photos. | **Tab 2:** Automated **Low-Photo Auto-Nudge** email preview encouraging rescuers to reply with 2–3 daylight photos. |
| **The Hidden Litter Crisis** | Group listings (`2+` pets) are **22.9%** of posts but hold **51.1%** of all animals (`12,065` pets). Groups of `5+` wait 100+ days **38%** of the time vs. **27%** for solo pets. | **Tab 1:** Top-of-page Litter Alert framing a single **RM 60–90 Litter Care Bundle**. |
| **Teen & Adult Long-Stay Spike** | **0–3 mo:** 18.5% wait 100+ days · **4–12 mo:** 38.1% · **1–3 yr:** **42.8%** · **3+ yr:** 34.0%. | **Tab 1:** **Age Group Filter** + **Give Them a Good Day (RM 40 Day Out)** supervised outing sponsorship for pets `12+ mo`. |
| **Overloaded Rescuer Burnout** | The top **10% of rescuers** (559 of 5,595) post **54.2%** of all listings. | **Tab 2:** **AI Helper for Rescuers** (Gemini Flash-Lite) turns rough notes + photos into polished fundraising copy. |
| **Weak Pet Stories** | Short descriptions (`<100` chars) wait 100+ days **32.4%** of the time vs. **24.0%** for detailed stories (`600+` chars) (**-8.4 pp**). | **Tab 2:** Automatic story expansion pushing rushed intake notes into the lowest-risk bucket. |
| **Donor Trust & AI Overhead** | Over **75%** of listings have **RM 0** adoption fees—rescuers carry costs out of pocket. | **Tab 3:** Duplicate-photo verification (`src/trust_safety.py`) + **~$3.50/month per 1,000 active users** operating cost. |

> **Methodological Check (Age Confounding):** Raw correlations initially made sterilized pets look higher-risk (`41.5%` vs. `21.1%` long-stay) simply because unsterilized listings skew heavily toward fast-moving `0–3 mo` puppies and kittens. Accounting for age confounding keeps the prioritization honest. *(We also analyzed mixed-breed dogs: `34.2%` long-stay vs. `17.5%` for other breeds across 8,132 dogs.)*

---

## ✨ App Features (3 Plain-English Tabs)

### 1. Donor Triage & Micro-Sponsorship
* **Age Group & Species Filters:** Instantly browse `All Ages`, `Adults & Seniors (12+ mo — Day Out)`, or `Puppies & Kittens (<12 mo)` across a balanced 50-pet demo sample.
* **Adopt Today (Primary Action):** Direct inquiry button right at the top of every pet card.
* **Adoption-Ready Bundle (RM 120):** Dynamically appears for unvaccinated or unsterilized pets so adopters face zero upfront vet bills.
* **Give Them a Good Day (RM 40 Day Out):** Available for pets aged `12+ months` to sponsor a 4–6 hour supervised outing, treats, transport, and fresh photos.
* **Monthly Recurring & One-Time Vouchers:** Covers 30-Day Nutrition (`RM 25/mo`), Foster Capacity (`RM 50/mo`), and Complete Care (`RM 90/mo`).

### 2. AI Helper for Rescuers
* Upload a pet photo and rough intake notes to get instant lighting/framing feedback and a ready-to-post fundraising story.
* Includes the **Low-Photo Auto-Nudge Email (Preview)** triggered for listings with `0–1` photos.

### 3. Impact & Unit Economics
* Transparent breakdown of cloud + AI costs (**~$3.50/month per 1,000 active users** via CPU screening and cached results) plus duplicate-photo trust & safety checks.

---

## 🌍 Real-World Reach
**PetFinder.my** operates nationwide across Malaysia—roughly the **land area of New Mexico** (~127,700 sq mi) with the **population density of California** (~34 million people). The architecture is fully country-agnostic and plugs directly into any national shelter portal.

---

## 🚀 Run Locally
Run `git clone [https://github.com/Swrvyyy/petfinder-ai-fur-good.git](https://github.com/Swrvyyy/petfinder-ai-fur-good.git)`, then `cd petfinder-ai-fur-good`, `pip install -r requirements.txt`, and `streamlit run app/demo.py`.

---

## Reproducibility & Methodology

* **Validation & Modeling:** Leak-free `GroupKFold` cross-validation grouped by `RescuerID` using LightGBM on the full 14,993-row Kaggle PetFinder.my Adoption Prediction `train.csv` dataset (no scraping of live `PetFinder.my` endpoints).
* **Multimodal AI Layer:** Uses Gemini Flash-Lite for photo-quality auditing and intake-note expansion into fundraising copy, with caching and CPU-first screening to keep operating costs around **~$3.50/month per 1,000 active users**.
* **Data Security:** Full raw Competition Data (`train.csv`, `test.csv`, and full image archives) is **excluded** from this public repository in accordance with Section B.4(b) of the competition rules; only code, model scripts, and a small demo sample (`app/sample_data/pets_sample.csv`) are included.

---

## License

* **Source Code (ML pipeline & Streamlit app):** Licensed under the [MIT License](LICENSE).
* **Written Documentation & Writeup:** Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
