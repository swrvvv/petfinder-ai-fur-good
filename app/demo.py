import os
import sys
from pathlib import Path
from PIL import Image
import joblib
import pandas as pd
import streamlit as st

# Allow importing from project root (src/gemini_copilot.py)
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.gemini_copilot import analyze_pet_listing
from src.trust_safety import check_duplicate_photo, evaluate_vet_milestones

st.set_page_config(
    page_title="petfinder.my.ai",
    page_icon="🐾",
    layout="wide",
)


@st.cache_resource
def load_model_and_data():
    model_path = ROOT / "models" / "long_stay_lgbm.pkl"
    data_path = ROOT / "app" / "sample_data" / "pets_sample.csv"
    model = joblib.load(model_path) if model_path.exists() else None
    df = pd.read_csv(data_path) if data_path.exists() else pd.DataFrame()
    return model, df


def get_gemini_key() -> str:
    """Checks Streamlit Cloud Secrets first, then local environment variable."""
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "")


def build_sponsorship_tiers(row: pd.Series, billing: str):
    """Generates localized Malaysian Ringgit (RM) tiers across medical + foster capacity."""
    if billing == "Monthly Recurring":
        return [
            ("🥣 30-Day Nutrition Bundle", 25, "Covers a full month of kibble & wet food so foster parents don't pay out of pocket."),
            ("🏡 Foster Capacity Sponsor", 50, "Subsidizes 30 days of safe boarding/foster care, freeing space to rescue the next stray."),
            ("🛡️ Complete Care Champion", 90, "Funds ongoing nutrition, parasite prevention, and periodic vet checkups until adoption."),
        ]
    tiers = []
    if row.get("Sterilized", 1) == 2:
        tiers.append(("🩺 Spay / Neuter Voucher", 120, "Direct vet clinic voucher to sterilize this pet and cut long-stay risk."))
    if row.get("Vaccinated", 1) == 2:
        tiers.append(("💉 Core Vaccine Booster", 45, "Covers core vaccinations so the pet is shelter-safe and ready for adopters."))
    if row.get("Dewormed", 1) == 2:
        tiers.append(("💊 Deworming & Tick Treatment", 25, "Basic parasite care required before most families adopt."))
    if not tiers:
        tiers.append(("📸 Listing & Photo Boost", 30, "Supports professional photo reshoot + featured placement for faster adoption."))
    tiers.append(("🏡 30-Day Foster Relief Pack", 80, "One-time food & litter relief pack to prevent rescuer burnout."))
    return tiers


model, df = load_model_and_data()

from src.payments import create_sponsorship_checkout, get_payment_mode
if 'pledges' not in st.session_state:
    st.session_state['pledges'] = []
if 'last_receipt' not in st.session_state:
    st.session_state['last_receipt'] = None

st.markdown(
    """
    <div style="display:flex; align-items:center; gap:14px; margin-bottom:4px;">
      <div style="
        background: linear-gradient(135deg, #FF6B6B 0%, #FFB347 100%);
        width:52px; height:52px; border-radius:14px;
        display:flex; align-items:center; justify-content:center;
        font-size:28px; box-shadow: 0 4px 14px rgba(255,107,107,0.35);
      ">🐾</div>
      <div>
        <div style="
          font-size:2.1rem; font-weight:800; line-height:1.1; letter-spacing:-0.02em;
          background: linear-gradient(90deg, #FFFFFF 0%, #FFD6A5 55%, #FF8E53 100%);
          -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        ">petfinder.my.ai</div>
        <div style="font-size:0.95rem; color:#B8C1EC; margin-top:2px;">
          Smart Risk Screening &bull; AI Helper for Better Pet Photos &amp; Stories &bull; Small Monthly Support in RM
        </div>
      </div>
    </div>
    <div style="height:10px;"></div>
    """,
    unsafe_allow_html=True,
)

tab_sponsor, tab_rescuer, tab_economics = st.tabs([
    "💛 Donor Triage & Micro-Sponsorship",
    "📸 AI Helper for Rescuers",
    "📊 Impact & Unit Economics",
])

# -----------------------------------------------------------------------------
# TAB 1: DONOR TRIAGE & MICRO-SPONSORSHIP
# -----------------------------------------------------------------------------
with tab_sponsor:
    st.subheader("High-Risk Pets Needing Immediate Support")
    st.markdown(
        "Over **75% of PetFinder.my listings carry RM 0 fees**. Even if you cannot adopt today, "
        "you can become a **recurring micro-sponsor** or fund urgent medical & 30-day foster capacity bundles."
    )

    st.info(
        "**Why Litters Need Extra Help:** Group listings (2+ pets) make up less than a quarter of all posts, "
        "yet they represent **over half of all animals** (12,065 pets). The bigger the group, the longer they wait — "
        "**38%** of groups of 5+ wait over 100 days, compared to **27%** for solo pets. "
        "Help an entire litter at once with a single **RM 60–90 Litter Care Bundle**."
    )


    c_filter1, c_filter2, c_filter3, c_filter4 = st.columns([1, 1.2, 1.2, 1])
    with c_filter1:
        species_filter = st.selectbox("Species", ["All", "Dog (1)", "Cat (2)"])
    with c_filter2:
        age_filter = st.selectbox(
            "Age Group",
            ["All Ages", "Adults & Seniors (12+ mo — Day Out)", "Puppies & Kittens (<12 mo)"],
        )
    with c_filter3:
        billing_mode = st.radio(
            "Sponsorship Mode",
            ["Monthly Recurring", "One-Time Voucher"],
            horizontal=True,
        )
    with c_filter4:
        min_risk = st.slider("Show pets with at least this wait risk", 0.0, 1.0, 0.30, 0.05)

    # --- Sponsor Cart & Combined Sandbox Checkout ---
    if st.session_state["pledges"] or st.session_state["last_receipt"]:
        pledges = st.session_state["pledges"]
        one_time_total = sum(p["amount_rm"] for p in pledges if not p["billing"].lower().startswith("month"))
        monthly_total = sum(p["amount_rm"] for p in pledges if p["billing"].lower().startswith("month"))
        label_parts = []
        if monthly_total:
            label_parts.append(f"RM {monthly_total}/mo")
        if one_time_total:
            label_parts.append(f"RM {one_time_total} one-time")
        cart_title = f"🛒 Your Sponsorship Cart ({len(pledges)} item{'s' if len(pledges) != 1 else ''})"
        if label_parts:
            cart_title += " — " + " + ".join(label_parts)

        with st.expander(cart_title, expanded=True):
            if st.session_state["last_receipt"]:
                rcpt = st.session_state["last_receipt"]
                st.success(
                    f"**Simulated Checkout Complete — Receipt `{rcpt['receipt_id']}`**  \n"
                    f"Total: **{rcpt['summary']}** ({rcpt['count']} sponsorship item{'s' if rcpt['count'] != 1 else ''})  \n"
                    f"_Mode: {rcpt['mode'].upper()} — set `PAYMENT_PROVIDER=stripe` + `STRIPE_SECRET_KEY` to enable live Stripe/MYR checkout._"
                )
                ic1, ic2, ic3 = st.columns(3)
                ic1.metric("Pets Supported", f"{rcpt.get('unique_pets', 1)}")
                ic2.metric("Est. Nutrition Equivalent", f"~{rcpt.get('nutrition_days', 0)} days", "Based on RM 25 / 30 days")
                v_count = rcpt.get("vet_vouchers", 0)
                if v_count > 0:
                    ic3.metric("Vet-Care Vouchers", f"{v_count}", "Adoption-ready boost")
                else:
                    ic3.metric("Total Impact Value", f"RM {rcpt.get('total_rm', 0)}", "Sandbox pledge")
                if st.button("Start New Sponsorship Cart", key="cart_reset_after_rcpt"):
                    st.session_state["last_receipt"] = None
                    st.rerun()
            else:
                for idx, p in enumerate(pledges):
                    c_item, c_amt, c_rm = st.columns([5, 2, 1])
                    suffix = "/mo" if p["billing"].lower().startswith("month") else " one-time"
                    c_item.markdown(f"**{p['pet']}** — {p['label']}")
                    c_amt.markdown(f"`RM {p['amount_rm']}{suffix}`")
                    if c_rm.button("✕", key=f"rm_cart_{idx}", help="Remove item"):
                        st.session_state["pledges"].pop(idx)
                        st.rerun()

                st.divider()
                summary_str = " + ".join(label_parts) if label_parts else "RM 0"
                b1, b2 = st.columns([2, 1])
                if b1.button(f"Complete Simulated Checkout ({summary_str})", type="primary", use_container_width=True, key="cart_checkout_btn"):
                    res = create_sponsorship_checkout(
                        pet_id="cart",
                        pet_name=f"{len(pledges)} pet(s)",
                        label="Combined Sponsorship Cart",
                        amount_rm=one_time_total + monthly_total,
                        billing="one-time",
                    )
                    unique_pets = len({p["pet"] for p in pledges})
                    nutrition_days = sum(
                        30 for p in pledges if "nutrition" in p["label"].lower()
                    )
                    if nutrition_days == 0 and (one_time_total + monthly_total) > 0:
                        nutrition_days = int(round((one_time_total + monthly_total) * (30 / 25)))
                    vet_vouchers = sum(
                        1 for p in pledges
                        if any(k in p["label"].lower() for k in ("adoption-ready", "steril", "vet", "voucher"))
                    )
                    st.session_state["last_receipt"] = {
                        "receipt_id": res["receipt_id"],
                        "mode": res["mode"],
                        "summary": summary_str,
                        "count": len(pledges),
                        "unique_pets": unique_pets,
                        "nutrition_days": nutrition_days,
                        "vet_vouchers": vet_vouchers,
                        "total_rm": one_time_total + monthly_total,
                    }
                    st.session_state["pledges"] = []
                    st.toast(f"Sandbox receipt {res['receipt_id']} confirmed!")
                    st.rerun()
                if b2.button("Clear Cart", use_container_width=True, key="cart_clear_btn"):
                    st.session_state["pledges"] = []
                    st.rerun()

    if df.empty:
        st.warning("No pets_sample.csv found in app/sample_data/.")
    else:
        view_df = df.copy()
        if age_filter.startswith("Adults"):
            view_df = view_df[view_df["Age"] >= 12]
        elif age_filter.startswith("Puppies"):
            view_df = view_df[view_df["Age"] < 12]
        if species_filter.startswith("Dog"):
            view_df = view_df[view_df["Type"] == 1]
        elif species_filter.startswith("Cat"):
            view_df = view_df[view_df["Type"] == 2]

        # Use precomputed risk if present, otherwise fallback placeholder score
        if "long_stay_risk" not in view_df.columns:
            view_df["long_stay_risk"] = 0.52

        view_df = view_df[view_df["long_stay_risk"] >= min_risk].sort_values(
            "long_stay_risk", ascending=False
        )

        st.caption(f"Showing **{len(view_df)}** prioritized pets matching your filters.")

        for _, row in view_df.head(50).iterrows():
            with st.container(border=True):
                col_img, col_info, col_tiers = st.columns([1.2, 1.8, 2.2])
                pet_id = row.get("PetID", "unknown")
                img_path = ROOT / "app" / "sample_data" / "images" / f"{pet_id}-1.jpg"

                with col_img:
                    if img_path.exists():
                        st.image(str(img_path), width="stretch")
                    else:
                        st.info("No photo cached")

                with col_info:
                    raw_name = row.get("Name")
                    species_label = "Dog" if row.get("Type") == 1 else "Cat"
                    if pd.isna(raw_name) or str(raw_name).strip().lower() in {"", "nan", "none", "no name", "no name yet", "unnamed"}:
                        name = f"Rescued {species_label}"
                    else:
                        name = str(raw_name).strip()
                    st.markdown(f"### {name} ({species_label})")
                    risk = float(row.get("long_stay_risk", 0.5))
                    st.metric("Chance of waiting 100+ days", f"{risk:.1%}")
                    raw_drivers = str(row.get("risk_drivers", "") or "")
                    clean_drivers = [d.strip() for d in raw_drivers.split(",") if d.strip() and "top_label_score" not in d]
                    vis_keys = {"Image quality", "Photo count", "Description length", "Description tone", "Missing name"}
                    if any(d in vis_keys for d in clean_drivers) and "Needs visibility boost" not in clean_drivers:
                        clean_drivers.append("Needs visibility boost")
                    if clean_drivers:
                        st.caption("Top drivers: " + " · ".join(clean_drivers))
                    st.write(
                        f"**Age:** {row.get('Age', '?')} mo • "
                        f"**Fee:** RM {int(row.get('Fee', 0))}"
                    )
                    gaps = []
                    if row.get("Sterilized") == 2:
                        gaps.append("Unsterilized")
                    if row.get("Vaccinated") == 2:
                        gaps.append("Unvaccinated")
                    if row.get("Dewormed") == 2:
                        gaps.append("Undewormed")
                    if gaps:
                        st.caption("Care Gaps: " + " • ".join(gaps))
                    else:
                        st.caption("Care Gaps: None (basic vet care complete)")

                with col_tiers:
                    if st.button(f"🐾 Adopt {name} Today", key=f"adopt_{pet_id}", type="primary", use_container_width=True):
                        st.success(
                            f"Adoption inquiry started for **{name}**! "
                            "In production, this connects you directly with the rescuer on PetFinder.my to schedule a meet-and-greet."
                        )
                    def _handle_pledge(lbl, amount, bill_str):
                        if get_payment_mode() == "stripe":
                            res = create_sponsorship_checkout(pet_id, name, lbl, amount, bill_str)
                            if res["status"] == "redirect" and res.get("checkout_url"):
                                st.link_button("Proceed to Secure Checkout (MYR)", res["checkout_url"], type="primary")
                                return
                        st.session_state["pledges"].append({
                            "pet_id": pet_id,
                            "pet": name,
                            "label": lbl,
                            "amount_rm": amount,
                            "billing": bill_str,
                        })
                        st.session_state["last_receipt"] = None
                        st.toast(f"Added to cart: {name} — {lbl} (RM {amount})")

                    needs_vet = (row.get("Vaccinated", 1) == 2) or (row.get("Sterilized", 1) == 2)
                    if needs_vet:
                        if st.button(f"💉 Get {name} Adoption-Ready (RM 120)", key=f"vet_ready_{pet_id}", use_container_width=True):
                            _handle_pledge("Adoption-Ready Vet Bundle", 120, "one-time")
                    age_mo = int(row.get("Age", 0) or 0)
                    if age_mo >= 12:
                        if st.button(f"☀️ Give {name} a Good Day (RM 40 Day Out)", key=f"day_out_{pet_id}", use_container_width=True):
                            _handle_pledge("Senior & Adult Day Out", 40, "one-time")
                    st.markdown(f"**{billing_mode} Options (MYR):**")
                    tiers = build_sponsorship_tiers(row, billing_mode)
                    for label, amt, desc in tiers:
                        suffix = "/mo" if billing_mode == "Monthly Recurring" else " one-time"
                        if st.button(f"{label} — RM {amt}{suffix}", key=f"{pet_id}_{billing_mode}_{label}", use_container_width=True):
                            _handle_pledge(label, amt, billing_mode)
                        st.caption(desc)

# -----------------------------------------------------------------------------
# TAB 2: RESCUER AI COPILOT (LIVE GEMINI 2.5 FLASH)
# -----------------------------------------------------------------------------
with tab_rescuer:
    st.subheader("Upload a Pet Photo for Instant Tips & a Ready-to-Post Story")
    st.markdown(
        "Many pets sit past 100 days because volunteers upload dark, blurry photos with two-sentence notes. "
        "Upload a photo + quick intake details to get an instant **photo audit**, **high-converting story**, "
        "and **localized RM sponsorship tiers**."
    )

    api_key = get_gemini_key()
    if not api_key:
        st.warning(
            "**GEMINI_API_KEY not detected.** Add `GEMINI_API_KEY` to your terminal or Streamlit Cloud Secrets "
            "to enable live Gemini 3.5 Flash-Lite calls. (You can still fill out the form below to test the layout.)"
        )

    col_left, col_right = st.columns([1.2, 1.8])
    with col_left:
        uploaded_photo = st.file_uploader("Upload Pet Photo (JPG/PNG)", type=["jpg", "jpeg", "png"])
        pet_name = st.text_input("Pet Name", value="Milo")
        pet_species = st.selectbox("Species", ["Dog", "Cat"], key="rescuer_species")
        pet_age = st.number_input("Age (months)", min_value=1, max_value=240, value=8)
        pet_fee = st.number_input("Current Adoption Fee (RM)", min_value=0, max_value=1000, value=0)
        unsterilized = st.checkbox("Needs Spay / Neuter", value=True)
        unvaccinated = st.checkbox("Needs Core Vaccines", value=True)
        notes = st.text_area(
            "Rough Intake Notes",
            value="Found near a kopitiam in KL. Shy at first but loves chicken treats. Currently in temporary foster.",
            height=100,
        )
        run_btn = st.button("✨ Audit Photo & Generate RM Campaign", type="primary")
        with st.expander("📩 Preview: Auto-Nudge Email for 0–1 Photo Listings"):
            st.markdown(
                "**Subject:** Quick tip to help your pet get adopted 2× faster!\n\n"
                "Hi there,\n\n"
                "We noticed your listing currently has **0–1 photos**. Across 14,993 past PetFinder.my listings, "
                "pets with **0 photos wait 100+ days 62.5% of the time**, compared to just **22.9%** for pets with **4+ clear photos**.\n\n"
                "Simply reply with **2–3 quick daylight photos** — our AI Helper will automatically check lighting "
                "and write a warm, ready-to-post story for you.\n\n"
                "*— The petfinder.my.ai team*"
            )

    with col_right:
        pil_img = None
        if uploaded_photo is not None:
            pil_img = Image.open(uploaded_photo)
            st.image(pil_img, caption="Uploaded Photo", width=360)

        if run_btn:
            pet_info = {
                "name": pet_name,
                "species": pet_species,
                "age_months": pet_age,
                "adoption_fee_rm": pet_fee,
                "needs_sterilization": unsterilized,
                "needs_vaccination": unvaccinated,
                "rescuer_notes": notes,
            }
            if not api_key:
                st.error("Please set `GEMINI_API_KEY` first before running the live audit.")
            else:
                with st.spinner("Gemini 3.5 Flash-Lite is auditing the photo and writing the campaign..."):
                    try:
                        result = analyze_pet_listing(pet_info, image=pil_img, api_key=api_key)
                        audit = result.get("photo_audit", {})
                        st.success("AI Audit & Campaign Complete!")

                        m1, m2, m3 = st.columns(3)
                        m1.metric("Photo Appeal Score", f"{audit.get('score', '?')}/10")
                        m2.metric("Lighting", audit.get("lighting", "—"))
                        m3.metric("Framing", audit.get("framing", "—"))
                        st.info(f"**30-Second Volunteer Fix:** {audit.get('quick_fix_tip', '')}")

                        st.markdown(f"### {result.get('headline', '')}")
                        st.write(result.get("story", ""))

                        st.markdown("#### Recommended MYR Micro-Sponsorship Tiers")
                        for tier in result.get("sponsorship_tiers", []):
                            st.markdown(
                                f"- **{tier.get('label')} — RM {tier.get('amount_rm')} ({tier.get('billing')})**: "
                                f"{tier.get('impact')}"
                            )
                    except Exception as e:
                        st.error(f"Gemini call failed: {e}")

            # --- Trust & Anti-Fraud Check (shown only once a photo is uploaded) ---
            _file = uploaded_file if "uploaded_file" in locals() else None
            if _file is not None:
                st.markdown("---")
                st.subheader("Safety & Verification Check (Demo)")
                ts_col1, ts_col2 = st.columns(2)
                with ts_col1:
                    dup_res = check_duplicate_photo(Image.open(_file))
                    st.info(f"**Duplicate Photo Check:** {dup_res['status']}  \n`{dup_res['hash']}` — {dup_res['message']}")
                with ts_col2:
                    vet_res = evaluate_vet_milestones(
                        sterilized=is_sterilized if 'is_sterilized' in locals() else False,
                        vaccinated=is_vaccinated if 'is_vaccinated' in locals() else False,
                        receipt_uploaded=True,
                        clinic_verified=False,
                    )
                    st.metric("Donor Trust Score", f"{vet_res['trust_score']}/100", vet_res["badge"])
                    for m in vet_res["milestones"]:
                        icon = "✅" if m["done"] else "⏳"
                        st.caption(f"{icon} **{m['name']}** — {m['detail']}")


    st.divider()
    with st.expander("Live New-Listing Risk Scorer (LightGBM Ensemble)", expanded=True):
        st.caption(
            "Test the live 5-fold LightGBM model on a brand-new pet listing — no CSV required. "
            "Adjust the fields below to see how care gaps and listing quality affect predicted long-stay risk."
        )
        ls_c1, ls_c2, ls_c3 = st.columns(3)
        with ls_c1:
            ls_type = st.selectbox("Species", ["Dog", "Cat"], key="ls_type")
            ls_age = st.number_input("Age (months)", min_value=0, max_value=240, value=6, step=1, key="ls_age")
            ls_qty = st.number_input("Animals in listing", min_value=1, max_value=20, value=1, step=1, key="ls_qty")
        with ls_c2:
            ls_photos = st.number_input("Photo count", min_value=0, max_value=30, value=1, step=1, key="ls_photos")
            ls_fee = st.number_input("Adoption fee (RM)", min_value=0, max_value=3000, value=0, step=10, key="ls_fee")
            ls_name_present = st.checkbox("Pet has a name", value=True, key="ls_name")
        with ls_c3:
            ls_sterilized = st.checkbox("Sterilized", value=False, key="ls_sterilized")
            ls_vaccinated = st.checkbox("Vaccinated", value=False, key="ls_vaccinated")
            ls_dewormed = st.checkbox("Dewormed", value=False, key="ls_dewormed")

        ls_desc = st.text_area(
            "Draft listing description (optional)",
            value="Friendly rescue looking for a loving forever home.",
            height=70,
            key="ls_desc",
        )

        if st.button("Predict Long-Stay Risk", type="primary", key="ls_predict_btn"):
            model_path = ROOT / "models" / "long_stay_lgbm.pkl"
            if not model_path.exists():
                st.error("Model artifact `models/long_stay_lgbm.pkl` not found.")
            else:
                try:
                    import joblib
                    import numpy as np

                    bundle = joblib.load(model_path)
                    models = bundle["models"]
                    features = bundle["features"]

                    # Encode matching PetFinder.my training conventions (1 = Yes, 2 = No)
                    care_gaps = (0 if ls_sterilized else 1) + (0 if ls_vaccinated else 1) + (0 if ls_dewormed else 1)
                    desc_clean = (ls_desc or "").strip()
                    row_vals = {
                        "Type": 1 if ls_type == "Dog" else 2,
                        "Age": float(ls_age),
                        "Quantity": float(ls_qty),
                        "PhotoAmt": float(ls_photos),
                        "Fee": float(ls_fee),
                        "Sterilized": 1 if ls_sterilized else 2,
                        "Vaccinated": 1 if ls_vaccinated else 2,
                        "Dewormed": 1 if ls_dewormed else 2,
                        "care_gap_count": float(care_gaps),
                        "has_name": 1 if ls_name_present else 0,
                        "desc_len": float(len(desc_clean)),
                        "desc_words": float(len(desc_clean.split())),
                    }

                    X_new = pd.DataFrame([{col: row_vals.get(col, 0.0) for col in features}])
                    preds = []
                    for m in models:
                        if hasattr(m, "predict_proba"):
                            preds.append(float(m.predict_proba(X_new)[:, 1][0]))
                        else:
                            preds.append(float(m.predict(X_new)[0]))
                    prob = float(np.mean(preds))
                    pct = prob * 100.0

                    if pct >= 55:
                        tier = "High Risk — Priority for Sponsorship"
                    elif pct >= 35:
                        tier = "Moderate Risk — Visibility Boost Recommended"
                    else:
                        tier = "Low Risk — Likely Fast Adoption"

                    st.metric("Predicted Chance of Waiting 100+ Days", f"{pct:.1f}%", tier)

                    levers = []
                    if care_gaps > 0:
                        levers.append(f"**Unfinished vet care ({care_gaps} gap{'s' if care_gaps != 1 else ''})** — candidate for RM 120 Adoption-Ready voucher")
                    if ls_photos < 3:
                        levers.append("**Low photo count** — add 2–3 bright, well-framed photos to improve visibility")
                    if ls_qty > 1:
                        levers.append("**Group listing** — consider individual profiles or a dedicated Litter Care Bundle")
                    if len(desc_clean) < 120:
                        levers.append("**Short description** — use the AI Helper above to add personality, health status, and call-to-action")
                    if not ls_name_present:
                        levers.append("**Missing name** — give the pet a memorable name to improve click-through")

                    if levers:
                        st.markdown("**Suggested Triage Levers:**")
                        for lv in levers:
                            st.markdown(f"- {lv}")
                except Exception as e:
                    st.error(f"Live prediction failed: {e}")

# -----------------------------------------------------------------------------
# TAB 3: IMPACT & UNIT ECONOMICS
# -----------------------------------------------------------------------------
with tab_economics:
    st.subheader("Big-Picture Impact & Running Costs")
    e1, e2, e3 = st.columns(3)
    e1.metric("Pets Waiting 100+ Days", "27.99%", "Flagged early by smart screening")
    e2.metric("Unsterilized on Intake", "67.2%", "Target via RM 120 Vouchers")
    e3.metric("Zero-Fee Listings (RM 0)", ">75%", "Target via Monthly Sponsors")

    st.markdown("### Estimated Monthly Operating Cost (per 1,000 Active Users)")
    econ_df = pd.DataFrame([
        {"Component": "Automated Wait-Risk Screening", "Volume": "10,000 checks/mo", "Est. Cost (USD)": "$0.00"},
        {"Component": "Gemini 3.5 Flash-Lite Photo & Copy Audit", "Volume": "2,000 listings/mo (reuses saved results)", "Est. Cost (USD)": "~$1.50"},
        {"Component": "Streamlit Cloud / Light API Hosting", "Volume": "1,000 active donors/mo", "Est. Cost (USD)": "~$2.00"},
        {"Component": "Total Platform Cost", "Volume": "End-to-End", "Est. Cost (USD)": "~$3.50 / mo"},
    ])
    st.table(econ_df)
    st.caption("Unit economics keep overhead under ~0.2% of gross funds raised.")


# --- FULL-DATASET EDA INSIGHTS (TAB 3) ---
with tab_economics:
    st.markdown("---")
    st.subheader("What 14,993 Past Rescue Listings Show")
    c1, c2, c3 = st.columns(3)
    c1.metric("Pets Listed in Litters", "51.1%", "12,065 pets across 3,428 group listings")
    c2.metric("Overloaded Top Rescuers", "54.2%", "Just 1 in 10 rescuers post over half of all listings")
    c3.metric("Detailed Pet Stories", "-8.4 pp", "24% vs 32% wait 100+ days")

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.caption("**Chance of Waiting 100+ Days by Group Size**")
        qty_df = pd.DataFrame(
            {"Long-Stay %": [26.6, 30.1, 30.2, 35.0, 37.9]},
            index=["1 (Solo)", "2", "3", "4", "5+"],
        )
        st.bar_chart(qty_df)
    with chart_col2:
        st.caption("**Chance of Waiting 100+ Days by Story Length**")
        desc_df = pd.DataFrame(
            {"Long-Stay %": [32.4, 28.1, 26.5, 24.0]},
            index=["Short (<100)", "Med (100-300)", "Long (300-600)", "Detailed (600+)"],
        )
        st.bar_chart(desc_df)

    st.divider()
    with st.expander("Model Card & Cross-Validation", expanded=True):
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("OOF ROC-AUC", "0.7591")
        mc2.metric("Validation Split", "5-Fold Group CV")
        mc3.metric("Training Rows", "14,993")
        st.caption(
            "LightGBM 5-fold ensemble (31 tabular, text, and care-gap features) evaluated with "
            "StratifiedGroupKFold grouped by RescuerID to prevent rescuer-level data leakage."
        )

        # Pull live mean feature importances directly from models/long_stay_lgbm.pkl
        model_path = ROOT / "models" / "long_stay_lgbm.pkl"
        if model_path.exists():
            try:
                import joblib
                import numpy as np

                bundle = joblib.load(model_path)
                models = bundle["models"]
                features = bundle["features"]
                imps = []
                for m in models:
                    if hasattr(m, "booster_"):
                        imps.append(m.booster_.feature_importance(importance_type="gain"))
                    elif hasattr(m, "feature_importance"):
                        imps.append(m.feature_importance(importance_type="gain"))
                if imps:
                    mean_imp = np.mean(imps, axis=0)
                    label_map = {
                        "Age": "Age",
                        "PhotoAmt": "Photo count",
                        "Quantity": "Group listing",
                        "care_gap_count": "Unfinished vet care",
                        "Sterilized": "Sterilization status",
                        "Vaccinated": "Vaccination status",
                        "Dewormed": "Deworming status",
                        "desc_len": "Description length",
                        "desc_words": "Description detail",
                        "has_name": "Has name",
                        "has_injury": "Health / injury flag",
                        "Breed1": "Breed",
                        "Fee": "Adoption fee",
                        "State": "Location",
                        "MaturitySize": "Size",
                        "FurLength": "Coat length",
                        "Color1": "Coat color",
                        "Type": "Species",
                        "Gender": "Gender",
                        "top_label_score": "Image metadata score",
                    }
                    imp_df = (
                        pd.DataFrame({
                            "Feature": [label_map.get(f, f) for f in features],
                            "Gain": mean_imp,
                        })
                        .sort_values("Gain", ascending=False)
                        .head(8)
                        .set_index("Feature")
                    )
                    st.markdown("**Top 8 Global Risk Drivers (Mean Gain Importance)**")
                    st.bar_chart(imp_df, horizontal=True)
            except Exception as e:
                st.caption(f"Could not load live feature importance chart: {e}")

