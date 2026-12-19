import os
import uuid
from datetime import datetime


def get_payment_mode() -> str:
    """Returns 'stripe' if explicitly configured with a key, otherwise 'simulated'."""
    provider = os.getenv("PAYMENT_PROVIDER", "simulated").strip().lower()
    if provider == "stripe" and os.getenv("STRIPE_SECRET_KEY"):
        return "stripe"
    return "simulated"


def create_sponsorship_checkout(
    pet_id: str,
    pet_name: str,
    label: str,
    amount_rm: int,
    billing: str = "one-time",
    success_url: str = "https://petfinder.my",
    cancel_url: str = "https://petfinder.my",
) -> dict:
    """
    Unified payment hook for micro-sponsorships.
    - Default ('simulated'): returns an instant sandbox receipt with no external API calls.
    - Production ('stripe'): creates a Stripe Checkout session in MYR when PAYMENT_PROVIDER=stripe
      and STRIPE_SECRET_KEY are set in environment variables / Streamlit secrets.
    """
    mode = get_payment_mode()
    receipt_id = f"PF-{datetime.now().strftime('%y%m%d')}-{uuid.uuid4().hex[:6].upper()}"

    if mode == "stripe":
        import stripe  # lazy import so the demo has zero hard dependency on stripe

        stripe.api_key = os.environ["STRIPE_SECRET_KEY"]
        is_recurring = billing.lower().startswith("month")
        price_data = {
            "currency": "myr",
            "product_data": {"name": f"{pet_name} — {label}"},
            "unit_amount": int(amount_rm * 100),  # sen
        }
        if is_recurring:
            price_data["recurring"] = {"interval": "month"}

        session = stripe.checkout.Session.create(
            mode="subscription" if is_recurring else "payment",
            line_items=[{"price_data": price_data, "quantity": 1}],
            metadata={"pet_id": str(pet_id), "receipt_id": receipt_id, "label": label},
            success_url=success_url,
            cancel_url=cancel_url,
        )
        return {
            "mode": "stripe",
            "status": "redirect",
            "receipt_id": receipt_id,
            "checkout_url": session.url,
            "amount_rm": amount_rm,
            "billing": billing,
        }

    return {
        "mode": "simulated",
        "status": "confirmed",
        "receipt_id": receipt_id,
        "checkout_url": None,
        "amount_rm": amount_rm,
        "billing": billing,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
