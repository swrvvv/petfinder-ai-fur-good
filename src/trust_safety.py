from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image

try:
    import imagehash
    HAS_IMAGEHASH = True
except ImportError:
    HAS_IMAGEHASH = False


def compute_image_hash(image_source) -> str:
    """Compute a perceptual hash (or simple fallback hash) for a PIL Image or path."""
    if isinstance(image_source, (str, Path)):
        img = Image.open(image_source).convert("RGB")
    else:
        img = image_source.convert("RGB")

    if HAS_IMAGEHASH:
        return str(imagehash.phash(img))
    # Fallback: 8x8 grayscale average hash using pure Pillow
    small = img.resize((8, 8)).convert("L")
    pixels = list(small.getdata())
    avg = sum(pixels) / len(pixels)
    bits = "".join("1" if p > avg else "0" for p in pixels)
    return hashlib.sha256(bits.encode()).hexdigest()[:16]


def check_duplicate_photo(
    image_source,
    known_hashes: Optional[Dict[str, str]] = None,
    max_hamming_distance: int = 6,
) -> Dict[str, object]:
    """Check whether an uploaded photo closely matches a known listing photo."""
    current_hash = compute_image_hash(image_source)
    registry = known_hashes or {}

    if not registry:
        return {
            "is_duplicate": False,
            "hash": current_hash,
            "matched_listing": None,
            "distance": None,
            "status": "Unique Photo",
            "message": "No duplicate or recycled listing photos detected in the registry.",
        }

    for listing_id, existing_hash in registry.items():
        if HAS_IMAGEHASH:
            try:
                dist = imagehash.hex_to_hash(current_hash) - imagehash.hex_to_hash(existing_hash)
                if dist <= max_hamming_distance:
                    return {
                        "is_duplicate": True,
                        "hash": current_hash,
                        "matched_listing": listing_id,
                        "distance": int(dist),
                        "status": "Flagged: Possible Duplicate",
                        "message": f"Matches existing listing '{listing_id}' (perceptual distance {dist}).",
                    }
            except Exception:
                pass
        if current_hash == existing_hash:
            return {
                "is_duplicate": True,
                "hash": current_hash,
                "matched_listing": listing_id,
                "distance": 0,
                "status": "Flagged: Exact Duplicate",
                "message": f"Exact match with existing listing '{listing_id}'.",
            }

    return {
        "is_duplicate": False,
        "hash": current_hash,
        "matched_listing": None,
        "distance": None,
        "status": "Unique Photo",
        "message": "No duplicate or recycled listing photos detected in the registry.",
    }


def evaluate_vet_milestones(
    sterilized: bool = False,
    vaccinated: bool = False,
    receipt_uploaded: bool = False,
    clinic_verified: bool = False,
) -> Dict[str, object]:
    """Evaluate donor-trust milestones for a rescue listing (simulated verification for demo)."""
    milestones: List[Tuple[str, bool, str]] = [
        ("Photo Uniqueness", True, "Passed perceptual hash screening"),
        ("Clinic Vet Receipt", receipt_uploaded, "Invoice submitted" if receipt_uploaded else "Awaiting receipt upload"),
        ("Vaccination Proof", vaccinated, "Verified on intake" if vaccinated else "Pending RM 25–45 voucher"),
        ("Spay/Neuter Proof", sterilized, "Verified on intake" if sterilized else "Pending RM 80–120 voucher"),
    ]

    score = 25
    if receipt_uploaded:
        score += 25
    if clinic_verified:
        score += 10
    if vaccinated:
        score += 20
    if sterilized:
        score += 20

    if score >= 85:
        badge = "Verified Rescuer"
        level = "success"
    elif score >= 50:
        badge = "Receipt Pending"
        level = "warning"
    else:
        badge = "Unverified Intake"
        level = "info"

    return {
        "trust_score": min(score, 100),
        "badge": badge,
        "level": level,
        "milestones": [
            {"name": name, "done": done, "detail": detail}
            for name, done, detail in milestones
        ],
    }
