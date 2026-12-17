import os
import json
from typing import Dict, Any, Optional
from PIL import Image
from google import genai
from google.genai import types


def analyze_pet_listing(
    pet_info: Dict[str, Any],
    image: Optional[Image.Image] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Uses Gemini 2.5 Flash to audit a pet photo (optional) and generate
    a high-converting fundraising story + localized MYR (RM) care tiers.
    """
    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError(
            "GEMINI_API_KEY not found. Set it in your terminal or Streamlit Cloud Secrets."
        )

    client = genai.Client(api_key=key)

    prompt = f"""
    You are an expert fundraising copywriter and animal shelter consultant for PetFinder.my (Malaysia).
    Analyze the provided pet listing data (and photo, if attached) and return ONLY valid JSON with these exact keys:
    {{
      "photo_audit": {{
        "score": <integer 1-10>,
        "lighting": "<Good | Dim | Harsh>",
        "framing": "<Good | Needs Crop | Too Far>",
        "quick_fix_tip": "<1 crisp sentence a volunteer can do in 30 seconds to improve the photo>"
      }},
      "headline": "<short punchy 6-10 word campaign headline>",
      "story": "<warm, empathetic 3-4 sentence fundraising story written in English for Malaysian donors>",
      "sponsorship_tiers": [
        {{"label": "<short tier name>", "amount_rm": <integer>, "billing": "<One-Time | Monthly>", "impact": "<1 sentence explaining what this covers>"}},
        {{"label": "<short tier name>", "amount_rm": <integer>, "billing": "<One-Time | Monthly>", "impact": "<1 sentence explaining what this covers>"}},
        {{"label": "<short tier name>", "amount_rm": <integer>, "billing": "<One-Time | Monthly>", "impact": "<1 sentence explaining what this covers>"}}
      ]
    }}

    Pet Listing Data:
    {json.dumps(pet_info, indent=2)}
    """

    contents = [prompt]
    if image is not None:
        # Resize slightly to keep API tokens fast and cheap
        img_copy = image.copy()
        img_copy.thumbnail((768, 768))
        contents.append(img_copy)

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.4,
        ),
    )

    return json.loads(response.text)
