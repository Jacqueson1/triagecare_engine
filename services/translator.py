"""
Translator Service — TriageCare Engine
========================================
Translates a free-text chief complaint into clinical English using the
Google Gemini API before it is processed by ClinicalBERT / XGBoost.

Flow:
    Any language  -->  Gemini (translate)  -->  English  -->  rest of pipeline

Configuration (via environment variables or .env):
    GEMINI_API_KEY   – your Google AI Studio API key
                       If not set, the service returns the original text as-is
                       so the engine still works in English-only mode.

Usage:
    from services.translator import translate_to_clinical_english
    result = await translate_to_clinical_english("Dada rasa ketat, susah nak nafas")
    # result = {
    #     "translated_text": "Chest tightness with difficulty breathing",
    #     "original_text":   "Dada rasa ketat, susah nak nafas",
    #     "detected_language": "Bahasa Melayu",
    #     "was_translated": True
    # }
"""

import os
import json
import asyncio
from datetime import datetime, timezone
from typing import Optional, Dict, Any
import httpx

# --- Config ---
# GEMINI_API_KEY is loaded from .env by main.py at startup (via python-dotenv).
# Here we just read whatever is set in the environment at call time.
def _api_key() -> str:
    return os.getenv("GEMINI_API_KEY", "")

# Using Gemini 3.6 Flash — fast, free tier, excellent at Malay & medical text.
GEMINI_MODEL   = "gemini-3.6-flash"
GEMINI_URL     = (
    f"https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent?key={{api_key}}"
)

# Free Tier Limits for Gemini 2.0 Flash
DAILY_LIMIT = 1500
QUOTA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'gemini_quota.json')

def _get_current_date_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")

def get_quota_status() -> Dict[str, Any]:
    """
    Returns current daily quota usage and whether rate-limiting has been hit.
    Resets counter automatically on each new UTC day.
    """
    today = _get_current_date_utc()
    data: Dict[str, Any] = {"date": today, "used_today": 0, "is_rate_limited": False, "last_error": None}
    
    if os.path.exists(QUOTA_FILE):
        try:
            with open(QUOTA_FILE, 'r', encoding='utf-8') as f:
                saved = json.load(f)
                if isinstance(saved, dict):
                    if saved.get("date") == today:
                        data = saved
                    else:
                        data["date"] = today
        except Exception:
            pass

    used: int = int(data.get("used_today") or 0)
    remaining: int = max(0, DAILY_LIMIT - used)
    pct: float = round((float(used) / float(DAILY_LIMIT)) * 100.0, 2)
    
    return {
        "date": today,
        "used_today": used,
        "daily_limit": DAILY_LIMIT,
        "remaining_today": remaining,
        "percentage_used": pct,
        "is_rate_limited": bool(data.get("is_rate_limited", False)),
        "last_error": data.get("last_error")
    }

def _increment_quota_usage(rate_limited: bool = False, error_msg: Optional[str] = None):
    """
    Records a completed translation request or tracks a 429 quota block.
    """
    today = _get_current_date_utc()
    status = get_quota_status()
    if rate_limited:
        status["is_rate_limited"] = True
        status["last_error"] = error_msg
    else:
        status["used_today"] += 1
        status["is_rate_limited"] = False
        status["last_error"] = None
        
    status["date"] = today
    try:
        os.makedirs(os.path.dirname(QUOTA_FILE), exist_ok=True)
        with open(QUOTA_FILE, 'w', encoding='utf-8') as f:
            json.dump(status, f, indent=2)
    except Exception as e:
        print(f"[Translator] Failed to save quota: {e}")

TRANSLATION_PROMPT_TEMPLATE = """You are a clinical translation assistant for a hospital triage AI system.

Your task:
1. Detect the language of the patient's chief complaint below.
2. If it is NOT English, translate it into clear, standardized clinical English that describes symptoms accurately.
3. If it IS already English, return it as-is (possibly lightly cleaned).
4. Preserve all symptom information — do NOT omit details.
5. Convert colloquial, slang, or layman terms into proper clinical descriptions.
   Examples:
     - Malay "angin" → "bloating / flatulence / dyspepsia" (context-dependent)
     - Malay "pedih ulu hati" → "epigastric burning pain"
     - Malay "pening kepala" → "headache / dizziness"
     - Malay "sesak nafas" → "shortness of breath"

Patient chief complaint:
\"\"\"{complaint}\"\"\"

Respond ONLY with a JSON object in this exact format (no markdown, no extra text):
{{
  "detected_language": "<name of detected language, e.g. Bahasa Melayu, English, Mandarin>",
  "translated_text": "<clinical English translation or original if already English>",
  "was_translated": <true if translation was done, false if already English>
}}"""


async def _post_with_retry(url: str, payload: dict) -> httpx.Response:
    """POSTs to Gemini, retrying server errors and connection failures up to 3 times."""
    for attempt in range(1, 4):
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                response = await client.post(url, json=payload)
            if response.status_code < 500 or attempt == 3:
                return response
            print(f"[Translator] HTTP {response.status_code} (attempt {attempt}/3), retrying")
        except httpx.TransportError as e:   # timeouts and connection errors
            if attempt == 3:
                raise
            print(f"[Translator] {e!r} (attempt {attempt}/3), retrying")
        await asyncio.sleep(2)
    raise RuntimeError("Gemini call failed after 3 attempts")


async def translate_to_clinical_english(chief_complaint: str) -> dict:
    """
    Translates a chief complaint to clinical English using Gemini.

    Returns a dict:
        {
            "original_text":      str,
            "translated_text":    str,   # English, ready for the pipeline
            "detected_language":  str,
            "was_translated":     bool
        }

    If GEMINI_API_KEY is not configured OR the API call fails, returns the
    original text unchanged so the pipeline is never blocked.
    """
    original = chief_complaint.strip()

    # Passthrough when API key is not configured
    if not _api_key():
        return _passthrough(original, reason="no_api_key")

    # Very short / empty inputs — no point calling the API
    if len(original) < 3:
        return _passthrough(original, reason="too_short")

    prompt = TRANSLATION_PROMPT_TEMPLATE.format(complaint=original)

    payload = {
        "contents": [
            {
                "parts": [{"text": prompt}]
            }
        ],
        "generationConfig": {
            "temperature": 0.1,          # low temp for deterministic translation
            "maxOutputTokens": 512,
            "responseMimeType": "application/json"
        }
    }

    url = GEMINI_URL.format(api_key=_api_key())

    try:
        response = await _post_with_retry(url, payload)

        if response.status_code == 429:
            err_msg = "Gemini Free Tier Rate Limit Exceeded (HTTP 429)"
            print(f"[Translator] ⚠️ {err_msg}")
            _increment_quota_usage(rate_limited=True, error_msg=err_msg)
            return _passthrough(original, reason="rate_limited")

        if response.status_code != 200:
            print(f"[Translator] Gemini API returned HTTP {response.status_code}: {response.text[:300]}")
            return _passthrough(original, reason="api_error")

        # Successful translation — record quota usage
        _increment_quota_usage(rate_limited=False)

        data = response.json()
        raw_text = (
            data.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
                .strip()
        )

        import json
        parsed = json.loads(raw_text)

        translated  = parsed.get("translated_text", original).strip()
        detected    = parsed.get("detected_language", "Unknown")
        was_trans   = bool(parsed.get("was_translated", False))

        # Safety: if translated is empty for some reason, fall back
        if not translated:
            return _passthrough(original, reason="empty_response")

        print(f"[Translator] '{detected}' → '{translated}' (was_translated={was_trans})")

        return {
            "original_text":     original,
            "translated_text":   translated,
            "detected_language": detected,
            "was_translated":    was_trans
        }

    except Exception as e:
        print(f"[Translator] Error during translation: {e}")
        return _passthrough(original, reason=f"exception: {e}")


def _passthrough(text: str, reason: str = "") -> dict:
    """Returns the original text unchanged — pipeline continues normally."""
    if reason:
        print(f"[Translator] Passthrough ({reason})")
    return {
        "original_text":     text,
        "translated_text":   text,
        "detected_language": "English",
        "was_translated":    False
    }