"""
scripts/probe_gemini_quota.py
=============================
Probes quota limits for active Gemini models.
Rules:
- Uses 'x-goog-api-key' header (never passes key in URL query string to prevent leak in logs).
- Tests only active candidate models (no discontinued models like 1.5-flash).
- Exactly 1 request per model to minimize quota consumption.
- Records HTTP status, full error payload, and timestamp into outputs/study4/gemini_quota_probe.json.
- NOTE: Do NOT run unless instructed.
"""

import os
import json
import datetime
from pathlib import Path
import httpx

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "outputs" / "study4" / "gemini_quota_probe.json"

ACTIVE_CANDIDATES = [
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]

def probe_quotas():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable not set.")

    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }

    url_base = "https://generativelanguage.googleapis.com/v1beta/models"
    probe_results = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "models": {},
    }

    payload = {
        "contents": [{"parts": [{"text": "Hello, respond JSON: {\"status\": \"ok\"}"}]}],
        "generationConfig": {"responseMimeType": "application/json"}
    }

    with httpx.Client(timeout=15.0) as client:
        for model in ACTIVE_CANDIDATES:
            url = f"{url_base}/{model}:generateContent"
            entry = {
                "model": model,
                "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }
            try:
                r = client.post(url, headers=headers, json=payload)
                entry["http_status"] = r.status_code
                if r.status_code == 200:
                    entry["status"] = "SUCCESS_200_OK"
                    entry["latency_sec"] = round(r.elapsed.total_seconds(), 3)
                elif r.status_code == 429:
                    entry["status"] = "HTTP_429_RATE_LIMIT"
                    try:
                        entry["error_payload"] = r.json()
                    except Exception:
                        entry["error_payload"] = r.text[:500]
                else:
                    entry["status"] = f"HTTP_{r.status_code}"
                    entry["response_text"] = r.text[:500]
            except Exception as e:
                entry["status"] = "EXCEPTION"
                entry["error_message"] = str(e)

            probe_results["models"][model] = entry

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(probe_results, f, indent=2)

    print(f"Probe results written to: {OUTPUT_PATH}")

if __name__ == "__main__":
    probe_quotas()
