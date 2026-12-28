import os
import json
import httpx

api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    print("No GEMINI_API_KEY")
    exit(1)

url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
payload = {
    "contents": [{"parts": [{"text": "Hello, respond strictly in JSON: {\"status\": \"ok\"}"}]}],
    "generationConfig": {"responseMimeType": "application/json"}
}

try:
    r = httpx.post(url, headers=headers, json=payload, timeout=10.0)
    print("Status:", r.status_code)
    print("Body:", r.text[:200])
except Exception as e:
    print("Error:", e)
