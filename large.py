
import os
import time
import requests
from dotenv import load_dotenv

load_dotenv(override=True)
API_KEY = os.environ["GEMINI_API_KEY"]
MODEL = "gemini-3.5-flash-lite"
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
MIN_GAP = 12.5  # seconds between calls, to stay under 5 requests per minute
_last_call = 0.0

def ask_large(prompt, system="Answer concisely and accurately."):
    global _last_call
    wait = MIN_GAP - (time.time() - _last_call)
    if wait > 0:
        time.sleep(wait)

    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0, "maxOutputTokens": 400},
    }

    for attempt in range(3):
        start = time.time()
        _last_call = start
        r = requests.post(URL, headers={"x-goog-api-key": API_KEY}, json=body, timeout=60)
        if r.status_code in (429, 500, 502, 503, 504):  # rate limit or server busy: wait and retry
            time.sleep(30)
            continue
        if not r.ok:
            raise RuntimeError(f"{r.status_code}: {r.text[:300]}")
        d = r.json()
        cand = d["candidates"][0]
        parts = cand.get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        u = d.get("usageMetadata", {})
        return {
            "answer": text,
            "model": MODEL,
            "tokens_in": u.get("promptTokenCount", 0),
            "tokens_out": u.get("candidatesTokenCount", 0),
            "tokens_thinking": u.get("thoughtsTokenCount", 0),
            "finish_reason": cand.get("finishReason"),
            "latency_s": round(time.time() - start, 3),
        }
    raise RuntimeError("Still rate limited after 3 tries")
