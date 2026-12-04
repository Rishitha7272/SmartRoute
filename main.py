import time
import requests
from fastapi import FastAPI
from pydantic import BaseModel
import semcache

import cache
from large import ask_large

app = FastAPI()
semcache.ensure_index()
OLLAMA = "http://localhost:11434/api/generate"
SYSTEM = "Answer concisely and accurately."

# PLACEHOLDER prices in USD per 1M tokens (input, output). Replace with real list prices later.
PRICES = {"small": (0.0, 0.0), "large": (0.10, 0.40)}

class Query(BaseModel):
    prompt: str
    tier: str = "small"  # "small" or "large"

def ask_small(prompt):
    start = time.time()
    payload = {
        "model": "qwen3:1.7b",
        "prompt": prompt,
        "system": SYSTEM,
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_predict": 400},
    }
    d = requests.post(OLLAMA, json=payload, timeout=300).json()
    if "error" in d:
        raise RuntimeError(d["error"])
    return {
        "answer": d["response"],
        "model": "qwen3:1.7b",
        "tokens_in": d.get("prompt_eval_count", 0),
        "tokens_out": d.get("eval_count", 0),
        "finish_reason": d.get("done_reason"),
        "latency_s": round(time.time() - start, 3),
    }

@app.post("/chat")
def chat(q: Query):
    start = time.time()
    tier = q.tier if q.tier in PRICES else "small"

    hit = None
    try:
        hit = cache.get(q.prompt, tier)
    except Exception:
        pass  # Redis down: skip the cache and answer normally

    if hit:
        return {
            **hit,
            "cache": "hit",
            "tokens_in": 0,
            "tokens_out": 0,
            "latency_s": round(time.time() - start, 3),
            "cost_usd": 0.0,
            "saved_cost_usd": hit["cost_usd"],
        }

    sh = None
    try:
        sh = semcache.get(q.prompt, tier)
    except Exception as e:
        print("semcache.get error:", e)
    if sh:
        value, sim, matched = sh
        return {
            **value,
            "cache": "semantic_hit",
            "similarity": round(sim, 3),
            "matched_prompt": matched,
            "tokens_in": 0,
            "tokens_out": 0,
            "latency_s": round(time.time() - start, 3),
            "cost_usd": 0.0,
            "saved_cost_usd": value["cost_usd"],
        }

    res = ask_large(q.prompt, SYSTEM) if tier == "large" else ask_small(q.prompt)
    p_in, p_out = PRICES[tier]
    cost = (res["tokens_in"] * p_in + res["tokens_out"] * p_out) / 1_000_000
    out = {
        "answer": res["answer"],
        "model": res["model"],
        "route": tier,
        "cost_usd": cost,
        "origin_latency_s": res["latency_s"],
    }
    if res.get("finish_reason") not in ("length", "MAX_TOKENS"):  # don't cache cut-off answers
        try:
            cache.put(q.prompt, tier, out)
        except Exception:
            pass
        try:
            semcache.put(q.prompt, tier, out)
        except Exception as e:
            print("semcache.put error:", e)
    return {
        **out,
        "cache": "miss",
        "tokens_in": res["tokens_in"],
        "tokens_out": res["tokens_out"],
        "latency_s": round(time.time() - start, 3),
    }