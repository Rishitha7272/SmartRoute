import time
import requests
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()
OLLAMA = "http://localhost:11434/api/generate"

# Placeholder prices (USD per 1M tokens). Replace with real list prices later.
PRICE_IN, PRICE_OUT = 0.10, 0.40

class Query(BaseModel):
    prompt: str

@app.post("/chat")
def chat(q: Query):
    start = time.time()
    payload = {
        "model": "qwen3:1.7b",
        "prompt": q.prompt,
        "system": "Answer concisely and accurately.",
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_predict": 300},
    }
    d = requests.post(OLLAMA, json=payload).json()
    t_in, t_out = d["prompt_eval_count"], d["eval_count"]
    return {
        "answer": d["response"],
        "model": "qwen3:1.7b",
        "route": "small",
        "cache": "miss",
        "tokens_in": t_in,
        "tokens_out": t_out,
        "latency_s": round(time.time() - start, 3),
        "simulated_cost_usd": (t_in * PRICE_IN + t_out * PRICE_OUT) / 1_000_000,
    }