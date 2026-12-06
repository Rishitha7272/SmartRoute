import os
SMALL_MODEL = os.getenv("SMALL_MODEL", "qwen3:4b-instruct")
import time
import requests
from fastapi import FastAPI
from pydantic import BaseModel
from prometheus_client import Counter, Histogram, make_asgi_app

import cache
import router
import semcache
from large import ask_large

app = FastAPI()
semcache.ensure_index()
app.mount("/metrics", make_asgi_app())

OLLAMA = os.getenv("OLLAMA_URL", "http://localhost:11434") + "/api/generate"
SYSTEM = "Answer concisely and accurately."

# USD per 1M tokens (input, output). Large = Gemini 3.5 Flash-Lite list price; small model is local (0 cash).
PRICES = {"small": (0.0, 0.0), "large": (0.30, 2.50)}

# Prometheus metrics (low-cardinality labels only)
REQS = Counter("smartroute_requests_total", "Requests", ["route", "cache"])
COST = Counter("smartroute_cost_usd_total", "Spend in USD (small model costs 0 cash)", ["route"])
SAVED = Counter("smartroute_saved_cost_usd_total", "Spend avoided by cache hits", ["route"])
SAVED_LAT = Counter("smartroute_saved_latency_seconds_total", "Model time avoided by cache hits", ["route"])
TOKENS = Counter("smartroute_tokens_total", "Tokens sent to models", ["route", "direction"])
LATENCY = Histogram("smartroute_latency_seconds", "End-to-end request latency", ["route", "cache"],
                    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60))

# create every label combination at zero so Prometheus counts the first request too
for _t in ("small", "large"):
    for _k in ("miss", "hit", "semantic_hit"):
        REQS.labels(_t, _k)
        LATENCY.labels(_t, _k)
    COST.labels(_t)
    SAVED.labels(_t)
    SAVED_LAT.labels(_t)
    TOKENS.labels(_t, "in")
    TOKENS.labels(_t, "out")


def record(tier, kind, latency, cost, saved, saved_latency, tin, tout):
    REQS.labels(tier, kind).inc()
    LATENCY.labels(tier, kind).observe(latency)
    COST.labels(tier).inc(cost)
    if saved:
        SAVED.labels(tier).inc(saved)
    if saved_latency > 0:
        SAVED_LAT.labels(tier).inc(saved_latency)
    TOKENS.labels(tier, "in").inc(tin)
    TOKENS.labels(tier, "out").inc(tout)


class Query(BaseModel):
    prompt: str
    tier: str = "small"  # "small", "large" or "auto"


def ask_small(prompt):
    start = time.time()
    payload = {
        "model": SMALL_MODEL,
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
        "model": SMALL_MODEL,
        "tokens_in": d.get("prompt_eval_count", 0),
        "tokens_out": d.get("eval_count", 0),
        "finish_reason": d.get("done_reason"),
        "latency_s": round(time.time() - start, 3),
    }


@app.post("/chat")
def chat(q: Query):
    start = time.time()
    if q.tier == "auto":
        tier = router.choose_tier(q.prompt)
    else:
        tier = q.tier if q.tier in PRICES else "small"

    hit = None
    try:
        hit = cache.get(q.prompt, tier)
    except Exception:
        pass  # Redis down: skip the cache and answer normally

    if hit:
        latency = round(time.time() - start, 3)
        record(tier, "hit", latency, 0.0, hit["cost_usd"],
               hit.get("origin_latency_s", 0) - latency, 0, 0)
        return {
            **hit,
            "cache": "hit",
            "tokens_in": 0,
            "tokens_out": 0,
            "latency_s": latency,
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
        latency = round(time.time() - start, 3)
        record(tier, "semantic_hit", latency, 0.0, value["cost_usd"],
               value.get("origin_latency_s", 0) - latency, 0, 0)
        return {
            **value,
            "cache": "semantic_hit",
            "similarity": round(sim, 3),
            "matched_prompt": matched,
            "tokens_in": 0,
            "tokens_out": 0,
            "latency_s": latency,
            "cost_usd": 0.0,
            "saved_cost_usd": value["cost_usd"],
        }

    res = ask_large(q.prompt, SYSTEM) if tier == "large" else ask_small(q.prompt)
    p_in, p_out = PRICES[tier]
    cost = (res["tokens_in"] * p_in + (res["tokens_out"] + res.get("tokens_thinking", 0)) * p_out) / 1_000_000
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
    latency = round(time.time() - start, 3)
    record(tier, "miss", latency, cost, 0.0, 0.0, res["tokens_in"], res["tokens_out"])
    return {
        **out,
        "cache": "miss",
        "tokens_in": res["tokens_in"],
        "tokens_out": res["tokens_out"],
        "latency_s": latency,
    }

# ---------------------------------------------------------------------------
# OpenAI-compatible API: lets any OpenAI client use SmartRoute by changing base_url
# ---------------------------------------------------------------------------
import json
import uuid
from typing import Any

from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles


class OAIMessage(BaseModel):
    role: str
    content: Any = ""


class OAIRequest(BaseModel):
    model: str = "auto"  # "auto" (router decides), "small", "large"; any other name -> auto
    messages: list[OAIMessage]
    stream: bool = False


def _text(content):
    if isinstance(content, list):  # OpenAI "content parts" format
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content)


def _flatten(messages):
    # the gateway uses its own system prompt, so client system messages are ignored
    turns = [m for m in messages if m.role != "system"]
    if len(turns) == 1:
        return _text(turns[0].content)
    return "\n".join(f"{m.role}: {_text(m.content)}" for m in turns) + "\nassistant:"


def _sse(r, cid, created):
    base = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": r["model"]}
    delta = {"role": "assistant", "content": r["answer"]}
    yield "data: " + json.dumps({**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}) + "\n\n"
    yield "data: " + json.dumps({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}) + "\n\n"
    yield "data: [DONE]\n\n"


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [{"id": m, "object": "model", "created": 0, "owned_by": "smartroute"}
                 for m in ("auto", "small", "large")],
    }


@app.post("/v1/chat/completions")
def chat_completions(req: OAIRequest):
    tier = req.model if req.model in ("small", "large") else "auto"
    try:
        r = chat(Query(prompt=_flatten(req.messages), tier=tier))
    except Exception as e:
        return JSONResponse(status_code=502, content={"error": {"message": str(e), "type": "upstream_error"}})

    cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
    headers = {"X-SmartRoute-Route": str(r.get("route")), "X-SmartRoute-Cache": r["cache"]}

    if req.stream:  # whole answer is sent as one chunk (the gateway does not stream yet)
        return StreamingResponse(_sse(r, cid, created), media_type="text/event-stream", headers=headers)

    return JSONResponse(headers=headers, content={
        "id": cid,
        "object": "chat.completion",
        "created": created,
        "model": r["model"],
        "choices": [{"index": 0, "message": {"role": "assistant", "content": r["answer"]},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": r["tokens_in"], "completion_tokens": r["tokens_out"],
                  "total_tokens": r["tokens_in"] + r["tokens_out"]},
        "smartroute": {k: r[k] for k in ("route", "cache", "latency_s", "cost_usd", "saved_cost_usd",
                                         "similarity", "matched_prompt") if k in r},
    })


@app.get("/")
def index():
    return FileResponse("static/index.html")


app.mount("/static", StaticFiles(directory="static"), name="static")
