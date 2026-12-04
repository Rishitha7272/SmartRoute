import json, re, uuid
import numpy as np
import redis
from sentence_transformers import SentenceTransformer

rb = redis.Redis(host="localhost", port=6379)  # bytes client (vectors are binary)
model = SentenceTransformer("all-MiniLM-L6-v2")

INDEX, PREFIX, DIM = "idx:sem", "sem:", 384
THRESHOLD = 0.85
TTL_SECONDS = 3600


def ensure_index():
    try:
        rb.ft(INDEX).info()
        return
    except redis.ResponseError:
        pass
    rb.execute_command(
        "FT.CREATE", INDEX, "ON", "HASH", "PREFIX", "1", PREFIX,
        "SCHEMA", "tier", "TAG",
        "vec", "VECTOR", "HNSW", "6",
        "TYPE", "FLOAT32", "DIM", DIM, "DISTANCE_METRIC", "COSINE",
    )


def embed(prompt):
    return model.encode(prompt, normalize_embeddings=True).astype(np.float32)


def numbers(text):
    return sorted(re.findall(r"\d+(?:\.\d+)?", text))


def get(prompt, tier):
    """Return (value, similarity, matched_prompt) or None."""
    ensure_index()
    res = rb.execute_command(
        "FT.SEARCH", INDEX,
        f"(@tier:{{{tier}}})=>[KNN 1 @vec $v AS dist]",
        "PARAMS", "2", "v", embed(prompt).tobytes(),
        "SORTBY", "dist",
        "RETURN", "3", "dist", "prompt", "value",
        "DIALECT", "2",
    )
    if isinstance(res, dict):  # newer Redis format
        results = res.get(b"results") or res.get("results") or []
        if not results:
            return None
        ex = results[0].get(b"extra_attributes") or results[0].get("extra_attributes")
        fields = {(k.decode() if isinstance(k, bytes) else k): x for k, x in ex.items()}
    else:  # older list format
        if res[0] == 0:
            return None
        f = res[2]
        fields = {f[i].decode(): f[i + 1] for i in range(0, len(f), 2)}

    sim = 1 - float(fields["dist"])
    cached_prompt = fields["prompt"]
    if isinstance(cached_prompt, bytes):
        cached_prompt = cached_prompt.decode()
    if sim < THRESHOLD:
        return None
    if numbers(prompt) != numbers(cached_prompt):  # guard: different numbers = miss
        return None
    return json.loads(fields["value"]), sim, cached_prompt


def put(prompt, tier, value):
    ensure_index()
    key = PREFIX + uuid.uuid4().hex
    rb.hset(key, mapping={
        "tier": tier,
        "prompt": prompt,
        "value": json.dumps(value),
        "vec": embed(prompt).tobytes(),
    })
    rb.expire(key, TTL_SECONDS)