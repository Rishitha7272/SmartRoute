import os
import hashlib
import json
import re
import redis

r = redis.Redis(host=os.getenv("REDIS_HOST", "localhost"), port=6379, decode_responses=True)
TTL_SECONDS = 3600  # cached answers expire after an hour

def normalize(prompt):
    # Collapse whitespace only. Not lowercasing: "F" and "f" can mean different things in code.
    return re.sub(r"\s+", " ", prompt.strip())

def make_key(prompt, tier):
    raw = f"{tier}|{normalize(prompt)}"
    return "exact:" + hashlib.sha256(raw.encode()).hexdigest()

def get(prompt, tier):
    v = r.get(make_key(prompt, tier))
    return json.loads(v) if v else None

def put(prompt, tier, value):
    r.setex(make_key(prompt, tier), TTL_SECONDS, json.dumps(value))
    