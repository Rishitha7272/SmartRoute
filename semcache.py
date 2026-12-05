import os
import json, math, re, uuid
import numpy as np
import redis
from sentence_transformers import CrossEncoder, SentenceTransformer

rb = redis.Redis(host=os.getenv("REDIS_HOST", "localhost"), port=6379)  # bytes client (vectors are binary)
model = SentenceTransformer("all-MiniLM-L6-v2")
verifier = CrossEncoder("cross-encoder/quora-distilroberta-base")

INDEX, PREFIX, DIM = "idx:sem", "sem:", 384
THRESHOLD = 0.85          # check 1: embedding similarity
VERIFY_THRESHOLD = 0.2    # check 3: cross-encoder says "same question"
TTL_SECONDS = 3600

QWORDS = {"What", "Who", "Whom", "Whose", "Which", "When", "Where", "Why", "How", "Is", "Are", "Was",
          "Were", "Do", "Does", "Did", "Can", "Could", "Should", "Would", "Will", "Give", "Write",
          "Explain", "Describe", "Define", "List", "Name", "Tell", "The", "A", "An", "In", "On", "At",
          "Of", "For", "If", "It", "This", "That"}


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


# spelled-out numbers count as digits ("five" == "5"); "one" is left out on purpose (usually a pronoun)
NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    ["two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
     "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"], start=2)}
NUMBER_WORDS.update({"zero": "0", "thirty": "30", "forty": "40", "fifty": "50", "sixty": "60",
                     "seventy": "70", "eighty": "80", "ninety": "90", "hundred": "100", "thousand": "1000"})


def numbers(text):
    found = re.findall(r"\d+(?:\.\d+)?", text)
    found += [NUMBER_WORDS[w] for w in re.findall(r"[a-z]+", text.lower()) if w in NUMBER_WORDS]
    return sorted(found)


def caps(text):  # names, units, Roman numerals: capitalized words that do not just start a sentence
    out = set()
    for m in re.finditer(r"[A-Za-z][A-Za-z0-9'\-]*", text):
        w = m.group()
        if not w[0].isupper() or w in QWORDS:
            continue
        before = text[:m.start()].rstrip()
        if not before or before[-1] in ".?!:\n":
            continue
        out.add(w)
    return out


def _pair(left, right):
    return frozenset(left.split()), frozenset(right.split())


# hand-written opposite word groups: a question about one side must not reuse the answer to the other
OPPOSITES = [
    _pair("closest nearest closer nearer", "farthest furthest farther further"),
    _pair("first earliest", "last latest final"),
    _pair("before earlier", "after later"),
    _pair("more most greater greatest larger largest bigger biggest higher highest increase increases increased maximum",
          "less least fewer fewest smaller smallest lower lowest decrease decreases decreased minimum"),
    _pair("north northern", "south southern"),
    _pair("east eastern", "west western"),
    _pair("hot hotter hottest warm warmer warmest", "cold colder coldest cool cooler coolest"),
    _pair("boil boils boiling", "freeze freezes freezing frozen"),
    _pair("win wins won winner", "lose loses lost loser"),
    _pair("true", "false"),
    _pair("correct", "incorrect wrong"),
    _pair("positive", "negative"),
    _pair("add adds added plus sum", "subtract subtracts subtracted minus difference"),
    _pair("multiply multiplied times product", "divide divided quotient"),
    _pair("buy buys bought", "sell sells sold"),
    _pair("older oldest", "younger youngest"),
    _pair("taller tallest", "shorter shortest"),
    _pair("faster fastest", "slower slowest"),
    _pair("heavier heaviest", "lighter lightest"),
    _pair("built founded created", "destroyed collapsed demolished"),
    _pair("alive", "dead died"),
    _pair("male", "female"),
    _pair("mother mom", "father dad"),
    _pair("parent parents", "child children son daughter"),
    _pair("husband", "wife"),
]


def opposite_words(a, b):
    wa, wb = set(re.findall(r"[a-z]+", a.lower())), set(re.findall(r"[a-z]+", b.lower()))
    for left, right in OPPOSITES:
        la, ra, lb, rb = wa & left, wa & right, wb & left, wb & right
        if (la and not ra and rb and not lb) or (ra and not la and lb and not rb):
            return True
    return False


def guard_ok(a, b):
    return numbers(a) == numbers(b) and caps(a) == caps(b) and not opposite_words(a, b)


def verify_score(a, b):
    raw = np.array(verifier.predict([(a, b), (b, a)]), dtype=float)  # score both orders
    p = 1 / (1 + np.exp(-raw)) if (raw.min() < 0 or raw.max() > 1) else raw
    return float(p.max())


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
    if not guard_ok(prompt, cached_prompt):  # numbers or names differ: treat as a different question
        return None
    if verify_score(prompt, cached_prompt) < VERIFY_THRESHOLD:  # cross-encoder: not the same question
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