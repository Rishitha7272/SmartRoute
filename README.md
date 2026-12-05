# SmartRoute

![tests](https://github.com/Rishitha7272/SmartRoute/actions/workflows/tests.yml/badge.svg)

An LLM gateway that sits between an application and its language models and reduces cost and latency with three mechanisms:

1. an **exact-match cache** (Redis),
2. a **semantic cache** (Redis vector index, with a verification stage so it does not reuse answers for questions that only *look* similar), and
3. **cost-aware routing** between a small local model and a larger hosted one.

Every request is measured (tokens, latency, estimated cost, cache outcome) and exposed to **Prometheus** and **Grafana**.

This is a working prototype, evaluated on a 180-question benchmark. The project is as much about **measuring honestly** as about building: it includes negative results (a learned router that did not work well enough) and a cache failure that was found by testing and then fixed. Read [Limitations](#limitations) before relying on any number below.

---

## Contents

1. [Key results](#key-results)
2. [Architecture](#architecture)
3. [Models, hardware and cost model](#models-hardware-and-cost-model)
4. [Evaluation set and methodology](#evaluation-set-and-methodology)
5. [Build log: what was built and measured](#build-log-what-was-built-and-measured)
6. [All tests at a glance](#all-tests-at-a-glance)
7. [Quickstart](#quickstart)
8. [Repository layout](#repository-layout)
9. [Reproducing the results](#reproducing-the-results)
10. [Limitations](#limitations)
11. [Future work](#future-work)

---

## Key results

All routing numbers are on the **untouched test split (91 questions)**. Dollar figures are *estimates at list price* (the project runs on the free tier).

| Method | Accuracy (95% CI) | Sent to large model | Est. cost (91 questions) |
|---|---|---|---|
| Always small (Qwen3-1.7B, local) | 52.7% (42.9–63.7) | 0% | $0 |
| Always large (Gemini 3.5 Flash-Lite) | 83.5% (75.8–90.1) | 100% | $0.0186 |
| Random routing, same load as the rule router | 76.4% (68.1–84.6) | 77% | $0.0143 |
| **Rule router (this project)** | **79.1% (70.3–86.8)** | 77% | **$0.0121** |
| Oracle (cheats: reads the answer key) | 84.6% (76.9–91.2) | 32% | $0.0059 |

- The rule router is **35% cheaper** than always-large and **4.4 points less accurate** (95% CI of the difference: −8.8 to −1.1, so the loss is real).
- It is **not statistically better than random routing** at the same load (+2.7 points, CI −3.3 to +9.9).
- A perfect router could keep large-model accuracy while sending only 32% of questions to the large model. Closing that gap is the open problem (see [Step 7](#step-7-routing)).

Semantic cache on the **test split** (final configuration):

| Check | Result |
|---|---|
| Different questions wrongly sharing an answer | 0 / 75 |
| Reworded questions served from the cache | 16 / 16, all matched to the correct original |
| Math questions with one number changed served from the cache | 0 / 20 |
| Median latency | model call 0.7–1.4 s vs cache hit 0.01–0.06 s |

On a **fresh adversarial set** written before testing (20 natural paraphrases, 20 near-miss pairs): **15 / 20** paraphrases hit (75%) and **1 / 20** different questions was wrongly served (an opposite-word swap: "closest to" vs "farthest from").

> Zero failures in a small sample is not a zero failure rate. With 95% confidence, 0/75 means a false-hit rate of at most about 4%, and 0/20 means at most about 15%.

---

## Architecture

```mermaid
flowchart TD
    C["Client (curl, app)"] -->|"POST /chat"| G["FastAPI gateway"]
    G --> R{"tier = auto?"}
    R -->|yes| RR["Rule router: small or large"]
    R -->|no| T["Requested tier"]
    RR --> E["1. Exact cache (Redis)"]
    T --> E
    E -->|hit| OUT["Response + metadata"]
    E -->|miss| S["2. Semantic cache (Redis vector index)"]
    S -->|hit| OUT
    S -->|miss| M{"Route"}
    M -->|small| Q["Qwen3-1.7B via Ollama (local)"]
    M -->|large| GM["Gemini 3.5 Flash-Lite (API)"]
    Q --> ST["Store answer in both caches"]
    GM --> ST
    ST --> OUT
    G -.->|"/metrics"| P["Prometheus"]
    P --> GR["Grafana dashboard"]
```

### Request flow

1. **Route.** If `tier` is `auto`, the rule router chooses `small` or `large` from the prompt text. Otherwise the requested tier is used.
2. **Exact cache.** Key = SHA-256 of `tier + whitespace-normalized prompt`. Hit → return instantly. (Answers cut off by the token limit are never cached.)
3. **Semantic cache.** The prompt is embedded (`all-MiniLM-L6-v2`, 384 dimensions, normalized) and the nearest cached prompt for the same tier is fetched from a Redis HNSW index (cosine distance). A candidate is accepted only if **all three checks** pass:
   1. cosine similarity ≥ **0.85**;
   2. **guard:** the numbers match *and* the capitalized words (names, units, Roman numerals) match;
   3. **verification:** a cross-encoder (`cross-encoder/quora-distilroberta-base`, scored in both orders, taking the higher) says the two prompts are the same question, score ≥ **0.2**.
4. **Model call** on a miss: small = local Qwen3-1.7B (Ollama, temperature 0); large = Gemini 3.5 Flash-Lite (REST, free tier, paced and retried).
5. **Respond** with the answer plus `route`, `cache` (`miss` / `hit` / `semantic_hit`), `latency_s`, `cost_usd`, `saved_cost_usd`, token counts, and for semantic hits the `similarity` and `matched_prompt`.
6. **Record metrics** (below).

### Components

| Component | File | Role |
|---|---|---|
| Gateway | `main.py` | FastAPI app, request flow, Prometheus metrics |
| Large model client | `large.py` | Gemini REST client, rate-limit pacing, retries |
| Exact cache | `cache.py` | Redis key/value with TTL (1 hour) |
| Semantic cache | `semcache.py` | Redis vector index, guard, cross-encoder verification |
| Router | `router.py` | Rule-based small/large decision |
| Monitoring | `monitoring/` | Prometheus config, Grafana dashboard JSON |

### Observability

The gateway publishes counters and a histogram at `/metrics` with only low-cardinality labels (`route` = small/large, `cache` = miss/hit/semantic_hit). Prometheus scrapes every 5 s; Grafana (auto-provisioned in the Docker setup) shows:

| Panel | Meaning |
|---|---|
| Requests per minute by cache outcome | Traffic shape |
| Cache hit rate | Exact + semantic hits / all requests |
| Total requests | Count in the selected window |
| Spend (USD, estimated) | Estimated cost of model calls that happened |
| Spend avoided by cache | Estimated cost of calls the cache made unnecessary |
| Requests: small vs large | Router split |
| Latency p50 / p95 by cache outcome | Typical and tail latency |
| Model time avoided by cache | Seconds of model waiting removed |
| Tokens per minute (route, direction) | Token volume |

![Dashboard](docs/dashboard.png)

---

## Models, hardware and cost model

- **Hardware:** MacBook Air (Apple Silicon), 16 GB RAM, running everything (gateway, Redis, Prometheus, Grafana and the local model) on one laptop.
- **Small model:** Qwen3-1.7B through Ollama (`think: false`, temperature 0, 400 max tokens). A Qwen3-4B was tried and dropped because it ignored `think: false` and produced very long reasoning (4,202 tokens for a trivial coding question).
- **Large model:** Gemini 3.5 Flash-Lite through the free tier (5 requests/minute, so calls are paced 12.5 s apart with retries).
- **Cost model (simulated):** the small local model counts as **$0 cash** (electricity and hardware are not counted). The large model is priced at Gemini 3.5 Flash-Lite's list price, **$0.30 per 1M input tokens and $2.50 per 1M output tokens** (output includes thinking tokens). Because the project runs on the free tier, no money was actually spent; the dollar figures show what the same traffic would cost on a paid plan.
- **Prompt wording matters a lot.** For math, asking for "only the number" gave **0%** accuracy on the small model; asking it to "solve step by step, briefly, end with `Final answer: <number>`" gave **80.9%**. All benchmark prompts are therefore type-specific templates (see `run_baseline.py`).

---

## Evaluation set and methodology

- **180 questions** in `files/eval_final.jsonl`, from public benchmarks: **MMLU** (multiple choice, many subjects including law and medicine), **GSM8K** (grade-school math), **HumanEval** (coding, graded by running unit tests in a subprocess with a 10 s timeout), **TruthfulQA** (open-ended, designed to trip models up).
- **30 paraphrase rows** (reworded duplicates) are kept in the same split as their originals, so the cache is never tested on a paraphrase whose original was in the other split.
- **Tune / test split** (decided once, before any routing work):

| Category | Tune | Test |
|---|---|---|
| Coding | 18 | 20 |
| Multiple choice | 23 | 25 |
| Math | 25 | 22 |
| Open-ended | 23 | 24 |
| **Total** | **89** | **91** |

- **Tune** was used for every design decision (thresholds, router rules, filters). **Test** was used for the final numbers only. Where a choice was made after looking at tune-split mistakes, this is stated.
- **Grading:** multiple choice by answer letter, math by the last number, coding by unit tests. Open-ended answers are graded by an **LLM judge** (Gemini sees the question, the reference answer and the candidate, and answers CORRECT or INCORRECT at temperature 0). Judge verdicts were spot-checked by eye on 8 examples.
- **Router evaluation replays stored answers.** The routing benchmark takes each question's *already-recorded* small-model and large-model answers and applies the router's decision offline. It does not re-run every question through the live gateway.
- **Confidence intervals** are 95% bootstrap intervals (5,000 resamples) over test questions.

---

## Build log: what was built and measured

### Steps 1–5: foundations

1. **Gateway skeleton** (FastAPI, local small model).
2. **Evaluation set** (above), with tune/test split and unit tests for the coding questions.
3. **Baselines:** the small and large model on all 180 questions.
4. **Large model in the gateway** (Gemini REST client with pacing and retries; retries on HTTP 429/5xx).
5. **Exact-match cache** in Redis (SHA-256 key, whitespace-normalized, TTL 1 hour).

Baseline accuracy on the tune split (89 graded questions): small 51.7%, large 89.9%. By category:

| Category | n | Small | Large | Questions that need the large model |
|---|---|---|---|---|
| Coding | 18 | 39% | 94% | 10 |
| Multiple choice | 23 | 48% | 100% | 12 |
| Math | 25 | 88% | 96% | 2 |
| Open-ended | 23 | 26% | 70% | 10 |

### Step 6: semantic cache

**6a. Threshold experiment** (`analyze_threshold.py`, no model calls). The 30 paraphrases were compared with their originals, each question with its closest *different* question, and math questions with their first number raised by 1:

| Threshold | Paraphrases caught | False hit: closest different question | False hit: number changed |
|---|---|---|---|
| 0.80 | 100% | 1.3% | 100% |
| **0.85** | **100%** | **1.3%** | **100%** |
| 0.90 | 96.7% | 1.3% | 100% |
| 0.95 | 53.3% | 0.0% | 95% |

Findings: **0.85** is the highest threshold that still catches every paraphrase. More importantly, a one-digit change leaves the wording almost identical, so *no threshold can separate "same question, different number" from a true paraphrase*. A threshold alone would serve wrong math answers. This motivated a number guard.

**6b. Redis vector index and gateway integration.** An HNSW index (384 dimensions, cosine) over Redis hashes; lookup runs after the exact cache misses, filtered by tier, and a hit returns `cache: "semantic_hit"` with its similarity and matched prompt. Along the way: `FLUSHALL` also deletes the search index, so the index is recreated on demand; and the Redis 8 client returns results as a dictionary rather than a list.

**6c. Benchmark** (`bench_cache.py`, three phases through the live gateway):

| Phase | Checks | Tune split (first version) |
|---|---|---|
| 1 | Distinct questions wrongly sharing an answer | 0 / 75 |
| 2 | Reworded questions that hit, and match their own original | 14 / 14 |
| 3 | Math with one number changed served from the cache | 0 / 20 |
| Latency | Median model call vs cache hit | 0.79 s vs 0.01 s |

**Post-hoc test: swapped details (9d).** The benchmark's "different questions" were mostly unrelated to each other, which flatters the cache. A harder test used 20 pairs that differ by a single name, unit or detail (`entity_test.py`). **3 / 20** were wrongly served:

| Pair | Similarity | Why it got through |
|---|---|---|
| World War I vs World War II | 0.858 | The guard only compared digits ("I" vs "II" are letters) |
| Berlin Wall fell vs built | 0.881 | One verb changes the question; the rest is identical |
| Freezing point in Fahrenheit vs Celsius | 0.921 | A unit swap with nearly identical wording |

Raising the threshold cannot fix this (the Celsius pair scores higher than many genuine paraphrases).

**The fix (9e):** two extra checks after the similarity search, both in `semcache.py`:

- **Guard:** numbers *and* capitalized words (names, units, Roman numerals) must match. Sentence-opening words are ignored (an early version wrongly blocked 11 of 14 real paraphrases because it treated words like "What" after a colon as names).
- **Cross-encoder verification:** a small model that reads both questions together and judges whether they are duplicates. It catches differences a word list cannot see (fell/built, gold/silver). Scored in both orders because it is order-sensitive.

Development experiment (`verify_experiment.py`): the two checks are complementary. The guard alone let 5 swaps through, the cross-encoder alone let 2 through, and **together 0 of 20** with 92.9% of paraphrases kept. The cross-encoder threshold was lowered from 0.5 to 0.2 after two legitimate paraphrases scored 0.30–0.40 (both begin with an instruction prefix added when the eval set was generated).

**Verification on unseen data:**

| Test | Result |
|---|---|
| Cache benchmark, **test** split, final filters | 0/75, **16/16**, 0/20 |
| **Fresh** set of 20 reworded + 20 near-miss pairs, written before testing and run once (`fresh_test.py`) | **15/20** hits, **1/20** wrongly served |

The one failure is an **opposite-word swap** ("closest to the Sun" vs "farthest from the Sun"). The five missed paraphrases use very different vocabulary ("How fast does light travel?" for "speed of light"), probably below the 0.85 similarity cutoff. This is documented, not tuned away: tuning further against a set this small would only overfit.

### Step 7: routing

**7a. Baselines and ceiling** (`router_eval.py`, tune split). The *oracle* is an imaginary router that reads the answer key: it uses the small model when it is right, the large model when only that is right, and the small model when both are wrong.

| Router | Accuracy | Sent to large |
|---|---|---|
| Always small | 51.7% | 0% |
| Random, same load as oracle | 66.3% | 38% |
| Oracle | 89.9% | 38% |
| Always large | 89.9% | 100% |

A perfect router matches always-large while paying for only 38% of questions, so there is real room for routing. Accuracy alone is misleading here: each method must be read together with how many questions it sends to the expensive model.

**7b. Rule router** (`router.py`, `tier: "auto"`). Hand-written rules on the prompt text: code markers → large; multiple-choice shape (option lines, `A.`, a printed list or dict of choices) → large; digits plus a math word ("how many", "total", "cost", ...) → small; anything unrecognized → **large** (a wrong "small" costs a wrong answer; a wrong "large" costs only money). On the tune split (before the multiple-choice fix below) it scored 85.4% at 70% sent to large, against 78.3% for random at the same load.

**7c. Learned router (negative result).** Goal: close the gap between the rule router and the oracle by *learning* when the small model will fail. All results are cross-validated and reported as **AUC inside each question type** (0.5 = coin flip). Pooled AUC is misleading because it mostly measures "math is easier than MMLU".

| Sub-step | What was done | Result |
|---|---|---|
| 7c-1 | Collected 450 new MMLU and GSM8K questions (none from the eval set) labeled with whether the small model got them right (`collect_train.py`) | Small model correct: MMLU 53.3%, GSM8K 72.0% |
| 7c-2 | Predict failure from the question's sentence embedding (`train_router.py`) | AUC **0.54–0.55** within category: barely above chance. Higher model complexity made it worse (overfitting) |
| A | Stronger regularization and hand-made features (length, digits, negation words) (`train_router2.py`) | Still **0.48–0.55**: not a tuning mistake |
| B | Use the small model's own confidence: token probabilities via Ollama logprobs (`collect_conf.py`, `conf_curve.py`) | Individual signals AUC 0.56–0.67 (best: first-token confidence on MMLU 0.605, mean confidence on GSM8K 0.666). Even the small model's **most confident 20%** of answers were right only 67% (MMLU) and 80% (GSM8K) of the time, versus ~95–100% for the large model: a confidence cascade would lose too much accuracy |
| Learning curve | Do more data or fewer features help? (`learning_curve.py`) | Both helped a little (PCA-16: 0.574 vs 0.559 for full embeddings; embeddings + confidence best) |
| More data | Collected 1,500 more questions in a single pass that records both the label and the confidence signals (`collect_more.py`, 1,950 total); learning curve again (`learning_curve2.py`) | Best AUC **0.651** at 1,550 training questions, and **flattening**: doubling from 720 to 1,550 added only 0.015 |

**Conclusion of 7c.** Sentence embeddings capture what a question is *about*, not how hard it is for this model, and a 1.7B model is often confidently wrong, so neither the question text nor the model's confidence predicts its mistakes well. At AUC ≈ 0.65 a learned router would beat a random one by only about 2 accuracy points inside a category, which does not justify the added complexity (the small model must answer first, plus a classifier to maintain). The rule router, which exploits the one thing that *is* predictable (grade-school math suits the small model, most other types do not), stays as the router. This does **not** show that learned routers fail in general: only one small model, two question types and up to ~2,000 examples were tested.

**7d. Tighten the rule router.** Two multiple-choice questions had been sent to the small model because they contained numbers and words like "total". Adding the "multiple-choice shape" check sends every multiple-choice question in the eval set to large. (The rules were tuned after looking at tune-split mistakes, so the tune score is slightly optimistic. The test numbers above are clean.)

### Step 8: observability

Prometheus metrics in the gateway, Prometheus scraping every 5 s, Grafana dashboard imported from `monitoring/grafana_dashboard.json`. A scripted 19-request demo (`traffic.py`: math and general questions, each asked, reworded, and repeated) produced a 63% cache hit rate, with cache hits near 0.001–0.05 s and misses 0.3–8 s.

A bug found on the way: Prometheus's `increase()` ignores the first count of each *new* label combination, so totals read 13 instead of 19. The fix is to create every label combination at zero when the gateway starts; totals then matched exactly (32 = 13 + 19 across two runs). Note: the latency histogram has coarse buckets (30 s and 60 s), so tail percentiles are approximate; one 34.7 s outlier (a Gemini retry on the free tier) showed up as a p95 of about 50 s.

### Step 9: final tests

| Sub-step | What | Where |
|---|---|---|
| 9a | Judge the 24 open-ended **test** answers for each model (Gemini as judge, same prompt as for tune) | `judge.py <small\|large> test` |
| 9b | Final routing benchmark on the **test** split with bootstrap confidence intervals | `final_benchmark.py` (results in [Key results](#key-results)) |
| 9c | Cache benchmark on the **test** split | `bench_cache_test.py` |
| 9d | Swapped-detail pairs (found 3/20 failures) | `entity_test.py`, `pairs_dev.py` |
| 9e | Guard + cross-encoder verification, then a fresh unbiased test | `verify_experiment.py`, `why_missed.py`, `fresh_test.py` |

Per-category accuracy on the test split:

| Category | n | Small | Large | Rule router |
|---|---|---|---|---|
| Coding | 20 | 55% | 95% | 95% |
| Multiple choice | 25 | 52% | 92% | 92% |
| Math | 22 | 73% | 95% | 77% |
| Open-ended | 24 | 33% | 54% | 54% |

All of the router's cost saving *and* all of its accuracy loss come from math, the only category it sends to the small model. Math answers are long step-by-step text, so a third of the questions produce 35% of the cost. The small model scored 88% on tune math but 73% on test math, which is typical regression on a small sample.

---

## All tests at a glance

| # | Test | Script | Split | Result |
|---|---|---|---|---|
| 1 | Similarity threshold study | `analyze_threshold.py` | all | 0.85 chosen; number-change problem found |
| 2 | Cache benchmark (3 phases) | `bench_cache.py` | tune | 0/75, 14/14, 0/20 |
| 3 | Swapped-detail pairs | `entity_test.py` | dev | 3/20 wrong before the fix; 0/20 after |
| 4 | Guard vs cross-encoder experiment | `verify_experiment.py`, `why_missed.py` | dev | Together: 0/20 swaps, 92.9% paraphrases kept |
| 5 | Cache benchmark, final filters | `bench_cache_test.py` | **test** | 0/75, 16/16, 0/20 |
| 6 | Fresh adversarial pairs | `fresh_test.py` | fresh | 15/20 hits, 1/20 wrong |
| 7 | Baselines per category | `run_baseline.py`, `grade.py`, `judge.py`, `overlap.py` | tune + test | see tables above |
| 8 | Router ceiling and baselines | `router_eval.py`, `router_score.py` | tune | oracle 89.9% at 38%; rule 85.4% at 70% |
| 9 | Embedding-based router | `train_router.py`, `train_router2.py` | cross-val | AUC ≈ 0.55 |
| 10 | Confidence-based router | `collect_conf.py`, `conf_curve.py` | cross-val | AUC 0.56–0.67; not enough |
| 11 | Learning curves, 450 → 1,950 questions | `learning_curve.py`, `collect_more.py`, `learning_curve2.py` | cross-val | best AUC 0.651, flattening |
| 12 | **Final routing benchmark** | `final_benchmark.py` | **test** | rule 79.1% at −35% cost |
| 13 | Dashboard demo | `traffic.py` + Grafana | demo | 63% hit rate, counts reconcile |

---

## Quickstart

### Option A: Docker (recommended)

One command starts the gateway, Redis (with vector search), Prometheus and Grafana, already wired together. The Grafana dashboard and Prometheus data source are provisioned automatically, so there is nothing to import by hand.

**Prerequisites:** [Docker Desktop](https://www.docker.com/products/docker-desktop/), [Ollama](https://ollama.com) (the small model runs on your machine, outside Docker), and a free [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/Rishitha7272/SmartRoute.git
cd SmartRoute

ollama pull qwen3:1.7b                              # keep Ollama running
printf 'GEMINI_API_KEY=your-key-here\n' > .env      # never commit this file

docker compose up --build
```

The first build takes several minutes (it downloads PyTorch and both embedding models into the image); later starts take seconds. Use `docker compose up -d` to run in the background and `docker compose down` to stop.

| Service | URL |
|---|---|
| Gateway (`POST /chat`) | http://localhost:3000 |
| Prometheus (check **Status → Targets**) | http://localhost:9090 |
| Grafana dashboard (`admin` / `admin`) | http://localhost:3001 |

Send a request:

```bash
curl -s localhost:3000/chat -H 'content-type: application/json' \
  -d '{"prompt":"Why is the sky blue?","tier":"auto"}'
```

`tier` is `auto` (the router decides), `small`, or `large`. The response includes `route`, `cache` (`miss`, `hit` or `semantic_hit`), `latency_s`, `cost_usd`, `saved_cost_usd` and token counts. Send the same or a reworded question again to see a cache hit, then run `python3 traffic.py` (19 scripted requests) and watch the dashboard fill in.

### Try it: see caching and routing

```bash
ask() { curl -s localhost:3000/chat -H 'content-type: application/json' -d "{\"prompt\":\"$1\",\"tier\":\"${2:-auto}\"}" | python3 -m json.tool; }

ask "Why is the sky blue?"        # cache: miss, route: large
ask "Why is the sky blue?"        # cache: hit, ~0.01 s
ask "A shop sells 12 pencils at 5 rupees each. What is the total cost?"   # route: small
ask "A shop sells 13 pencils at 5 rupees each. What is the total cost?"   # cache: miss (one number changed)
```

| Field | Meaning |
|---|---|
| `route` | `small` (local Qwen) or `large` (Gemini): the routing decision |
| `cache` | `miss`, `hit` (exact repeat) or `semantic_hit` (reworded repeat) |
| `similarity`, `matched_prompt` | on a semantic hit: how close, and which earlier question was reused |
| `latency_s`, `cost_usd`, `saved_cost_usd` | time, estimated cost paid, estimated cost the cache avoided |

Reset the cache with `docker compose exec redis redis-cli FLUSHALL`.


### Use it from any OpenAI client

SmartRoute also exposes an OpenAI-compatible API, so an existing app can use it by changing the base URL. Caching, routing and metrics all apply.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:3000/v1", api_key="anything")
r = client.chat.completions.create(
    model="auto",   # "auto" = router decides; "small" / "large" force a tier
    messages=[{"role": "user", "content": "Why is the sky blue?"}],
)
print(r.choices[0].message.content)
print(r.model_extra["smartroute"])   # route, cache, latency_s, cost_usd, saved_cost_usd, ...
```

Endpoints: `POST /v1/chat/completions` and `GET /v1/models`. Routing and cache outcome are also returned as response headers (`X-SmartRoute-Route`, `X-SmartRoute-Cache`). `stream: true` is accepted, but the whole answer arrives as a single chunk. Client `system` messages are ignored, because the gateway uses its own system prompt. Any model name other than `small` or `large` is treated as `auto`.


How the containers fit together:

| Container | Image | Notes |
|---|---|---|
| `gateway` | built from `Dockerfile` | reads `.env`; reaches Redis at `redis:6379` and Ollama at `host.docker.internal:11434` |
| `redis` | `redis:8` | Redis 8 includes the query engine used for vector search |
| `prometheus` | `prom/prometheus` | scrapes `gateway:3000/metrics/` every 5 s (`monitoring/prometheus.docker.yml`) |
| `grafana` | `grafana/grafana` | provisioned from `monitoring/grafana/provisioning/` and `monitoring/grafana_dashboard.docker.json`; anonymous viewing and embedding are enabled for local use |

The two environment variables `REDIS_HOST` (default `localhost`) and `OLLAMA_URL` (default `http://localhost:11434`) are how the same code runs both inside and outside Docker.

### Option B: run without Docker

**Prerequisites:** Python 3.11, Ollama, Redis **8 or newer**, a Gemini API key.

```bash
git clone https://github.com/Rishitha7272/SmartRoute.git
cd SmartRoute
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

ollama pull qwen3:1.7b
brew install redis && redis-server        # in its own terminal

printf 'GEMINI_API_KEY=your-key-here\n' > .env   # never commit this file

uvicorn main:app --port 3000              # first start downloads the embedding models
```

Optional dashboard without Docker:

```bash
brew install prometheus grafana
prometheus --config.file=monitoring/prometheus.yml --storage.tsdb.path=monitoring/data     # terminal 2
GF_SERVER_HTTP_PORT=3001 grafana server --homepath "$(brew --prefix grafana)/share/grafana"  # terminal 3
```

Open http://localhost:3001, log in (`admin` / `admin`), add a Prometheus data source at `http://localhost:9090`, then **Dashboards → New → Import** and upload `monitoring/grafana_dashboard.json`.

---

## Repository layout

```
main.py                    gateway (FastAPI), request flow, Prometheus metrics
large.py                   Gemini client with pacing and retries
cache.py                   exact-match cache (Redis)
semcache.py                semantic cache: vector index, guard, cross-encoder verification
router.py                  rule router
Dockerfile                 gateway image (Python 3.11, dependencies, both models baked in)
docker-compose.yml         gateway + Redis 8 + Prometheus + Grafana
monitoring/                prometheus.yml (local), prometheus.docker.yml, grafana_dashboard.json,
                           grafana_dashboard.docker.json, grafana/provisioning/ (data source, dashboard loader)
files/eval_final.jsonl     the 180-question benchmark
run_baseline.py grade.py judge.py overlap.py      baselines, grading, LLM judge
router_eval.py router_score.py final_benchmark.py routing evaluation
bench_cache.py bench_cache_test.py entity_test.py fresh_test.py pairs_dev.py
verify_experiment.py why_missed.py                cache verification experiments
collect_train.py collect_conf.py collect_more.py  router training data
experiments/               learned-router experiments (negative results)
traffic.py                 demo traffic for the dashboard
```

Large result files (`files/preds_*`, `graded_*`, `judged_*`, `train*`) are not committed because they take model quota or hours of compute to regenerate; the scripts recreate them.

---

## Reproducing the results

Scripts expect the repository root as the working directory and the gateway running on port 3000 (with Docker this is the default; without Docker, start it **without** `--reload` during benchmarks, so saving a file cannot restart it mid-run).

Some scripts (`entity_test.py`, `verify_experiment.py`) talk to Redis directly from your machine. With Docker, publish Redis's port by adding `ports: ["6379:6379"]` to the `redis` service in `docker-compose.yml` (stop any local Redis first). Run the experiment scripts in a virtualenv with `pip install -r requirements-experiments.txt`. Where a command below says `redis-cli FLUSHALL`, use `docker compose exec redis redis-cli FLUSHALL` when running in Docker.

```bash
python3 run_baseline.py small && python3 run_baseline.py large   # answers for all 180 questions
python3 grade.py small && python3 grade.py large                 # auto-grade MCQ, math, code
python3 judge.py small tune && python3 judge.py large tune       # open-ended, tune split
python3 judge.py small test && python3 judge.py large test       # open-ended, test split
python3 final_benchmark.py                                       # routing results (test split)

redis-cli FLUSHALL && python3 bench_cache_test.py                # cache benchmark (test split)
redis-cli FLUSHALL && python3 fresh_test.py                      # fresh adversarial pairs
```

The large-model runs use the Gemini free tier (500 requests/day); results are resumable.

---

## Limitations

- **Small benchmark.** 91 test questions across four categories, from public benchmarks (MMLU, GSM8K, HumanEval, TruthfulQA), not real traffic. Confidence intervals are wide: the rule router's advantage over random routing is **not statistically established**.
- **Routing was evaluated offline.** It replays stored answers; the routed system was not re-run end to end through the live gateway on the 91 questions.
- **Benchmark prompts are templated per question type.** The gateway forwards raw prompts, so real accuracy depends on how users phrase things (accuracy on math went from 0% to 80.9% with a wording change alone).
- **Open-ended grading uses Gemini to judge Gemini.** This may favor Gemini's own answers, and the judge is strict on hedged answers, so the large model's open-ended score (54% on test) is probably an underestimate. Only 8 verdicts were spot-checked by hand.
- **The rule router is a baseline.** It was tuned after looking at tune-split mistakes and only knows the question shapes in this eval set. It saves cost only on math-like questions.
- **The learned router did not work** with a 1.7B small model (see Step 7c). This is a finding about this setup, not about learned routers in general.
- **The semantic cache is not perfect.** It wrongly served 1 of 20 fresh near-miss pairs (an opposite-word swap such as closest/farthest) and hit only 15 of 20 naturally reworded questions. It is safest for repeated or lightly reworded questions. The guard knows about numbers, names and units, not about antonyms, negation, or spelled-out numbers.
- **Costs are estimates.** The project uses the free tier; dollar figures apply Gemini 3.5 Flash-Lite list prices to measured tokens. The local model counts as $0 (electricity and hardware excluded).
- **Latency varies.** Cache and model latencies differ between runs with machine load; the free tier adds rate-limit pauses and occasional multi-retry outliers (one request took 34.7 s).
- **Dashboard tested only with scripted traffic** of a few dozen requests. The hit rate shown depends entirely on how repetitive the traffic is. The latency histogram has coarse buckets, so tail percentiles are approximate.
- **Prototype scope.** Single node, no authentication, no streaming, no multi-tenant isolation, a fixed 1-hour cache TTL, and a custom `/chat` API rather than an OpenAI-compatible one.

---

## Future work

- Repeat the router experiments with a **stronger local model (4–8B)**, whose mistakes may be easier to detect. A Qwen3-4B was tried early and dropped (it ignored `think: false`), so this needs a model or prompt setup that keeps answers short.
- Add an **antonym / negation guard** (closest–farthest, first–last, more–less) and spelled-out numbers, and re-measure on a fresh pair set.
- Collect a larger, more varied benchmark, ideally with real traffic, and run the routed system end to end through the live gateway.
- Validate the LLM judge against a second judge model or human labels.
- OpenAI-compatible endpoint (`/v1/chat/completions`), a web interface with the embedded dashboard, and running Ollama inside the compose stack as well.