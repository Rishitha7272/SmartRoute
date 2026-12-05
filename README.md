# SmartRoute

![tests](https://github.com/Rishitha7272/SmartRoute/actions/workflows/tests.yml/badge.svg)

An LLM gateway that sits between an application and its language models and cuts cost and latency with three mechanisms:

1. an **exact-match cache** (Redis),
2. a **semantic cache** (Redis vector index plus a verification stage, so it does not reuse answers for questions that only *look* similar), and
3. **cost-aware routing** between a small local model and a larger hosted one.

Every request is measured (tokens, latency, estimated cost, cache outcome) and exported to **Prometheus** and **Grafana**. An **OpenAI-compatible API** lets existing apps use it by changing one URL.

It is a working prototype evaluated on a 180-question benchmark. The project is as much about **measuring honestly** as building: it includes a negative result (a learned router that did not work) and a cache failure that was found by testing and then fixed. See [Limitations](#limitations).

![Dashboard](docs/dashboard.png)

---

## Key results

Routing numbers are on the **untouched test split (91 questions)**. Dollar figures are *estimates at list price* (the project runs on the free tier).

| Method | Accuracy (95% CI) | Sent to large model | Est. cost (91 questions) |
|---|---|---|---|
| Always small (Qwen3-1.7B, local) | 52.7% (42.9–63.7) | 0% | $0 |
| Always large (Gemini 3.5 Flash-Lite) | 83.5% (75.8–90.1) | 100% | $0.0186 |
| Random routing, same load as the rule router | 76.4% (68.1–84.6) | 77% | $0.0143 |
| **Rule router (this project)** | **79.1% (70.3–86.8)** | 77% | **$0.0121** |
| Oracle (cheats: reads the answer key) | 84.6% (76.9–91.2) | 32% | $0.0059 |

- The rule router is **35% cheaper** than always-large and **4.4 points less accurate** (95% CI of the difference −8.8 to −1.1, so the loss is real).
- It is **not statistically better than random routing** at the same load (+2.7 points, CI −3.3 to +9.9).
- A perfect router could keep large-model accuracy while sending only 32% of questions to the large model. Closing that gap is the open problem (see [Step 7](#step-7-routing)).

Semantic cache:

| Check | Result |
|---|---|
| Different questions wrongly sharing an answer (test split) | 0 / 75 |
| Reworded questions served from the cache (test split) | 16 / 16, all matched to the correct original |
| Math questions with one number changed served from the cache | 0 / 20 |
| Fresh near-miss pairs wrongly served (20, before opposite-word guard) | 1 / 20 (closest vs farthest) |
| Fresh swap pairs wrongly served (12, after guard): rule exists / no rule | 0 / 6 and 1 / 6 |
| Median latency (Docker): model call vs cache hit | 0.83 s vs 0.12 s |

> Zero failures in a small sample is not a zero failure rate: with 95% confidence, 0/75 means a false-hit rate of at most about 4%, and 0/20 at most about 15%.

---

## Architecture

```mermaid
flowchart TD
    C["Client (curl, OpenAI SDK, app)"] -->|"POST /chat or /v1/chat/completions"| G["FastAPI gateway"]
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

**Request flow**

1. **Route.** With `tier: auto` the rule router picks `small` or `large` from the prompt text; otherwise the requested tier is used.
2. **Exact cache.** Key = SHA-256 of `tier + whitespace-normalized prompt`. Answers cut off by the token limit are never cached.
3. **Semantic cache.** The prompt is embedded (`all-MiniLM-L6-v2`, 384 dimensions) and the nearest cached prompt for the same tier is fetched from a Redis HNSW index (cosine). It is accepted only if **all three checks** pass:
   1. cosine similarity ≥ **0.85**;
   2. **guard:** numbers (digits and spelled-out), capitalized words (names, units, Roman numerals) match, and the two prompts do not use opposite words (closest/farthest, first/last, ...);
   3. **verification:** a cross-encoder (`cross-encoder/quora-distilroberta-base`, scored in both orders, higher taken) says they are the same question, score ≥ **0.2**.
4. **Model call** on a miss: small = local Qwen3-1.7B (Ollama, temperature 0); large = Gemini 3.5 Flash-Lite (REST, free tier, paced and retried).
5. **Respond** with the answer plus `route`, `cache` (`miss` / `hit` / `semantic_hit`), `latency_s`, `cost_usd`, `saved_cost_usd`, token counts, and for semantic hits `similarity` and `matched_prompt`.

**Observability.** Counters and a histogram at `/metrics` with low-cardinality labels (`route`, `cache`). Prometheus scrapes every 5 s; the Grafana dashboard (auto-provisioned in Docker) shows requests per minute by cache outcome, hit rate, total requests, spend and spend avoided by the cache, small-vs-large split, p50/p95 latency by outcome, model time avoided, and tokens per minute.

---

## Models and cost model

- **Hardware:** MacBook Air (Apple Silicon), 16 GB RAM, running everything on one laptop.
- **Small model:** Qwen3-1.7B through Ollama (`think: false`, temperature 0, 400 max tokens). Qwen3-4B was tried and dropped: it ignored `think: false` and produced 4,202 tokens of reasoning for a trivial coding question.
- **Large model:** Gemini 3.5 Flash-Lite on the free tier (5 requests/minute, so calls are paced 12.5 s apart, with retries).
- **Cost model (simulated):** the local model counts as **$0 cash** (electricity and hardware excluded). The large model is priced at list price, **$0.30 per 1M input and $2.50 per 1M output tokens** (output includes thinking tokens). No money was actually spent; the figures show what the same traffic would cost on a paid plan.
- **Prompt wording matters a lot.** For math, asking the small model for "only the number" gave **0%** accuracy; "solve step by step, briefly, end with `Final answer: <number>`" gave **80.9%**. All benchmark prompts are therefore type-specific templates (`run_baseline.py`).

---

## Evaluation set and methodology

- **180 questions** (`files/eval_final.jsonl`) from public benchmarks: **MMLU** (multiple choice), **GSM8K** (math), **HumanEval** (coding, graded by running unit tests with a 10 s timeout), **TruthfulQA** (open-ended).
- **30 paraphrase rows** (reworded duplicates) stay in the same split as their originals, so the cache is never tested on a paraphrase whose original is in the other split.
- **Tune / test split**, decided once before any routing work:

| Category | Tune | Test |
|---|---|---|
| Coding | 18 | 20 |
| Multiple choice | 23 | 25 |
| Math | 25 | 22 |
| Open-ended | 23 | 24 |
| **Total** | **89** | **91** |

- **Tune** was used for every design decision; **test** only for final numbers. Where a choice was made after looking at tune-split mistakes, this is stated.
- **Grading:** multiple choice by letter, math by last number, coding by unit tests, open-ended by an **LLM judge** (Gemini sees question, reference and candidate and answers CORRECT/INCORRECT at temperature 0; 8 verdicts spot-checked by hand).
- **Router evaluation replays stored answers** offline (each question's recorded small and large answers plus the router's decision); it does not re-run questions through the gateway.
- **Confidence intervals:** 95% bootstrap (5,000 resamples) over test questions.

---

## Build log

### Steps 1–5: foundations

Gateway skeleton (FastAPI + local model) → 180-question eval set with tune/test split → baselines for both models → Gemini client in the gateway (pacing, retries on 429/5xx) → exact cache in Redis (1 h TTL). Baseline accuracy on the tune split (89 questions): small 51.7%, large 89.9%.

| Category | n | Small | Large | Questions that need the large model |
|---|---|---|---|---|
| Coding | 18 | 39% | 94% | 10 |
| Multiple choice | 23 | 48% | 100% | 12 |
| Math | 25 | 88% | 96% | 2 |
| Open-ended | 23 | 26% | 70% | 10 |

### Step 6: semantic cache

**6a. Threshold study** (`analyze_threshold.py`, no model calls): 30 paraphrases vs originals, each question vs its closest *different* question, and math questions with the first number raised by 1.

| Threshold | Paraphrases caught | False hit: closest different question | False hit: number changed |
|---|---|---|---|
| 0.80 | 100% | 1.3% | 100% |
| **0.85** | **100%** | **1.3%** | **100%** |
| 0.90 | 96.7% | 1.3% | 100% |
| 0.95 | 53.3% | 0.0% | 95% |

**0.85** is the highest threshold that still catches every paraphrase. More importantly, a one-digit change leaves the wording almost identical, so *no threshold can separate "same question, different number" from a paraphrase*. A threshold alone would serve wrong math answers, which motivated a number guard.

**6b. Redis vector index.** HNSW index (384 dimensions, cosine) over Redis hashes, filtered by tier. Two things found on the way: `FLUSHALL` also deletes the search index (so it is recreated on demand), and the Redis 8 client returns search results as a dictionary, not a list.

**9d. Harder test: swapped details** (`entity_test.py`). The benchmark's "different questions" were mostly unrelated, which flatters the cache. 20 pairs that differ by one name, unit or detail gave **3/20 wrong hits**:

| Pair | Similarity | Why it got through |
|---|---|---|
| World War I vs World War II | 0.858 | The guard only compared digits |
| Berlin Wall fell vs built | 0.881 | One verb changes the meaning; the rest is identical |
| Freezing point in Fahrenheit vs Celsius | 0.921 | Unit swap with nearly identical wording |

Raising the threshold cannot fix this (the Celsius pair scores higher than many real paraphrases).

**9e. The fix: two checks after the similarity search** (`semcache.py`):

- **Guard:** numbers *and* capitalized words must match; sentence-opening words are ignored (an early version blocked 11 of 14 real paraphrases by treating "What" after a colon as a name).
- **Cross-encoder verification:** reads both questions together and judges whether they are duplicates; catches what a word list cannot (fell/built, gold/silver).

The checks are complementary (`verify_experiment.py`): guard alone let 5 swaps through, cross-encoder alone 2, **together 0/20** with 92.9% of paraphrases kept. The cross-encoder threshold went from 0.5 to 0.2 after two legitimate paraphrases scored 0.30–0.40.

| Verification on unseen data | Result |
|---|---|
| Cache benchmark, **test** split, final filters (`bench_cache_test.py`) | 0/75, **16/16**, 0/20 |
| **Fresh** set (20 reworded + 20 near-miss pairs, written before testing, run once: `fresh_test.py`) | **15/20** hits, **1/20** wrongly served |

The one failure was an **opposite-word swap** ("closest to the Sun" vs "farthest from the Sun"). The five missed paraphrases use very different vocabulary, probably below the 0.85 cutoff. This was documented, not tuned away: tuning against a set this small would overfit.

**9f. Opposite-word guard and spelled-out numbers.** The closest/farthest failure led to a hand-written table of opposite word groups in `semcache.py`, and spelled-out numbers ("five") now count as digits. On 12 fresh swap pairs (`antonym_test.py`): **0/6** wrongly served where a rule exists, **1/6** where none does. The 6 covered pairs were written alongside the rules, so they show the rules work, not that the problem is solved. The cache benchmark was re-run for regressions: still 0/75, 16/16, 0/20. A set of 8 simple paraphrases was all served from the cache (8/8), but it is easier than the earlier set (15/20); the two numbers should not be compared.

### Step 7: routing

**7a. Baselines and ceiling** (`router_eval.py`, tune split). The *oracle* reads the answer key: small model when it is right, large when only that is right, small when both are wrong.

Always small: 51.7% at 0% sent to large. Random at the oracle's load: 66.3% at 38%. **Oracle: 89.9% at 38%.** Always large: 89.9% at 100%. A perfect router matches always-large while paying for 38% of questions, so there is room for routing; accuracy must be read together with how many questions go to the expensive model.

**7b. Rule router** (`router.py`, `tier: "auto"`): code markers → large; multiple-choice shape (option lines, `A.`, a printed list of choices) → large; digits plus a math word ("how many", "total", "cost", ...) → small; anything unrecognized → **large** (a wrong "small" costs a wrong answer, a wrong "large" costs only money). On the tune split (before the 7d fix) it scored 85.4% at 70% sent to large, vs 78.3% for random at the same load.

**7c. Learned router (negative result).** Goal: close the gap to the oracle by *learning* when the small model fails. All results are cross-validated **AUC within each question type** (0.5 = coin flip; pooled AUC is misleading because it mostly measures "math is easier than MMLU").

| Sub-step | What was done | Result |
|---|---|---|
| 7c-1 | 450 new MMLU/GSM8K questions labeled by whether the small model was right (`collect_train.py`) | Small model correct: MMLU 53.3%, GSM8K 72.0% |
| 7c-2 | Predict failure from the question's sentence embedding (`train_router.py`) | AUC **0.54–0.55**; more complex models overfit |
| A | Stronger regularization, hand-made features (`train_router2.py`) | **0.48–0.55**: not a tuning mistake |
| B | Small model's own confidence via Ollama logprobs (`collect_conf.py`, `conf_curve.py`) | Single signals AUC 0.56–0.67. Even its **most confident 20%** of answers were right only 67% (MMLU) and 80% (GSM8K) of the time, vs ~95–100% for the large model |
| Learning curves | Fewer features / more data (`learning_curve.py`, `collect_more.py`, `learning_curve2.py`) | PCA-16 slightly better; with 1,950 questions best AUC **0.651**, **flattening** (720 → 1,550 training questions added only 0.015) |

**Conclusion.** Sentence embeddings capture what a question is *about*, not how hard it is for this model, and a 1.7B model is often confidently wrong, so neither the text nor the confidence predicts its mistakes well. At AUC ≈ 0.65 a learned router would beat a random one by about 2 accuracy points inside a category, which does not justify the extra complexity (the small model must answer first, plus a classifier to maintain). The rule router, which exploits the one predictable thing (grade-school math suits the small model, most other types do not), stays. This does **not** show learned routers fail in general: one small model, two question types and about 2,000 examples were tested.

**7d. Tighten the rule router.** Two multiple-choice questions had gone to the small model because they contained numbers and words like "total". The multiple-choice shape check now sends every multiple-choice question in the eval set to large. (Rules were tuned after looking at tune-split mistakes, so the tune score is slightly optimistic; the test numbers are clean.)

### Step 8: observability

Prometheus metrics in the gateway, scraped every 5 s, with a Grafana dashboard. A scripted 19-request demo (`traffic.py`: math and general questions, each asked, reworded and repeated) gave a 63% hit rate, hits near 0.001–0.05 s and misses 0.3–8 s. A bug found on the way: Prometheus `increase()` ignores the first count of a *new* label combination, so totals read 13 instead of 19; creating every label combination at zero on startup fixed it (totals then matched exactly). The latency histogram has coarse buckets, so tail percentiles are approximate (one 34.7 s Gemini retry on the free tier appeared as p95 ≈ 50 s).

### Step 9: final routing tests (test split)

9a judged the 24 open-ended test answers per model (`judge.py <small|large> test`); 9b is `final_benchmark.py` with bootstrap CIs (results in [Key results](#key-results)); 9c is `bench_cache_test.py`; 9d–9f are in Step 6.

| Category | n | Small | Large | Rule router |
|---|---|---|---|---|
| Coding | 20 | 55% | 95% | 95% |
| Multiple choice | 25 | 52% | 92% | 92% |
| Math | 22 | 73% | 95% | 77% |
| Open-ended | 24 | 33% | 54% | 54% |

All of the router's cost saving *and* all of its accuracy loss come from math, the only category it sends to the small model. Math answers are long step-by-step text, so a third of the questions produce 35% of the cost. The small model scored 88% on tune math but 73% on test math, typical regression on a small sample.

---

## All tests at a glance

| # | Test | Script | Split | Result |
|---|---|---|---|---|
| 1 | Similarity threshold study | `analyze_threshold.py` | all | 0.85 chosen; number-change problem found |
| 2 | Cache benchmark (3 phases) | `bench_cache.py` | tune | 0/75, 14/14, 0/20 |
| 3 | Swapped-detail pairs | `entity_test.py` | dev | 3/20 wrong before the fix; 0/20 after |
| 4 | Guard vs cross-encoder | `verify_experiment.py`, `why_missed.py` | dev | Together: 0/20 swaps, 92.9% paraphrases kept |
| 5 | Cache benchmark, final filters | `bench_cache_test.py` | **test** | 0/75, 16/16, 0/20 |
| 6 | Fresh adversarial pairs | `fresh_test.py` | fresh | 15/20 hits, 1/20 wrong |
| 7 | Baselines per category | `run_baseline.py`, `grade.py`, `judge.py`, `overlap.py` | tune + test | tables above |
| 8 | Router ceiling and baselines | `router_eval.py`, `router_score.py` | tune | oracle 89.9% at 38%; rule 85.4% at 70% |
| 9 | Learned router: embeddings, confidence, learning curves (450 → 1,950 questions) | `train_router*.py`, `collect_*.py`, `conf_curve.py`, `learning_curve*.py` | cross-val | AUC 0.48–0.67, best 0.651 and flattening |
| 10 | **Final routing benchmark** | `final_benchmark.py` | **test** | rule 79.1% at −35% cost |
| 11 | Dashboard demo | `traffic.py` + Grafana | demo | 63% hit rate, counts reconcile |
| 12 | Opposite-word guard | `antonym_test.py` | fresh | 0/6 covered, 1/6 not covered wrongly served; 8/8 paraphrases hit |

---

## Quickstart

### Option A: Docker (recommended)

One command starts the gateway, Redis (with vector search), Prometheus and Grafana, already wired together; the dashboard is provisioned automatically.

**Prerequisites:** [Docker Desktop](https://www.docker.com/products/docker-desktop/), [Ollama](https://ollama.com) (the small model runs on your machine, outside Docker) and a free [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/Rishitha7272/SmartRoute.git
cd SmartRoute

ollama pull qwen3:1.7b                              # keep Ollama running
printf 'GEMINI_API_KEY=your-key-here\n' > .env      # never commit this file

docker compose up --build
```

The first build takes several minutes (PyTorch and both embedding models are baked into the image); later starts take seconds. `docker compose up -d` runs it in the background, `docker compose down` stops it.

| Service | URL |
|---|---|
| Gateway (`POST /chat`, `POST /v1/chat/completions`) | http://localhost:3000 |
| Prometheus (check **Status → Targets**) | http://localhost:9090 |
| Grafana dashboard (`admin` / `admin`) | http://localhost:3001 |

The gateway reaches Redis at `redis:6379` and Ollama at `host.docker.internal:11434` through the environment variables `REDIS_HOST` and `OLLAMA_URL` (defaults: `localhost`), which is how the same code runs inside and outside Docker.

### Try it: see caching and routing

```bash
ask() { curl -s localhost:3000/chat -H 'content-type: application/json' -d "{\"prompt\":\"$1\",\"tier\":\"${2:-auto}\"}" | python3 -m json.tool; }

ask "Why is the sky blue?"        # cache: miss, route: large
ask "Why is the sky blue?"        # cache: hit
ask "A shop sells 12 pencils at 5 rupees each. What is the total cost?"   # route: small
ask "A shop sells 13 pencils at 5 rupees each. What is the total cost?"   # cache: miss (one number changed)
```

`tier` is `auto` (router decides), `small` or `large`. Read `route` (which model), `cache` (`miss`, `hit`, `semantic_hit`), `similarity` and `matched_prompt` (on semantic hits), `latency_s`, `cost_usd` and `saved_cost_usd`. Then run `python3 traffic.py` (19 scripted requests) and watch the dashboard fill in. Reset the cache with `docker compose exec redis redis-cli FLUSHALL`.

### Use it from any OpenAI client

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

Endpoints: `POST /v1/chat/completions` and `GET /v1/models`. Route and cache outcome also come back as headers (`X-SmartRoute-Route`, `X-SmartRoute-Cache`). `stream: true` works but the whole answer arrives as one chunk; client `system` messages are ignored; any model name other than `small`/`large` is treated as `auto`.

### Option B: run without Docker

Needs Python 3.11, Ollama, Redis **8 or newer** (it includes the query engine) and a Gemini key: `pip install -r requirements.txt`, `redis-server`, put `GEMINI_API_KEY=...` in `.env`, then `uvicorn main:app --port 3000`. For the dashboard, run Prometheus with `monitoring/prometheus.yml`, Grafana on port 3001, add a Prometheus data source at `http://localhost:9090` and import `monitoring/grafana_dashboard.json`.

---

## Tests and CI

`python -m pytest -q` runs 42 unit and API tests with no Redis, models or API keys (in-memory fakes): router rules, the cache guard (numbers, names, units, opposite words), exact-cache and routing behavior of `/chat`, and the OpenAI-compatible endpoint. GitHub Actions runs them on every push.

## Repository layout

```
main.py             gateway (FastAPI): request flow, Prometheus metrics, OpenAI-compatible API
large.py            Gemini client with pacing and retries
cache.py            exact-match cache (Redis)
semcache.py         semantic cache: vector index, guard, cross-encoder verification
router.py           rule router
Dockerfile, docker-compose.yml   gateway + Redis 8 + Prometheus + Grafana
monitoring/, tests/, .github/workflows/   Prometheus and Grafana config; pytest suite; CI
files/eval_final.jsonl           the 180-question benchmark
run_baseline.py grade.py judge.py overlap.py                  baselines, grading, LLM judge
router_eval.py router_score.py final_benchmark.py             routing evaluation
bench_cache*.py entity_test.py fresh_test.py antonym_test.py  cache tests
verify_experiment.py why_missed.py pairs_dev.py               cache verification experiments
collect_*.py experiments/        learned-router data collection and experiments (negative results)
traffic.py          demo traffic for the dashboard
```

Large result files (`files/preds_*`, `graded_*`, `judged_*`, `train*`) are not committed because they take model quota or hours to regenerate; the scripts recreate them.

## Reproducing the results

Run scripts from the repository root with the gateway on port 3000 (without Docker, start it **without** `--reload` so saving a file cannot restart it mid-run). Scripts that talk to Redis directly (`entity_test.py`, `verify_experiment.py`) need the Redis port published on the host (add `ports: ["6379:6379"]` to the `redis` service) and `pip install -r requirements-experiments.txt`. In Docker, run `docker compose exec redis redis-cli FLUSHALL` wherever a command says `redis-cli FLUSHALL`.

```bash
python3 run_baseline.py small && python3 run_baseline.py large   # answers for all 180 questions
python3 grade.py small && python3 grade.py large                 # auto-grade MCQ, math, code
python3 judge.py small tune && python3 judge.py large tune       # open-ended, tune split
python3 judge.py small test && python3 judge.py large test       # open-ended, test split
python3 final_benchmark.py                                       # routing results (test split)

redis-cli FLUSHALL && python3 bench_cache_test.py                # cache benchmark (test split)
redis-cli FLUSHALL && python3 fresh_test.py                      # fresh adversarial pairs
```

Large-model runs use the Gemini free tier (500 requests/day) and are resumable.

---

## Limitations

- **Small test set.** 91 questions from public benchmarks, not real traffic. The rule router beats random routing by 2.7 points, but the 95% interval (−3.3 to +9.9) includes zero.
- **Routing was replayed offline** from stored answers, not run end to end through the live gateway.
- **The cache guard is hand-written.** It checks numbers, names, units and a list of opposite words. Opposite pairs outside that list still get through (1 of 6 in the last fresh test), and negation is not handled. Zero failures in 20 to 75 pairs is not a zero failure rate.
- **Open-ended answers are graded by Gemini,** the same model family that produces the large model's answers, so those scores may be biased. Only 8 verdicts were checked by hand.
- **Costs and latency are estimates from one laptop:** list prices applied to free-tier usage, and dashboard numbers from scripted traffic.
- **Prototype scope.** Single node, no authentication. The OpenAI-compatible endpoint covers chat completions only (streaming arrives as one chunk, client system messages are ignored). The small model runs through Ollama on the host, outside Docker.

## Future work

- A web interface with the embedded dashboard, and Ollama inside the compose stack.
- A larger benchmark (300+ questions, ideally real traffic), and an end-to-end run of the routed system through the live gateway.
- Replace the opposite-word list with a contradiction (NLI) check, and handle negation.
- Repeat the router experiments with a stronger local model (4–8B), with a setup that keeps its answers short.
- Validate the LLM judge against a second judge model or human labels; real token streaming.