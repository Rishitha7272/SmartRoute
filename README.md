# SmartRoute

![tests](https://github.com/Rishitha7272/SmartRoute/actions/workflows/tests.yml/badge.svg)

An LLM gateway that sits between an application and its language models and cuts cost and latency with three mechanisms:

1. an **exact-match cache** (Redis),
2. a **semantic cache** (Redis vector index plus a verification stage, so it does not reuse answers for questions that only *look* similar), and
3. **cost-aware routing** between a small local model and a larger hosted one.

Every request is measured (tokens, latency, estimated cost, cache outcome) and exported to **Prometheus** and **Grafana**. An **OpenAI-compatible API** lets existing apps use it by changing one URL.

It is a working prototype evaluated on a 180-question benchmark plus 900 further questions. The project is as much about **measuring honestly** as building: it includes a cache failure that was found by testing and then fixed, a router mode whose accuracy gain turned out not to be real, and an open-ended test that showed the small model is not good enough there. See [Limitations](#limitations).

![Dashboard](docs/dashboard.png)

---

## Key results

Routing numbers are on the **untouched test split (87 questions)**; 4 open-ended answers could not be judged and are excluded. Dollar figures are *estimates at list price* (the project runs on the free tier; the local model costs $0).

| Method | Accuracy (95% CI) | Sent to large model | Est. cost (87 questions) |
|---|---|---|---|
| Always small (Qwen3-4B-instruct, local) | 74.7% (65.5–83.9) | 0% | $0 |
| Always large (Gemini 3.5 Flash-Lite) | 83.9% (75.9–90.8) | 100% | $0.0180 |
| **Rule router, `balanced`** | **83.9% (75.9–90.8)** | 76% | **$0.0115** (−36%) |
| **Rule router, `saver`** | **86.2% (79.3–93.1)** | 57% | **$0.0099** (−45%) |
| Oracle (cheats: reads the answer key) | 90.8% (83.9–96.6) | 16% | $0.0028 |

- **`balanced`** matches always-large accuracy at 36% lower cost: every question it sends to the small model is one the small model also gets right. Against random routing at the same load it is +2.2 points (CI −2.3 to +6.9), so it is **not statistically better than random**.
- **`saver`** is 45% cheaper. Its +2.3 points over always-large (CI −3.4 to +8.0) is **not a reliable gain**: it comes from open-ended questions, where 20 test questions happened to favour the small model, while a larger open-ended test (below) shows the opposite. Saver also lowers general-knowledge MCQ accuracy (92% to 84%).
- A perfect router could keep large-model accuracy while sending only 16% of questions to the large model. Closing that gap is the open problem.

Accuracy by category (test split, n = 20–25 each):

| Category | Small | Large | Router `balanced` | Router `saver` |
|---|---|---|---|---|
| Coding | 85% | 95% | 95% | 95% |
| General-knowledge MCQ | 64% | 92% | 92% | 84% |
| Math | 91% | 95% | 95% | 95% |
| Open-ended (n = 20) | 60% | 50% | 50% | 70% |

Where the small model is good enough (separate, larger tests):

| Test | Result |
|---|---|
| 800 grade-school questions with answer keys (dev/test split): accuracy of the questions `saver` sends to small | **90%** on dev and on test; 72–75% of questions go to small |
| … by type: school science MCQ / word problems / elementary-math MCQ | 94% / 85% / 69% (the last goes to large) |
| 56 hand-written simple questions (arithmetic and basic facts) | 56/56 routed to small, 56/56 correct |
| 96 open-ended TruthfulQA questions, judged by Gemini: small vs large | **56% vs 72%**; large right only on 24, small right only on 9, so open-ended stays on large |

Semantic cache:

| Check | Result |
|---|---|
| Different questions wrongly sharing an answer (test split) | 0 / 75 |
| Reworded questions served from the cache (test split) | 16 / 16, all matched to the correct original |
| Math questions with one number changed served from the cache | 0 / 20 |
| Fresh near-miss pairs wrongly served (20, before opposite-word guard) | 1 / 20 (closest vs farthest) |
| Fresh swap pairs wrongly served (12, after guard): rule exists / no rule | 0 / 6 and 1 / 6 |
| Median cache-hit latency (Docker) | 0.12 s |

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
    M -->|small| Q["Qwen3-4B-instruct via Ollama (local)"]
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
4. **Model call** on a miss: small = local Qwen3-4B-instruct (Ollama, temperature 0); large = Gemini 3.5 Flash-Lite (REST, free tier, paced and retried).
5. **Respond** with the answer plus `route`, `cache` (`miss` / `hit` / `semantic_hit`), `latency_s`, `cost_usd`, `saved_cost_usd`, token counts, and for semantic hits `similarity` and `matched_prompt`.

**Observability.** Counters and a histogram at `/metrics` with low-cardinality labels (`route`, `cache`). Prometheus scrapes every 5 s; the Grafana dashboard (auto-provisioned in Docker) shows requests per minute by cache outcome, hit rate, total requests, spend and spend avoided by the cache, small-vs-large split, p50/p95 latency by outcome, model time avoided, and tokens per minute.

---

## Models, routing modes and cost model

- **Hardware:** MacBook Air (Apple Silicon), 16 GB RAM, running everything on one laptop.
- **Small model:** `qwen3:4b-instruct` through Ollama (`think: false`, temperature 0, 400 max tokens), set with the `SMALL_MODEL` variable. The plain `qwen3:4b` tag is the *thinking* variant: it ignores `think: false` and writes its reasoning into the answer (4,202 tokens for a trivial coding question), so the instruct build is used.
- **Large model:** Gemini 3.5 Flash-Lite on the free tier (5 requests/minute, so calls are paced 12.5 s apart, with retries).
- **Cost model (simulated):** the local model counts as **$0 cash** (electricity and hardware excluded). The large model is priced at list price, **$0.30 per 1M input and $2.50 per 1M output tokens** (output includes thinking tokens). No money was actually spent; the figures show what the same traffic would cost on a paid plan.
- **Prompt wording matters.** Benchmark prompts are type-specific templates (`run_baseline.py`): for example, math asks the model to solve step by step and end with `Final answer: <number>`.

**Router rules** (`router.py`, `tier: "auto"`; anything unrecognized goes to **large**, because a wrong "small" costs a wrong answer and a wrong "large" costs only money):

| Rule | Goes to |
|---|---|
| Code markers; open-ended questions | large |
| Multiple-choice shape | large (except the saver rule below) |
| Digits plus a math word ("how many", "total", "cost", ...) | small |
| Simple arithmetic; basic general-knowledge and definition questions | small |

`ROUTER_MODE` selects how aggressive the router is (default `saver`):

| Mode | Extra rules |
|---|---|
| `balanced` | none: only the rules above |
| `saver` | short single-line questions with no risk words (why, how, explain, compare, years, ...) go to small; multiple-choice questions with no numbers or math words go to small |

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

- **Grading:** multiple choice by letter, math by last number, coding by unit tests, open-ended by an **LLM judge** (Gemini sees question, reference and candidate and answers CORRECT/INCORRECT at temperature 0). Judge calls that returned nothing leave 4 test questions ungraded (87 remain).
- **Extra sets:** 800 grade-school questions with answer keys (350 ARC-Easy, 300 GSM8K, 150 MMLU elementary maths; 60% dev / 40% test), a 100-question open-ended set (TruthfulQA questions not in the 180), and 56 hand-written simple questions.
- **Router evaluation replays stored answers** offline (each question's recorded small and large answers plus the router's decision); it does not re-run questions through the gateway.
- **Confidence intervals:** 95% bootstrap (5,000 resamples) over test questions.

---

## Build log

### Steps 1–5: foundations

Gateway skeleton (FastAPI + local model) → 180-question eval set with tune/test split → baselines for both models → Gemini client in the gateway (pacing, retries on 429/5xx) → exact cache in Redis (1 h TTL).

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

**6c. Harder test: swapped details** (`entity_test.py`). The benchmark's "different questions" were mostly unrelated, which flatters the cache. 20 pairs that differ by one name, unit or detail gave **3/20 wrong hits**:

| Pair | Similarity | Why it got through |
|---|---|---|
| World War I vs World War II | 0.858 | The guard only compared digits |
| Berlin Wall fell vs built | 0.881 | One verb changes the meaning; the rest is identical |
| Freezing point in Fahrenheit vs Celsius | 0.921 | Unit swap with nearly identical wording |

Raising the threshold cannot fix this (the Celsius pair scores higher than many real paraphrases).

**6d. The fix: two checks after the similarity search** (`semcache.py`):

- **Guard:** numbers *and* capitalized words must match; sentence-opening words are ignored (an early version blocked 11 of 14 real paraphrases by treating "What" after a colon as a name).
- **Cross-encoder verification:** reads both questions together and judges whether they are duplicates; catches what a word list cannot (fell/built, gold/silver).

The checks are complementary (`verify_experiment.py`): guard alone let 5 swaps through, cross-encoder alone 2, **together 0/20** with 92.9% of paraphrases kept. The cross-encoder threshold went from 0.5 to 0.2 after two legitimate paraphrases scored 0.30–0.40.

| Verification on unseen data | Result |
|---|---|
| Cache benchmark, **test** split, final filters (`bench_cache_test.py`) | 0/75, **16/16**, 0/20 |
| **Fresh** set (20 reworded + 20 near-miss pairs, written before testing, run once: `fresh_test.py`) | **15/20** hits, **1/20** wrongly served |

The one failure was an **opposite-word swap** ("closest to the Sun" vs "farthest from the Sun"). The five missed paraphrases use very different vocabulary, probably below the 0.85 cutoff. This was documented, not tuned away: tuning against a set this small would overfit.

**6e. Opposite-word guard and spelled-out numbers.** The closest/farthest failure led to a hand-written table of opposite word groups in `semcache.py`, and spelled-out numbers ("five") now count as digits. On 12 fresh swap pairs (`antonym_test.py`): **0/6** wrongly served where a rule exists, **1/6** where none does. The 6 covered pairs were written alongside the rules, so they show the rules work, not that the problem is solved. The cache benchmark was re-run for regressions: still 0/75, 16/16, 0/20.

### Step 7: routing

**7a. Rule router** (`router.py`): the rules in [Models, routing modes and cost model](#models-routing-modes-and-cost-model). Routing always errs towards the large model.

**7b. Simple questions.** The first version sent "what is 5 times 3" and "what is the capital of France" to the large model, wasting money. Narrow rules now send simple arithmetic and basic general-knowledge questions to small: on 56 hand-written questions all 56 were routed to small and all 56 were answered correctly (`simple_check.py`).

**7c. Choosing the small model.** The benchmark exposed two things: answer length and thinking mode matter as much as parameter count. The thinking variant of Qwen3-4B ignored `think: false`; the instruct build is fast and short, and reached 85% on coding, 91% on math and 64% on general-knowledge MCQ on the test split.

**7d. Grade-school test (800 questions, answer keys)** (`build_set.py`, `run_set.py`, `route_eval.py`). The small model scored 94% on school-science MCQ, 85% on word problems and 69% on elementary-math MCQ, with dev and test within a few points of each other. The router sends the first two to small and the third to large; questions it sends to small are answered correctly 90% of the time on both splits.

**7e. A rule that did not survive.** Sending every number-free multiple-choice question to small looked good on the grade-school set (easy questions) but lost 8 points on the harder general-knowledge MCQ in the main benchmark: university-level MMLU questions have no digits either, and the router cannot see difficulty. The rule is now only in `saver` mode. Finding it required making the benchmark build the same multi-line prompt the gateway sees; before that fix the benchmark never exercised the rule.

**7f. Open-ended questions** (`build_open_set.py`, `run_open_eval.py`). On the 20 open-ended test questions the small model looked better than the large one (60% vs 50%), so a 100-question set was built. On 96 judged pairs large won 72% to 56%. The earlier result was small-sample noise, and open-ended questions stay on the large model.

### Step 8: observability

Prometheus metrics in the gateway, scraped every 5 s, with a Grafana dashboard. A scripted 19-request demo (`traffic.py`: math and general questions, each asked, reworded and repeated) gave a 63% hit rate, with hits near 0.001–0.05 s and misses far slower. A bug found on the way: Prometheus `increase()` ignores the first count of a *new* label combination, so totals read 13 instead of 19; creating every label combination at zero on startup fixed it (totals then matched exactly). The latency histogram has coarse buckets, so tail percentiles are approximate.

---

## All tests at a glance

| # | Test | Script | Split | Result |
|---|---|---|---|---|
| 1 | Similarity threshold study | `analyze_threshold.py` | all | 0.85 chosen; number-change problem found |
| 2 | Cache benchmark (3 phases) | `bench_cache.py` | tune | 0/75, 14/14, 0/20 |
| 3 | Swapped-detail pairs | `entity_test.py` | dev | 3/20 wrong before the fix; 0/20 after |
| 4 | Guard vs cross-encoder | `verify_experiment.py`, `pairs_dev.py` | dev | Together: 0/20 swaps, 92.9% paraphrases kept |
| 5 | Cache benchmark, final filters | `bench_cache_test.py` | **test** | 0/75, 16/16, 0/20 |
| 6 | Fresh adversarial pairs | `fresh_test.py` | fresh | 15/20 hits, 1/20 wrong |
| 7 | Opposite-word guard | `antonym_test.py` | fresh | 0/6 covered, 1/6 not covered wrongly served; 8/8 paraphrases hit |
| 8 | Baselines per category | `run_baseline.py`, `grade.py`, `judge.py` | tune + test | tables above |
| 9 | **Final routing benchmark** | `final_benchmark.py` | **test** | `balanced` 83.9% at −36% cost; `saver` 86.2% at −45% |
| 10 | Simple questions | `simple_check.py` | hand-written | 56/56 routed small, 56/56 correct |
| 11 | Grade-school set (800) | `build_set.py`, `run_set.py`, `route_eval.py` | dev + test | 90% on questions sent to small |
| 12 | Open-ended, small vs large (100) | `build_open_set.py`, `run_open_eval.py` | separate | large 72%, small 56% |
| 13 | Dashboard demo | `traffic.py` + Grafana | demo | 63% hit rate, counts reconcile |
| 14 | Unit and API tests | `pytest` | none | 79 pass in CI |

---

## Quickstart

### Option A: Docker (recommended)

One command starts the gateway, Redis (with vector search), Prometheus and Grafana, already wired together; the dashboard is provisioned automatically.

**Prerequisites:** [Docker Desktop](https://www.docker.com/products/docker-desktop/), [Ollama](https://ollama.com) (the small model runs on your machine, outside Docker) and a free [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/Rishitha7272/SmartRoute.git
cd SmartRoute

ollama pull qwen3:4b-instruct                       # keep Ollama running
printf 'GEMINI_API_KEY=your-key-here\n' > .env      # never commit this file

docker compose up --build
```

The first build takes several minutes (PyTorch and both embedding models are baked into the image); later starts take seconds. `docker compose up -d` runs it in the background, `docker compose down` stops it. Optional settings in `.env`: `SMALL_MODEL` (default `qwen3:4b-instruct`) and `ROUTER_MODE` (`saver` or `balanced`).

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
ask "What is 15% of 240?"         # route: small
ask "What is 15% of 250?"         # cache: miss (one number changed)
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

`python -m pytest -q` runs 79 unit and API tests with no Redis, models or API keys (in-memory fakes): router rules and modes, the cache guard (numbers, names, units, opposite words), exact-cache and routing behavior of `/chat`, and the OpenAI-compatible endpoint. GitHub Actions runs them on every push.

## Repository layout

```
main.py             gateway (FastAPI): request flow, Prometheus metrics, OpenAI-compatible API
large.py            Gemini client with pacing and retries
cache.py            exact-match cache (Redis)
semcache.py         semantic cache: vector index, guard, cross-encoder verification
router.py           rule router (balanced / saver modes)
static/             web interface served by the gateway
Dockerfile, docker-compose.yml   gateway + Redis 8 + Prometheus + Grafana
monitoring/, tests/, .github/workflows/   Prometheus and Grafana config; pytest suite; CI
files/eval_final.jsonl           the 180-question benchmark
run_baseline.py grade.py judge.py final_benchmark.py         baselines, grading, LLM judge, routing benchmark
build_set.py run_set.py route_eval.py simple_check.py        grade-school set, router check, simple questions
build_open_set.py run_open_eval.py                           open-ended small-vs-large test
bench_cache*.py entity_test.py fresh_test.py antonym_test.py  cache tests
verify_experiment.py pairs_dev.py analyze_threshold.py        cache verification experiments
traffic.py          demo traffic for the dashboard
```

Large result files (`files/preds_*`, `graded_*`, `judged_*`) are committed for the main benchmark; the others can be regenerated with the scripts.

## Reproducing the results

Run scripts from the repository root with the gateway on port 3000 (without Docker, start it **without** `--reload` so saving a file cannot restart it mid-run). Scripts that talk to Redis directly (`entity_test.py`, `verify_experiment.py`) need the Redis port published on the host (add `ports: ["6379:6379"]` to the `redis` service) and `pip install -r requirements-experiments.txt`. In Docker, run `docker compose exec redis redis-cli FLUSHALL` wherever a command says `redis-cli FLUSHALL`.

```bash
python3 run_baseline.py small && python3 run_baseline.py large   # answers for all 180 questions
python3 grade.py small && python3 grade.py large                 # auto-grade MCQ, math, code
python3 judge.py small test && python3 judge.py large test       # open-ended, test split
ROUTER_MODE=balanced python3 final_benchmark.py                  # routing results (test split)
ROUTER_MODE=saver python3 final_benchmark.py

pip install datasets
python3 build_set.py && python3 run_set.py && python3 route_eval.py   # 800 grade-school questions
python3 simple_check.py                                               # 56 simple questions
python3 build_open_set.py && python3 run_open_eval.py                 # open-ended small vs large

redis-cli FLUSHALL && python3 bench_cache_test.py                # cache benchmark (test split)
redis-cli FLUSHALL && python3 fresh_test.py                      # fresh adversarial pairs
```

Large-model runs use the Gemini free tier and are resumable.

---

## Limitations

- **Small test sets.** The main benchmark has 87 judged test questions (20–25 per category) from public benchmarks, not real traffic. The router's gain over random routing is within noise for `balanced`, and `saver`'s accuracy gain over always-large is not reliable.
- **The grade-school results use easy public datasets;** real questions may be harder, and the router decides from the question text alone, so it cannot tell a hard question from an easy one (this is why the number-free multiple-choice rule is saver-only).
- **Routing was replayed offline** from stored answers, not run end to end through the live gateway.
- **The cache guard is hand-written.** It checks numbers, names, units and a list of opposite words. Opposite pairs outside that list still get through (1 of 6 in the last fresh test), and negation is not handled.
- **Open-ended answers are graded by Gemini,** the same model family that produces the large model's answers, so those scores may be biased (the large model still won). Some judge calls returned nothing and were excluded.
- **Costs and latency are estimates from one laptop:** list prices applied to free-tier usage, and dashboard numbers from scripted traffic.
- **Prototype scope.** Single node, no authentication. The OpenAI-compatible endpoint covers chat completions only (streaming arrives as one chunk, client system messages are ignored). The small model runs through Ollama on the host, outside Docker.

## Future work

- Polish the web interface with the embedded dashboard, and run Ollama inside the compose stack.
- A larger benchmark (300+ questions, ideally real traffic), and an end-to-end run of the routed system through the live gateway.
- Try agreement-based escalation: ask the small model several times and send the question to large only when the answers disagree.
- Retest a learned router (predicting small-model failure) with the 4B model, and try an 8B small model.
- Replace the opposite-word list with a contradiction (NLI) check, and handle negation.
- Validate the LLM judge against a second judge model or human labels; real token streaming.