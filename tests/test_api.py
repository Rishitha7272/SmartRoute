import importlib
import sys
import types

import pytest
from fastapi.testclient import TestClient

MATH = "A shop sells 12 pencils at 5 rupees each. What is the total cost?"
LARGE_COST = (10 * 0.30 + 20 * 2.50) / 1_000_000   # fake large call: 10 tokens in, 20 out


@pytest.fixture(scope="module")
def main():
    """Import main.py with Redis, the embedding models and Gemini replaced by in-memory fakes."""
    mp = pytest.MonkeyPatch()
    store = {}

    cache = types.ModuleType("cache")
    cache.get = lambda prompt, tier: store.get((tier, prompt))
    cache.put = lambda prompt, tier, value: store.__setitem__((tier, prompt), value)

    semcache = types.ModuleType("semcache")
    semcache.ensure_index = lambda: None
    semcache.get = lambda prompt, tier: None
    semcache.put = lambda prompt, tier, value: None

    large = types.ModuleType("large")
    large.ask_large = lambda prompt, system: {
        "answer": "LARGE ANSWER", "model": "fake-large",
        "tokens_in": 10, "tokens_out": 20, "latency_s": 0.1, "finish_reason": "STOP",
    }

    for name, mod in (("cache", cache), ("semcache", semcache), ("large", large)):
        mp.setitem(sys.modules, name, mod)
    mp.delitem(sys.modules, "main", raising=False)
    module = importlib.import_module("main")
    module._store = store
    yield module
    sys.modules.pop("main", None)
    mp.undo()


def make_small(finish_reason="stop"):
    def fake(prompt):
        return {"answer": "60 rupees", "model": "fake-small", "tokens_in": 5, "tokens_out": 7,
                "finish_reason": finish_reason, "latency_s": 0.05}
    return fake


@pytest.fixture
def client(main, monkeypatch):
    main._store.clear()
    monkeypatch.setattr(main, "ask_small", make_small())
    return TestClient(main.app)


def chat(client, prompt, tier="auto"):
    return client.post("/chat", json={"prompt": prompt, "tier": tier}).json()


def oai(client, content, model="auto", **extra):
    body = {"model": model, "messages": [{"role": "user", "content": content}], **extra}
    return client.post("/v1/chat/completions", json=body)


# ---------- /chat: caching and routing ----------

def test_repeat_question_is_an_exact_cache_hit_and_reports_savings(client):
    first = chat(client, "Why is the sky blue?", "large")
    second = chat(client, "Why is the sky blue?", "large")
    assert first["cache"] == "miss"
    assert first["cost_usd"] == pytest.approx(LARGE_COST)
    assert second["cache"] == "hit"
    assert second["cost_usd"] == 0.0
    assert second["saved_cost_usd"] == pytest.approx(LARGE_COST)
    assert second["answer"] == first["answer"]


def test_cache_is_separate_per_tier(client):
    assert chat(client, MATH, "small")["cache"] == "miss"
    assert chat(client, MATH, "large")["cache"] == "miss"


def test_auto_routes_math_to_small_and_general_to_large(client):
    assert chat(client, MATH)["route"] == "small"
    assert chat(client, "Why is the sky blue?")["route"] == "large"


def test_unknown_tier_falls_back_to_small(client):
    assert chat(client, "hello", "bogus")["route"] == "small"


def test_cut_off_answers_are_not_cached(main, client, monkeypatch):
    monkeypatch.setattr(main, "ask_small", make_small("length"))
    assert chat(client, MATH, "small")["cache"] == "miss"
    assert chat(client, MATH, "small")["cache"] == "miss"   # not stored, so asked again


def test_prometheus_metrics_are_exposed(client):
    chat(client, "Why is the sky blue?", "large")
    text = client.get("/metrics/").text
    assert "smartroute_requests_total" in text


# ---------- OpenAI-compatible API ----------

def test_models_endpoint_lists_the_three_tiers(client):
    ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert ids == ["auto", "small", "large"]


def test_completion_has_openai_shape_headers_and_usage(client):
    r = oai(client, "Why is the sky blue?", model="large")
    body = r.json()
    assert r.status_code == 200
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "LARGE ANSWER"}
    assert body["usage"] == {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
    assert r.headers["x-smartroute-route"] == "large"
    assert r.headers["x-smartroute-cache"] == "miss"
    assert body["smartroute"]["cache"] == "miss"
    assert oai(client, "Why is the sky blue?", model="large").headers["x-smartroute-cache"] == "hit"


def test_unknown_model_name_is_treated_as_auto(client):
    body = oai(client, MATH, model="gpt-4o-mini").json()
    assert body["smartroute"]["route"] == "small"
    assert body["model"] == "fake-small"


def test_streaming_returns_sse_ending_with_done(client):
    r = oai(client, "Why is the sky blue?", model="large", stream=True)
    assert r.headers["content-type"].startswith("text/event-stream")
    assert "LARGE ANSWER" in r.text
    assert r.text.rstrip().endswith("data: [DONE]")


def test_model_failure_returns_502_openai_style_error(main, client, monkeypatch):
    def boom(prompt):
        raise RuntimeError("ollama down")
    monkeypatch.setattr(main, "ask_small", boom)
    r = oai(client, MATH, model="small")
    assert r.status_code == 502
    assert r.json()["error"]["type"] == "upstream_error"


# ---------- message flattening ----------

def msgs(main, *pairs):
    return [main.OAIMessage(role=role, content=content) for role, content in pairs]


def test_flatten_single_user_message_is_the_plain_prompt(main):
    assert main._flatten(msgs(main, ("system", "be brief"), ("user", "Hello"))) == "Hello"


def test_flatten_multi_turn_becomes_a_transcript(main):
    text = main._flatten(msgs(main, ("user", "Hi"), ("assistant", "Hello"), ("user", "Bye")))
    assert text == "user: Hi\nassistant: Hello\nuser: Bye\nassistant:"


def test_flatten_joins_content_parts(main):
    parts = [{"type": "text", "text": "Why is"}, {"type": "text", "text": "the sky blue?"}]
    assert main._flatten(msgs(main, ("user", parts))) == "Why is the sky blue?"
