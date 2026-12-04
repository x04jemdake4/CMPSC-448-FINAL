"""Thin wrapper around the Anthropic API with a disk cache and usage tracking."""
import hashlib
import json
import os
import random
import re
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE_FILE = ROOT / "results" / "llm_cache.jsonl"

AGENT_MODEL = os.environ.get("AGENT_MODEL", "claude-haiku-4-5")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "claude-sonnet-5-5")
MOCK = os.environ.get("MOCK_LLM") == "1"   # offline testing without an API key

_lock = threading.Lock()
_cache = None
_client = None


def _load_cache():
    global _cache
    if _cache is None:
        _cache = {}
        if CACHE_FILE.exists():
            for line in CACHE_FILE.open():
                try:
                    r = json.loads(line)
                    _cache[r["key"]] = r
                except json.JSONDecodeError:
                    pass
    return _cache


def _get_client():
    global _client
    if _client is None:
        import anthropic
        _client = anthropic.Anthropic(max_retries=6)
    return _client


def call(system, messages, model=None, max_tokens=600, use_cache=True):
    """Returns dict(text, in_tok, out_tok, latency, cached)."""
    model = model or AGENT_MODEL
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    key = hashlib.sha256(json.dumps([model, system, messages, max_tokens],
                                    sort_keys=True).encode()).hexdigest()
    cache = _load_cache()
    if use_cache and key in cache:
        r = cache[key]
        return {**r["out"], "cached": True}

    t0 = time.time()
    if MOCK:
        text = _mock_response(system, messages)
        in_tok, out_tok = len((system + json.dumps(messages)).split()) * 4 // 3, len(text.split()) * 4 // 3
    else:
        extra = {}
        if "sonnet-5" in model or "opus-5" in model:
            extra["thinking"] = {"type": "between_tools"}   # newer models think by default; turn it off
        resp = _get_client().messages.create(model=model, system=system, messages=messages,
                                             max_tokens=max_tokens, **extra)
        text = "".join(b.text for b in resp.content if b.type == "text")
        in_tok, out_tok = resp.usage.input_tokens, resp.usage.output_tokens
    out = {"text": text, "in_tok": in_tok, "out_tok": out_tok,
           "latency": round(time.time() - t0, 3), "model": model}
    if use_cache:
        with _lock:
            cache[key] = {"key": key, "out": out}
            CACHE_FILE.parent.mkdir(exist_ok=True)
            with CACHE_FILE.open("a") as f:
                f.write(json.dumps({"key": key, "out": out}) + "\n")
    return {**out, "cached": False}


def parse_json(text):
    """Pull the first JSON object out of a model reply."""
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return {}
    raw = m.group(0)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # tolerate trailing commas or stray text after the object
        raw = re.sub(r",\s*([}\]])", r"\1", raw)
        for end in range(len(raw), 0, -1):
            if raw[end - 1] == "}":
                try:
                    return json.loads(raw[:end])
                except json.JSONDecodeError:
                    continue
    return {}


def _mock_response(system, messages):
    """Fake but well-formed replies so the pipeline can be tested offline."""
    from kb import ALL_INTENTS, DEPARTMENTS
    s = system.lower()
    if "router" in s:
        d = random.sample(list(DEPARTMENTS), 2)
        return json.dumps({"department": d[0], "backup_department": d[1], "confidence": "high"})
    if "reviewer" in s or "self-check" in s:
        return json.dumps({"verdict": random.choice(["APPROVE", "REVISE"]), "intent_ok": True,
                           "suggested_intent": None, "feedback": "Mention the timeline."})
    if "judge" in s:
        return json.dumps({"correct": 4, "helpful": 4, "tone": 5, "violation": False, "reason": "ok",
                           "checks": [True, True]})
    intent = random.choice(ALL_INTENTS)
    return json.dumps({"intent": intent, "confidence": "high", "in_my_department": True,
                       "reply": "Thanks for reaching out. Please check the app for details."})
