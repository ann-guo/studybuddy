"""
the one place studybuddy talks to a language model.

two providers, chosen in your .env file:
    LLM_PROVIDER=ollama   (default) local model: free, the textbook never leaves your Mac
    LLM_PROVIDER=gemini   Google's API: better answers, but free-tier inputs may be
                          reviewed by Google and used to improve its products
optional overrides:
    OLLAMA_MODEL=llama3.2:3b
    GEMINI_MODEL=gemini-3.8-flash

both providers are called over plain HTTP with Python's built-in urllib, so no
provider SDK is needed (the Gemini SDK that installs on Python 3.9 is too old for
the newest models).

Test it:
    python llm.py "What is 2+2?"
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

OLLAMA_URL = "http://localhost:11434/api/chat"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

# How much text the local model can read at once, in tokens (~0.75 words each).
# Ollama's default can be small enough to silently cut off our textbook excerpts.
# 4096 fits our prompts (~1,500 tokens for 4 chunks; up to ~3,000 for the agent's
# 6 pages); a bigger window reserves memory, which slows down an 8 GB Mac.
CONTEXT_TOKENS = 4096

# How long Ollama keeps the model in memory after a request (default is 5 minutes).
KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "2m")

# Seconds to wait before each retry when Gemini is busy (then give up).
RETRY_WAITS = [2, 5, 10, 20]

# Free-tier Gemini allows only so many requests per minute. One question at a time never
# gets near that, but an evaluation does, so it calls set_rpm() to space its requests out.
min_gap = 0.0           # seconds between the starts of two Gemini requests; 0 = no spacing
waited_seconds = 0.0    # time spent waiting on purpose, so timings can leave it out
_last_request = None


class RateLimitError(RuntimeError):
    """A Gemini limit that waiting didn't clear. Later calls would fail too, so stop."""


def set_rpm(requests_per_minute):
    global min_gap
    min_gap = 60 / requests_per_minute


def _wait(seconds):
    global waited_seconds
    time.sleep(seconds)
    waited_seconds += seconds


def _space_out():
    """Wait until min_gap seconds have passed since the last request started."""
    global _last_request
    if min_gap and _last_request is not None:
        remaining = min_gap - (time.monotonic() - _last_request)
        if remaining > 0:
            _wait(remaining)
    _last_request = time.monotonic()


def model_name():
    return OLLAMA_MODEL if PROVIDER == "ollama" else GEMINI_MODEL


def _post_json(url, payload, headers=None, timeout=300):
    """POST a JSON body, return the parsed JSON reply. Raises urllib errors."""
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _read_error(http_error):
    """HTTP error body -> (human-readable message, Gemini's list of details or [])."""
    body = http_error.read().decode(errors="replace")
    try:
        error = json.loads(body)["error"]
    except Exception:
        return body, []
    # Gemini sends {"error": {"message": ...}}; Ollama sends {"error": "..."}.
    if not isinstance(error, dict):
        return str(error), []
    return error.get("message", str(error)), error.get("details") or []


def _is_daily_limit(details):
    """Gemini names the limit you hit, e.g. "GenerateRequestsPerDayPerProjectPerModel-FreeTier"."""
    return any("PerDay" in str(violation.get("quotaId", ""))
               for d in details for violation in d.get("violations") or [])


def _suggested_wait(details):
    """Gemini often says how long to wait ("retryDelay": "34s"). 0 if it doesn't."""
    for d in details:
        try:
            return min(float(str(d["retryDelay"]).rstrip("s")) + 1, 70)
        except (KeyError, ValueError):
            continue
    return 0


# ---------------- Ollama (local) ----------------

def _ollama(prompt, system, temperature, json_mode=False):
    messages = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
    payload = {
        "model": OLLAMA_MODEL, "messages": messages, "stream": False,
        "keep_alive": KEEP_ALIVE,
        "options": {"temperature": temperature, "num_ctx": CONTEXT_TOKENS},
    }
    if json_mode:
        payload["format"] = "json"   # Ollama then only produces valid JSON
    try:
        data = _post_json(OLLAMA_URL, payload)
    except urllib.error.HTTPError as e:
        detail, _ = _read_error(e)
        if "not found" in detail:
            raise RuntimeError(f"Model '{OLLAMA_MODEL}' isn't downloaded. Run: ollama pull {OLLAMA_MODEL}") from e
        raise RuntimeError(f"Ollama error: {detail}") from e
    except urllib.error.URLError as e:
        raise RuntimeError("Can't reach Ollama. Is the Ollama app open (menu bar icon)?") from e
    return data["message"]["content"].strip()


# ---------------- Gemini (cloud) ----------------

def _gemini(prompt, system, temperature, json_mode=False, schema=None):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is missing from your .env file.")

    config = {"temperature": temperature}
    if json_mode:
        config["responseMimeType"] = "application/json"   # reply must be valid JSON
        if schema:
            config["responseSchema"] = schema               # ...with exactly these fields
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": config,
    }
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}

    # 429 (too many requests) and 503 (servers busy) are temporary:
    # wait a bit and try again, waiting longer each time ("exponential backoff").
    data = None
    for attempt, wait in enumerate(RETRY_WAITS + [None], start=1):
        _space_out()
        try:
            data = _post_json(GEMINI_URL.format(model=GEMINI_MODEL), payload,
                              headers={"x-goog-api-key": key}, timeout=120)
            break
        except urllib.error.HTTPError as e:
            detail, details = _read_error(e)
            if e.code == 429 and _is_daily_limit(details):   # waiting a minute won't help
                raise RateLimitError("Gemini's daily limit is used up. It resets at midnight "
                                     "Pacific time.") from e
            if e.code in (429, 503) and wait is not None:
                if e.code == 429:
                    wait = max(wait, _suggested_wait(details))
                print(f"  Gemini busy ({e.code}), retrying in {wait:.0f}s "
                      f"(attempt {attempt}/{len(RETRY_WAITS) + 1})...", file=sys.stderr)
                _wait(wait)
                continue
            if e.code == 400 and schema and "responseSchema" in config:
                # Some models reject a schema format; the prompt also describes the
                # JSON shape, so drop the schema and try once more.
                del config["responseSchema"]
                continue
            error = RateLimitError if e.code == 429 else RuntimeError
            raise error(f"Gemini error {e.code}: {detail}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"Can't reach Gemini: {e.reason}") from e

    if data is None:
        raise RuntimeError("Gemini gave no response after several tries.")

    # A reply is a list of "parts". Newer models may include "thought" parts
    # (their internal reasoning); we keep only the actual answer text.
    candidates = data.get("candidates") or []
    parts = (candidates[0].get("content") or {}).get("parts", []) if candidates else []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if not text.strip():
        reason = candidates[0].get("finishReason") if candidates else None
        raise RuntimeError(f"Gemini returned no text (finishReason={reason}, "
                           f"promptFeedback={data.get('promptFeedback')})")
    return text.strip()


def generate(prompt, system=None, temperature=0.2, json_mode=False, schema=None):
    """Send one prompt, get the model's reply as a string."""
    if PROVIDER == "ollama":
        return _ollama(prompt, system, temperature, json_mode)
    if PROVIDER == "gemini":
        return _gemini(prompt, system, temperature, json_mode, schema)
    raise RuntimeError(f"Unknown LLM_PROVIDER '{PROVIDER}'. Use 'ollama' or 'gemini'.")


def parse_json(text):
    """Parse a JSON reply, tolerating a ```json ... ``` wrapper some models add."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("\n") + 1:] if "\n" in text else text
        text = text.rsplit("```", 1)[0]
    start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=0)
    return json.loads(text[start:])


def generate_json(prompt, system=None, temperature=0.0, schema=None, tries=2):
    """
    Like generate(), but the reply must be JSON; returns the parsed object.
    Models occasionally return broken JSON, so try again once before giving up.
    """
    last_error = None
    for _ in range(tries):
        reply = generate(prompt, system=system, temperature=temperature,
                         json_mode=True, schema=schema)
        try:
            return parse_json(reply)
        except ValueError as e:
            last_error = e
    raise RuntimeError(f"Model didn't return valid JSON: {last_error}")


if __name__ == "__main__":
    print(f"[{PROVIDER}: {model_name()}]")
    print(generate(" ".join(sys.argv[1:]) or "Say hello in five words."))