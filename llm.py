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


def _error_detail(http_error):
    """Pull the human-readable message out of an HTTP error body."""
    body = http_error.read().decode(errors="replace")
    try:
        error = json.loads(body)["error"]
    except Exception:
        return body
    # Gemini sends {"error": {"message": ...}}; Ollama sends {"error": "..."}.
    return error.get("message", str(error)) if isinstance(error, dict) else str(error)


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
        detail = _error_detail(e)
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
        try:
            data = _post_json(GEMINI_URL.format(model=GEMINI_MODEL), payload,
                              headers={"x-goog-api-key": key}, timeout=120)
            break
        except urllib.error.HTTPError as e:
            detail = _error_detail(e)
            if e.code in (429, 503) and wait is not None:
                print(f"  Gemini busy ({e.code}), retrying in {wait}s "
                      f"(attempt {attempt}/{len(RETRY_WAITS) + 1})...", file=sys.stderr)
                time.sleep(wait)
                continue
            if e.code == 400 and schema and "responseSchema" in config:
                # Some models reject a schema format; the prompt also describes the
                # JSON shape, so drop the schema and try once more.
                del config["responseSchema"]
                continue
            raise RuntimeError(f"Gemini error {e.code}: {detail}") from e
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