"""
One small client for several LLM providers: Gemini, OpenAI, Anthropic, Groq, Ollama.

Every agent calls `llm.ask_json(system, user)` and gets back a Python dict.
The agents never care WHICH provider is behind it.

We call the providers' REST APIs directly with `requests` (no SDK, no
framework) so you can see exactly what is sent and received.

Concepts in this file (syllabus numbers):
  54-55  generation parameters: temperature, top_p, top_k, max_tokens, stop
  63-64  calling different LLM APIs with one interface
  68     structured output (JSON mode) + self-repair of broken JSON
  75     caching identical requests to save time and money
  80     embeddings (vectors) for dense retrieval
  130    logging, retries with back-off, graceful fallbacks
  134    observability: every call records model, latency and tokens

Robustness built in:
  - retries on rate limits (HTTP 429) and temporary server errors
  - if the default model was retired, picks an available model automatically
  - if a model does not support a parameter (e.g. top_k), drops it and retries
  - if the reply was cut off by max_tokens, says so clearly
"""
import hashlib
import json
import logging
import os
import re
import threading
import time

import numpy as np
import requests

from app import config
from app.settings import GenParams

log = logging.getLogger("llm")

# ---------------------------------------------------------------- tracing
_local = threading.local()   # each agent runs in its own thread -> its own trace


def start_trace() -> None:
    """Start collecting LLM calls made by the current thread (one agent)."""
    _local.calls = []


def end_trace() -> list[dict]:
    """Return the LLM calls made since start_trace() and stop collecting."""
    calls = getattr(_local, "calls", None) or []
    _local.calls = None
    return calls


def _record(entry: dict) -> None:
    if getattr(_local, "calls", None) is not None:
        _local.calls.append(entry)


# ---------------------------------------------------------------- caching
_cache: dict[str, str] = {}
_cache_lock = threading.Lock()
_embed_cache: dict[str, list[float]] = {}


def clear_cache() -> int:
    with _cache_lock:
        count = len(_cache)
        _cache.clear()
    return count


class LLMError(Exception):
    """Raised when the LLM cannot be reached or returns unusable output."""


class ModelNotFound(Exception):
    """The provider says the model name does not exist (any more)."""


# Which generation parameters each provider understands (shown in the UI).
SUPPORTED_PARAMS = {
    "gemini": ["temperature", "top_p", "top_k", "max_tokens", "stop"],
    "openai": ["temperature", "top_p", "max_tokens", "stop"],
    "groq": ["temperature", "top_p", "max_tokens", "stop"],
    "anthropic": ["temperature", "top_p", "top_k", "max_tokens", "stop"],
    "ollama": ["temperature", "top_p", "top_k", "max_tokens", "stop"],
}
EMBEDDING_PROVIDERS = ("gemini", "openai", "ollama")

# Words in an HTTP 400 error that tell us which parameter the model rejected.
PARAM_HINTS = {
    "top_k": ("topk", "top_k"),
    "top_p": ("topp", "top_p"),
    "stop": ("stop_sequences", "stopsequences", "'stop'", '"stop"'),
    "temperature": ("temperature",),
}


def api_key_for(provider: str) -> str:
    env_name = {
        "gemini": "GEMINI_API_KEY",
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "groq": "GROQ_API_KEY",
    }.get(provider)
    return os.getenv(env_name, "").strip() if env_name else ""


def configured_providers() -> list[dict]:
    """Providers that can be selected in the UI (ollama needs no key)."""
    return [
        {"provider": p, "default_model": m, "configured": p == "ollama" or bool(api_key_for(p)),
         "params": SUPPORTED_PARAMS[p], "embeddings": p in EMBEDDING_PROVIDERS}
        for p, m in config.DEFAULT_MODELS.items()
    ]


class LLMClient:
    def __init__(self, provider: str | None = None, model: str | None = None,
                 params: GenParams | None = None, use_cache: bool = False):
        self.provider = (provider or config.LLM_PROVIDER).lower().strip()
        if self.provider not in config.DEFAULT_MODELS:
            raise LLMError(f"Unknown LLM_PROVIDER '{self.provider}'. Use one of: {', '.join(config.DEFAULT_MODELS)}")
        same_as_env = not provider or provider.lower() == config.LLM_PROVIDER
        explicit = model or (config.LLM_MODEL if same_as_env else "")
        self.user_chose_model = bool(explicit)
        self.model = explicit or config.DEFAULT_MODELS[self.provider]
        self.embed_model = config.EMBED_MODELS.get(self.provider, "")
        self.params = params or GenParams()
        self.use_cache = use_cache
        self.timeout = 120
        self._unsupported: set[str] = set()     # params this model rejected
        self._json_mode_ok = True
        self._max_completion_tokens = False     # newer OpenAI models renamed max_tokens
        self._lock = threading.Lock()
        self.notes: list[str] = []              # human-readable notes shown in the UI

    # ------------------------------------------------------------------ info
    def api_key(self) -> str:
        return api_key_for(self.provider)

    def is_configured(self) -> bool:
        return self.provider == "ollama" or bool(self.api_key())

    def describe(self) -> dict:
        return {"provider": self.provider, "model": self.model, "configured": self.is_configured(),
                "params": SUPPORTED_PARAMS[self.provider], "embeddings": self.provider in EMBEDDING_PROVIDERS}

    def _note(self, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)
            log.info("note: %s", text)

    def ping(self) -> dict:
        """Tiny real call to check that the key, provider and model work."""
        started = time.perf_counter()
        start_trace()
        try:
            reply = self.ask_json("You are a health check. Reply with JSON only.",
                                  'Reply with exactly this JSON: {"status": "ok"}',
                                  params=GenParams(temperature=0, max_tokens=1024))
        finally:
            calls = end_trace()
        return {
            "ok": str(reply.get("status", "")).lower() == "ok",
            "provider": self.provider,
            "model": self.model,
            "ms": int((time.perf_counter() - started) * 1000),
            "tokens": sum(c["tokens_in"] + c["tokens_out"] for c in calls),
        }

    # ------------------------------------------------------------- public API
    def ask_json(self, system: str, user: str, params: GenParams | None = None) -> dict:
        """Ask for ONE JSON object. Broken JSON gets one self-repair attempt."""
        self._check_ready()
        text = self._generate(system, user, True, params)
        try:
            return parse_json(text)
        except ValueError as first_error:
            repair = (f"{user}\n\nYour previous answer was not valid JSON ({first_error}). "
                      "Reply again with ONLY one valid JSON object, no other text.")
            text = self._generate(system, repair, True, params)
            try:
                return parse_json(text)
            except ValueError as err:
                raise LLMError(f"Model did not return valid JSON: {err}") from err

    def ask_text(self, system: str, user: str, params: GenParams | None = None) -> str:
        """Ask for free text (used by the Playground to show sampling effects)."""
        self._check_ready()
        return self._generate(system, user, False, params)

    def embed(self, texts: list[str]) -> np.ndarray:
        """Turn texts into unit-length vectors (dense embeddings)."""
        self._check_ready()
        if self.provider not in EMBEDDING_PROVIDERS:
            raise LLMError(f"{self.provider} has no embeddings API. Use Keyword (TF-IDF) search, "
                           f"or switch the provider to gemini, openai or ollama.")
        vectors: list = []
        missing = []
        for i, text in enumerate(texts):
            cached = _embed_cache.get(f"{self.provider}|{self.embed_model}|{text}")
            vectors.append(cached)
            if cached is None:
                missing.append(i)
        if missing:
            started = time.perf_counter()
            fresh = self._embed_with_fallback([texts[i] for i in missing])
            for i, vec in zip(missing, fresh):
                vectors[i] = vec
                _embed_cache[f"{self.provider}|{self.embed_model}|{texts[i]}"] = vec
            _record({"kind": "embed", "model": self.embed_model, "ms": int((time.perf_counter() - started) * 1000),
                     "tokens_in": sum(approx_tokens(texts[i]) for i in missing), "tokens_out": 0,
                     "cached": False, "retries": 0})
        matrix = np.array(vectors, dtype=float)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return matrix / norms

    # --------------------------------------------------------- core request
    def _check_ready(self):
        if not self.is_configured():
            raise LLMError(f"No API key set for provider '{self.provider}'. "
                           "Copy .env.example to .env and add your key.")

    def _active_params(self, params: GenParams) -> dict:
        p = {"temperature": params.temperature, "max_tokens": params.max_tokens}
        if params.top_p < 1:
            p["top_p"] = params.top_p
        if params.top_k > 0:
            p["top_k"] = params.top_k
        stops = [s for s in params.stop if s][:4]
        if stops:
            p["stop"] = stops
        for name in ("top_p", "top_k", "stop", "temperature"):
            if name in p and (name in self._unsupported or name not in SUPPORTED_PARAMS[self.provider]):
                self._note(f"{name} is not supported by {self.provider}/{self.model}, so it was ignored")
                p.pop(name)
        if self.provider == "anthropic" and p.get("temperature", 0) > 1:
            self._note("Claude accepts temperature 0-1, so it was capped at 1.0")
            p["temperature"] = 1.0
        return p

    def _generate(self, system, user, json_mode, params) -> str:
        params = params or self.params
        key = None
        if self.use_cache:
            key = hashlib.sha256(json.dumps([self.provider, self.model, system, user, json_mode,
                                             params.model_dump()]).encode()).hexdigest()
            with _cache_lock:
                if key in _cache:
                    _record({"kind": "chat", "model": self.model, "ms": 0, "tokens_in": 0, "tokens_out": 0,
                             "cached": True, "retries": 0})
                    return _cache[key]

        last_error = None
        model_switched = False
        retries = 0
        attempt = 0
        fixes = 0
        while attempt < 5 and fixes < 6:
            started = time.perf_counter()
            active = self._active_params(params)
            send = dict(active)
            if "temperature" in self._unsupported:
                send.pop("temperature", None)
            try:
                text, tokens_in, tokens_out, cut = getattr(self, f"_req_{self.provider}")(
                    system, user, json_mode and self._json_mode_ok, send)
            except ModelNotFound as err:
                if model_switched or self.user_chose_model:
                    raise LLMError(f"Model '{self.model}' is not available for {self.provider}. "
                                   f"Set a valid model.{self._available_hint()}") from err
                self._switch_to_available_model()
                model_switched = True
                continue
            except requests.HTTPError as err:
                status = err.response.status_code if err.response is not None else 0
                body = err.response.text[:600] if err.response is not None else ""
                if status in (401, 403):
                    raise LLMError(f"{self.provider} rejected the API key (HTTP {status}). "
                                   f"Check the key in .env. Details: {body[:300]}") from err
                if status == 400 and self._handle_bad_param(body, send, json_mode):
                    fixes += 1
                    continue                                   # parameter dropped, try again
                if status in (429, 500, 502, 503, 504) and attempt < 4:
                    wait = min(4 * (attempt + 1), 16)
                    log.warning("%s HTTP %s, retry in %ss", self.provider, status, wait)
                    retries += 1
                    attempt += 1
                    last_error = LLMError(f"{self.provider} HTTP {status}: {body[:300]}")
                    time.sleep(wait)
                    continue
                if status == 429:
                    raise LLMError(f"{self.provider} rate limit reached (HTTP 429). Free tiers allow only a few "
                                   f"requests per minute - wait a minute and try again.") from err
                raise LLMError(f"{self.provider} HTTP {status}: {body[:300]}") from err
            except requests.RequestException as err:
                last_error = LLMError(f"Could not reach {self.provider}: {err}")
                retries += 1
                attempt += 1
                time.sleep(2)
                continue

            ms = int((time.perf_counter() - started) * 1000)
            _record({"kind": "chat", "model": self.model, "ms": ms, "tokens_in": tokens_in,
                     "tokens_out": tokens_out, "cached": False, "retries": retries, "truncated": cut,
                     "params": send})
            log.info("%s/%s %d ms, tokens in=%d out=%d%s", self.provider, self.model, ms, tokens_in,
                     tokens_out, " (cut off)" if cut else "")
            if cut and json_mode:
                raise LLMError(f"The reply was cut off because Max tokens ({send.get('max_tokens')}) is too "
                               f"small for this answer. Increase Max tokens in Run settings.")
            if key:
                with _cache_lock:
                    if len(_cache) > 500:
                        _cache.clear()
                    _cache[key] = text
            return text
        raise last_error or LLMError("LLM call failed")

    def _handle_bad_param(self, body: str, sent: dict, json_mode: bool) -> bool:
        """A 400 that names one of our optional parameters: drop it and retry."""
        low = body.lower()
        if self.provider in ("openai", "groq") and "max_tokens" in low and not self._max_completion_tokens:
            self._max_completion_tokens = True
            return True
        for name, hints in PARAM_HINTS.items():
            if name in sent and name not in self._unsupported and any(h in low for h in hints):
                self._unsupported.add(name)
                self._note(f"{self.provider}/{self.model} rejected {name}, so it is ignored from now on")
                return True
        if json_mode and self._json_mode_ok and re.search(r"response_format|responsemimetype|json", low):
            self._json_mode_ok = False
            self._note("this model has no JSON mode - using plain text + our JSON parser")
            return True
        return False

    def _post(self, url: str, payload: dict, headers: dict | None = None) -> dict:
        resp = requests.post(url, json=payload, headers=headers or {}, timeout=self.timeout)
        if resp.status_code == 404 or (
            resp.status_code == 400 and re.search(r"model.{0,60}(does not exist|not found)|"
                                                  r"model_not_found|decommissioned|invalid model",
                                                  resp.text, re.IGNORECASE)
        ):
            raise ModelNotFound(resp.text[:300])
        resp.raise_for_status()
        return resp.json()

    def _get(self, url: str, headers: dict | None = None) -> dict:
        resp = requests.get(url, headers=headers or {}, timeout=30)
        resp.raise_for_status()
        return resp.json()

    # ------------------------------------------------------------- providers
    # Each returns (text, tokens_in, tokens_out, was_cut_off_by_max_tokens).
    def _req_gemini(self, system, user, json_mode, p):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        gen = {"maxOutputTokens": p["max_tokens"]}
        if "temperature" in p:
            gen["temperature"] = p["temperature"]
        if "top_p" in p:
            gen["topP"] = p["top_p"]
        if "top_k" in p:
            gen["topK"] = p["top_k"]
        if "stop" in p:
            gen["stopSequences"] = p["stop"]
        if json_mode:
            gen["responseMimeType"] = "application/json"
        data = self._post(url, {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": gen,
        }, {"x-goog-api-key": self.api_key()})
        meta = data.get("usageMetadata", {})
        tokens_in = meta.get("promptTokenCount") or 0
        tokens_out = (meta.get("candidatesTokenCount") or 0) + (meta.get("thoughtsTokenCount") or 0)
        try:
            cand = data["candidates"][0]
        except (KeyError, IndexError) as err:
            raise LLMError(f"Gemini returned no answer (reason: {data.get('promptFeedback')}).") from err
        finish = cand.get("finishReason", "")
        text = "".join(x.get("text", "") for x in cand.get("content", {}).get("parts", []) if not x.get("thought"))
        if finish in ("SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "RECITATION"):
            raise LLMError(f"Gemini blocked the answer (finishReason={finish}).")
        return text, tokens_in, tokens_out, finish == "MAX_TOKENS"

    def _openai_style(self, base_url, system, user, json_mode, p):
        payload = {"model": self.model,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        payload["max_completion_tokens" if self._max_completion_tokens else "max_tokens"] = p["max_tokens"]
        for ours, theirs in (("temperature", "temperature"), ("top_p", "top_p"), ("stop", "stop")):
            if ours in p:
                payload[theirs] = p[ours]
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        data = self._post(f"{base_url}/chat/completions", payload, {"Authorization": f"Bearer {self.api_key()}"})
        usage = data.get("usage") or {}
        choice = data["choices"][0]
        return (choice["message"].get("content") or "", usage.get("prompt_tokens") or 0,
                usage.get("completion_tokens") or 0, choice.get("finish_reason") == "length")

    def _req_openai(self, *args):
        return self._openai_style("https://api.openai.com/v1", *args)

    def _req_groq(self, *args):
        return self._openai_style("https://api.groq.com/openai/v1", *args)

    def _req_anthropic(self, system, user, json_mode, p):
        payload = {"model": self.model, "max_tokens": p["max_tokens"], "system": system,
                   "messages": [{"role": "user", "content": user}]}
        for ours, theirs in (("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k"),
                             ("stop", "stop_sequences")):
            if ours in p:
                payload[theirs] = p[ours]
        data = self._post("https://api.anthropic.com/v1/messages", payload,
                          {"x-api-key": self.api_key(), "anthropic-version": "2023-06-01"})
        usage = data.get("usage") or {}
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        return text, usage.get("input_tokens") or 0, usage.get("output_tokens") or 0, \
            data.get("stop_reason") == "max_tokens"

    def _req_ollama(self, system, user, json_mode, p):
        options = {"num_predict": p["max_tokens"]}
        for name in ("temperature", "top_p", "top_k", "stop"):
            if name in p:
                options[name] = p[name]
        payload = {"model": self.model, "stream": False, "options": options,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if json_mode:
            payload["format"] = "json"
        data = self._post(f"{_ollama_url()}/api/chat", payload)
        return (data["message"]["content"], data.get("prompt_eval_count") or 0, data.get("eval_count") or 0,
                data.get("done_reason") == "length")

    # ------------------------------------------------------------ embeddings
    def _embed_with_fallback(self, texts: list[str]) -> list[list[float]]:
        try:
            try:
                return self._embed_request(texts)
            except ModelNotFound:
                candidates = self.list_embedding_models()
                if not candidates:
                    extra = " Run 'ollama pull nomic-embed-text' first." if self.provider == "ollama" else ""
                    raise LLMError(f"Embedding model '{self.embed_model}' is not available.{extra}") from None
                log.warning("embedding model %s not available, switching to %s", self.embed_model, candidates[0])
                self.embed_model = candidates[0]
                return self._embed_request(texts)
        except requests.HTTPError as err:
            body = err.response.text[:300] if err.response is not None else str(err)
            raise LLMError(f"Embedding request failed: {body}") from err
        except requests.RequestException as err:
            raise LLMError(f"Could not reach {self.provider} for embeddings: {err}") from err

    def _embed_request(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), 90):
            batch = texts[start:start + 90]
            if self.provider == "gemini":
                m = self.embed_model
                data = self._post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{m}:batchEmbedContents",
                    {"requests": [{"model": f"models/{m}", "content": {"parts": [{"text": t}]}} for t in batch]},
                    {"x-goog-api-key": self.api_key()})
                out += [e["values"] for e in data["embeddings"]]
            elif self.provider == "openai":
                data = self._post("https://api.openai.com/v1/embeddings", {"model": self.embed_model, "input": batch},
                                  {"Authorization": f"Bearer {self.api_key()}"})
                out += [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])]
            else:
                data = self._post(f"{_ollama_url()}/api/embed", {"model": self.embed_model, "input": batch})
                out += data["embeddings"]
        return out

    def list_embedding_models(self) -> list[str]:
        try:
            if self.provider == "gemini":
                data = self._get("https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
                                 {"x-goog-api-key": self.api_key()})
                return [m["name"].removeprefix("models/") for m in data.get("models", [])
                        if "embedContent" in m.get("supportedGenerationMethods", [])]
            if self.provider == "openai":
                data = self._get("https://api.openai.com/v1/models", {"Authorization": f"Bearer {self.api_key()}"})
                return sorted([m["id"] for m in data.get("data", []) if "embedding" in m["id"]])
            data = self._get(f"{_ollama_url()}/api/tags")
            return [m["name"] for m in data.get("models", []) if "embed" in m["name"]]
        except requests.RequestException:
            return []

    # ----------------------------------------------------- model auto-pick
    def list_models(self) -> list[str]:
        """Ask the provider which models this API key can use."""
        if self.provider == "gemini":
            data = self._get("https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
                             {"x-goog-api-key": self.api_key()})
            return [m["name"].removeprefix("models/") for m in data.get("models", [])
                    if "generateContent" in m.get("supportedGenerationMethods", [])]
        if self.provider in ("openai", "groq"):
            base = "https://api.openai.com/v1" if self.provider == "openai" else "https://api.groq.com/openai/v1"
            data = self._get(f"{base}/models", {"Authorization": f"Bearer {self.api_key()}"})
            return [m["id"] for m in data.get("data", [])]
        if self.provider == "anthropic":
            data = self._get("https://api.anthropic.com/v1/models?limit=100",
                             {"x-api-key": self.api_key(), "anthropic-version": "2023-06-01"})
            return [m["id"] for m in data.get("data", [])]
        data = self._get(f"{_ollama_url()}/api/tags")
        return [m["name"] for m in data.get("models", [])]

    def _switch_to_available_model(self) -> None:
        with self._lock:
            try:
                models = self.list_models()
            except requests.RequestException as err:
                raise LLMError(f"Model '{self.model}' not found and the model list could not be read: {err}") from err
            chosen = pick_model(self.provider, models)
            if not chosen:
                extra = " Run 'ollama pull llama3.1' first." if self.provider == "ollama" else ""
                raise LLMError(f"Model '{self.model}' not found and no suitable model is available "
                               f"for {self.provider}.{extra}")
            print(f"[llm] '{self.model}' is not available - switching to '{chosen}'")
            log.warning("model %s not available, switched to %s", self.model, chosen)
            self._note(f"model '{self.model}' is retired, switched automatically to '{chosen}'")
            self.model = chosen

    def _available_hint(self) -> str:
        try:
            suggestion = pick_model(self.provider, self.list_models())
        except requests.RequestException:
            return ""
        return f" Suggested: {suggestion}" if suggestion else ""


# ---------------------------------------------------------------- helpers
EXCLUDE = re.compile(r"embed|tts|audio|image|vision|live|whisper|guard|moderation|realtime|transcribe|"
                     r"search|dall-e|davinci|babbage|instruct|robotics|computer|omni|veo|imagen|"
                     r"learnlm|aqa|gemma", re.IGNORECASE)


def _version_key(name: str):
    return [int(n) for n in re.findall(r"\d+", name)]


def pick_model(provider: str, models: list[str]) -> str | None:
    """Choose a fast, cheap, general chat model from the provider's list."""
    usable = [m for m in models if not EXCLUDE.search(m)]
    if not usable:
        return None
    if provider == "gemini":
        stable = [m for m in usable if "flash" in m and "lite" not in m
                  and not re.search(r"preview|exp|latest|thinking|\d{3}$", m)]
        pool = stable or [m for m in usable if "flash" in m] or usable
        return sorted(pool, key=_version_key, reverse=True)[0]
    if provider == "openai":
        minis = [m for m in usable if re.fullmatch(r"gpt-[\d.o]+-mini", m)]
        pool = minis or [m for m in usable if m.startswith("gpt-")] or usable
        return sorted(pool, key=_version_key, reverse=True)[0]
    if provider == "groq":
        for preferred in ("openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.3-70b-versatile"):
            if preferred in usable:
                return preferred
        return usable[0]
    if provider == "anthropic":
        haiku = [m for m in usable if "haiku" in m]
        return (haiku or usable)[0]       # the API lists newest models first
    return usable[0]


def _ollama_url() -> str:
    return os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")


def approx_tokens(text: str) -> int:
    """Rule of thumb: about 4 characters per token for English text."""
    return max(1, round(len(text) / 4)) if text else 0


def parse_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply (handles ```json fences)."""
    if not text or not text.strip():
        raise ValueError("empty reply")
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)        # reasoning models
    cleaned = re.sub(r"^```(?:json)?|```$", "", cleaned.strip(), flags=re.MULTILINE).strip()
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise ValueError("no JSON object found")
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("JSON is not an object")
    return value
