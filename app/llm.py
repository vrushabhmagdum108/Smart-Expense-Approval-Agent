"""
One small wrapper around several LLM providers.

Every agent calls `llm.ask_json(system, user)` and gets back a Python dict.
The agents never care WHICH provider is behind it - you switch provider
in the .env file only.

We call the providers' REST APIs directly with `requests` (no SDK, no
framework) so you can see exactly what is sent and received.

Robustness built in:
  - retries on rate limits (HTTP 429) and temporary server errors
  - if the default model was retired, picks an available model automatically
  - if a model does not support JSON mode, asks again without it
  - if the reply is not valid JSON, asks the model once to fix it
"""
import json
import os
import re
import threading
import time

import requests

from app import config


class LLMError(Exception):
    """Raised when the LLM cannot be reached or returns unusable output."""


class ModelNotFound(Exception):
    """The provider says the model name does not exist (any more)."""


class LLMClient:
    def __init__(self, provider: str | None = None, model: str | None = None):
        self.provider = (provider or config.LLM_PROVIDER).lower()
        if self.provider not in config.DEFAULT_MODELS:
            raise LLMError(
                f"Unknown LLM_PROVIDER '{self.provider}'. "
                f"Use one of: {', '.join(config.DEFAULT_MODELS)}"
            )
        self.user_chose_model = bool(model or config.LLM_MODEL)
        self.model = model or config.LLM_MODEL or config.DEFAULT_MODELS[self.provider]
        self.timeout = 120
        self.json_mode = True
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ info
    def api_key(self) -> str:
        env_name = {
            "gemini": "GEMINI_API_KEY",
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "groq": "GROQ_API_KEY",
        }.get(self.provider)
        return os.getenv(env_name, "").strip() if env_name else ""

    def is_configured(self) -> bool:
        return self.provider == "ollama" or bool(self.api_key())

    def describe(self) -> dict:
        return {"provider": self.provider, "model": self.model, "configured": self.is_configured()}

    # ------------------------------------------------------------------ main
    def ask_json(self, system: str, user: str) -> dict:
        """Send a prompt and return the JSON object the model answered with.

        If the model returns broken JSON we ask once more, showing it the
        error. This tiny 'self-repair' step makes the agents much more stable.
        """
        if not self.is_configured():
            raise LLMError(
                f"No API key set for provider '{self.provider}'. "
                "Copy .env.example to .env and add your key."
            )
        text = self._call(system, user)
        try:
            return parse_json(text)
        except ValueError as first_error:
            repair = (
                f"{user}\n\nYour previous answer was not valid JSON ({first_error}). "
                "Reply again with ONLY one valid JSON object, no other text."
            )
            text = self._call(system, repair)
            try:
                return parse_json(text)
            except ValueError as err:
                raise LLMError(f"Model did not return valid JSON: {err}") from err

    # -------------------------------------------------------- call + retries
    def _call(self, system: str, user: str) -> str:
        last_error = None
        model_switched = False
        for attempt in range(4):
            try:
                return getattr(self, f"_call_{self.provider}")(system, user)
            except ModelNotFound as err:
                if model_switched or self.user_chose_model:
                    hint = self._available_hint()
                    raise LLMError(
                        f"Model '{self.model}' is not available for {self.provider}. "
                        f"Set LLM_MODEL in .env to a valid model.{hint}"
                    ) from err
                self._switch_to_available_model()
                model_switched = True
            except requests.HTTPError as err:
                status = err.response.status_code if err.response is not None else 0
                body = err.response.text[:400] if err.response is not None else ""
                last_error = LLMError(f"{self.provider} HTTP {status}: {body}")
                if status in (401, 403):
                    raise LLMError(f"{self.provider} rejected the API key (HTTP {status}). "
                                   f"Check the key in .env. Details: {body}") from err
                if status in (429, 500, 502, 503, 504):
                    time.sleep(3 * (attempt + 1))
                    continue
                raise last_error from err
            except requests.RequestException as err:
                last_error = LLMError(f"Could not reach {self.provider}: {err}")
                time.sleep(2)
        raise last_error or LLMError("LLM call failed")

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
    def _call_gemini(self, system: str, user: str) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        generation = {"temperature": 0}
        if self.json_mode:
            generation["responseMimeType"] = "application/json"
        data = self._post(
            url,
            {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": generation,
            },
            {"x-goog-api-key": self.api_key()},
        )
        try:
            parts = data["candidates"][0]["content"]["parts"]
        except (KeyError, IndexError) as err:
            reason = data.get("promptFeedback") or data.get("candidates", [{}])[0].get("finishReason")
            raise LLMError(f"Gemini returned no text (reason: {reason}).") from err
        return "".join(p.get("text", "") for p in parts if not p.get("thought"))

    def _openai_style(self, base_url: str, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        try:
            data = self._post(f"{base_url}/chat/completions", payload,
                              {"Authorization": f"Bearer {self.api_key()}"})
        except requests.HTTPError as err:
            body = err.response.text if err.response is not None else ""
            status = err.response.status_code if err.response is not None else 0
            if status == 400 and self.json_mode and re.search(r"response_format|json", body, re.I):
                self.json_mode = False          # model has no JSON mode: plain text + our parser
                return self._openai_style(base_url, system, user)
            if status == 400 and "temperature" in body:
                payload.pop("temperature")      # some reasoning models only allow the default
                data = self._post(f"{base_url}/chat/completions", payload,
                                  {"Authorization": f"Bearer {self.api_key()}"})
            else:
                raise
        return data["choices"][0]["message"]["content"] or ""

    def _call_openai(self, system: str, user: str) -> str:
        return self._openai_style("https://api.openai.com/v1", system, user)

    def _call_groq(self, system: str, user: str) -> str:
        return self._openai_style("https://api.groq.com/openai/v1", system, user)

    def _call_anthropic(self, system: str, user: str) -> str:
        data = self._post(
            "https://api.anthropic.com/v1/messages",
            {
                "model": self.model,
                "max_tokens": 2000,
                "temperature": 0,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            },
            {"x-api-key": self.api_key(), "anthropic-version": "2023-06-01"},
        )
        return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")

    def _call_ollama(self, system: str, user: str) -> str:
        data = self._post(
            f"{_ollama_url()}/api/chat",
            {
                "model": self.model,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            },
        )
        return data["message"]["content"]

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
            self.model = chosen

    def _available_hint(self) -> str:
        try:
            models = self.list_models()
        except requests.RequestException:
            return ""
        suggestion = pick_model(self.provider, models)
        return f" Suggested: LLM_MODEL={suggestion}" if suggestion else ""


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
