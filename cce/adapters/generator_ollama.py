"""OllamaGenerator — stdlib-only HTTP generator for a local Ollama server.

POSTs to CVC_OLLAMA_HOST/api/generate using urllib.request + json (no new
dependencies). The Generator protocol is satisfied: generate(system, messages,
*, model=None) -> str.

Messages are serialised as a chat-style prompt string so they can be passed to
the /api/generate endpoint (which takes a single prompt + optional system).
"""

import json
import os
import urllib.error
import urllib.request

import cce.config as _cfg


class OllamaGenerator:
    """Generate text via a local Ollama server (stdlib HTTP only).

    Parameters
    ----------
    host:
        Ollama base URL, e.g. "http://localhost:11434".
        Defaults to CVC_OLLAMA_HOST / cce.config.OLLAMA_HOST.
    model:
        Default model name.  Overridable per-call.
        Defaults to CVC_LLM_MODEL / cce.config.LLM_MODEL.
    timeout:
        HTTP timeout in seconds. Defaults to CVC_OLLAMA_TIMEOUT
        (cce.config.OLLAMA_TIMEOUT, 300s) — LLM generation is slow,
        especially the first (model-load) call and larger models.
    """

    def __init__(
        self,
        host: str | None = None,
        model: str | None = None,
        timeout: int | None = None,
    ) -> None:
        self._host = (host or _cfg.OLLAMA_HOST).rstrip("/")
        self._default_model = model or _cfg.LLM_MODEL
        self._timeout = timeout if timeout is not None else _cfg.OLLAMA_TIMEOUT

    # ------------------------------------------------------------------
    # Generator protocol
    # ------------------------------------------------------------------

    def generate(
        self, system: str, messages: list, *, model: str | None = None
    ) -> str:
        """POST to /api/generate and return the response text.

        Parameters
        ----------
        system:
            System prompt string.
        messages:
            List of message dicts ({"role": str, "content": str}) or plain
            strings.  Converted to a single prompt for the completion endpoint.
        model:
            Override the default model for this call.

        Raises
        ------
        RuntimeError
            If the Ollama host is unreachable or returns a non-200 status.
        """
        chosen_model = model or self._default_model
        prompt = self._format_prompt(messages)
        payload = json.dumps(
            {
                "model": chosen_model,
                "system": system,
                "prompt": prompt,
                "stream": False,
            }
        ).encode()

        url = f"{self._host}/api/generate"
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                body = resp.read().decode()
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"OllamaGenerator: cannot reach Ollama at {self._host!r} — {exc}"
            ) from exc
        except OSError as exc:
            raise RuntimeError(
                f"OllamaGenerator: network error reaching {self._host!r} — {exc}"
            ) from exc

        try:
            data = json.loads(body)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"OllamaGenerator: unexpected response body — {exc}\n{body[:200]}"
            ) from exc

        if "response" not in data:
            raise RuntimeError(
                f"OllamaGenerator: 'response' key missing in reply — {body[:200]}"
            )

        return data["response"]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _format_prompt(messages: list) -> str:
        """Convert a messages list to a plain-text prompt string."""
        parts: list[str] = []
        for msg in messages:
            if isinstance(msg, dict):
                role = msg.get("role", "user").capitalize()
                content = msg.get("content", "")
                parts.append(f"{role}: {content}")
            else:
                parts.append(str(msg))
        return "\n".join(parts)
