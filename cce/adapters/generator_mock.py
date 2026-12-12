"""MockGenerator — deterministic offline generator for tests.

Implements the Generator protocol. No network calls are made.
Output is a hex digest of (system, messages, model) — same inputs
always produce the same output, different inputs produce different
outputs with overwhelming probability.
"""
import hashlib


class MockGenerator:
    """Deterministic mock implementing the Generator protocol."""

    def generate(self, system: str, messages: list, *, model: str | None = None) -> str:
        payload = repr((system, messages, model))
        digest = hashlib.sha256(payload.encode()).hexdigest()[:12]
        return f"[mock:{digest}]"
