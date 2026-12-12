"""Factory helper for LLM generators.

Usage:
    from cce.llm import make_generator
    gen = make_generator()          # reads CVC_LLM_BACKEND from env
    gen = make_generator("mock")    # explicit override (useful in tests)

Backends
--------
mock        MockGenerator (deterministic, no network — default for tests)
ollama      OllamaGenerator (stdlib HTTP to local Ollama server)
anthropic   AnthropicGenerator (stub; raises if ANTHROPIC_API_KEY is unset)
"""

import os


def make_generator(backend: str | None = None):
    """Return a Generator instance for the requested backend.

    Parameters
    ----------
    backend:
        One of "mock", "ollama", or "anthropic".  If None, reads
        CVC_LLM_BACKEND from the environment (default "ollama").

    Returns
    -------
    An object implementing the Generator protocol.

    Raises
    ------
    ValueError
        If *backend* is not a recognised value.
    NotImplementedError
        If backend="anthropic" and ANTHROPIC_API_KEY is unset.
    """
    if backend is None:
        backend = os.environ.get("CVC_LLM_BACKEND", "ollama")

    if backend == "mock":
        from cce.adapters.generator_mock import MockGenerator
        return MockGenerator()

    if backend == "ollama":
        from cce.adapters.generator_ollama import OllamaGenerator
        return OllamaGenerator()

    if backend == "anthropic":
        from cce.adapters.generator_anthropic import AnthropicGenerator
        return AnthropicGenerator()

    raise ValueError(
        f"Unknown CVC_LLM_BACKEND {backend!r}. "
        "Valid values: 'mock', 'ollama', 'anthropic'."
    )
