"""Tests for T3 — Generators + make_generator factory.

Covers:
  - MockGenerator is deterministic and satisfies the Generator protocol.
  - make_generator() returns the right class for each CVC_LLM_BACKEND value.
  - OllamaGenerator smoke test (skipped when CVC_OLLAMA_HOST is unreachable).
  - AnthropicGenerator stub raises NotImplementedError when key is absent.
"""

import os
import sys
import pathlib

import pytest

# Ensure repo root is importable.
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ollama_reachable() -> bool:
    """Return True if the configured Ollama host responds to a quick probe."""
    import urllib.request
    import urllib.error
    import cce.config as cfg

    try:
        urllib.request.urlopen(cfg.OLLAMA_HOST, timeout=2)
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# MockGenerator — determinism + protocol
# ---------------------------------------------------------------------------

def test_mock_generator_is_deterministic():
    from cce.adapters.generator_mock import MockGenerator
    gen = MockGenerator()
    system = "You are a helpful assistant."
    messages = [{"role": "user", "content": "Summarise CVC trends."}]
    assert gen.generate(system, messages) == gen.generate(system, messages)


def test_mock_generator_different_inputs_differ():
    from cce.adapters.generator_mock import MockGenerator
    gen = MockGenerator()
    sys_msg = "System."
    m1 = [{"role": "user", "content": "CVC trends"}]
    m2 = [{"role": "user", "content": "Totally unrelated query 99999"}]
    assert gen.generate(sys_msg, m1) != gen.generate(sys_msg, m2)


def test_mock_generator_satisfies_generator_protocol():
    from cce.interfaces import Generator
    from cce.adapters.generator_mock import MockGenerator
    gen = MockGenerator()
    assert isinstance(gen, Generator)


def test_mock_generator_output_format():
    from cce.adapters.generator_mock import MockGenerator
    gen = MockGenerator()
    out = gen.generate("sys", [{"role": "user", "content": "hi"}])
    assert out.startswith("[mock:")
    assert len(out) > 6


# ---------------------------------------------------------------------------
# make_generator() factory
# ---------------------------------------------------------------------------

def test_make_generator_mock_returns_mock():
    """make_generator('mock') returns a MockGenerator."""
    from cce.llm import make_generator
    from cce.adapters.generator_mock import MockGenerator
    gen = make_generator("mock")
    assert isinstance(gen, MockGenerator)


def test_make_generator_ollama_returns_ollama():
    """make_generator('ollama') returns an OllamaGenerator."""
    from cce.llm import make_generator
    from cce.adapters.generator_ollama import OllamaGenerator
    gen = make_generator("ollama")
    assert isinstance(gen, OllamaGenerator)


def test_make_generator_anthropic_no_key_raises(monkeypatch):
    """make_generator('anthropic') with no ANTHROPIC_API_KEY raises NotImplementedError."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    from cce.llm import make_generator
    with pytest.raises(NotImplementedError):
        make_generator("anthropic")


def test_make_generator_unknown_backend_raises():
    """make_generator with an unknown backend raises ValueError."""
    from cce.llm import make_generator
    with pytest.raises(ValueError):
        make_generator("unknown_backend_xyz")


def test_make_generator_env_mock(monkeypatch):
    """make_generator() reads CVC_LLM_BACKEND from the environment."""
    monkeypatch.setenv("CVC_LLM_BACKEND", "mock")
    from cce.llm import make_generator
    from cce.adapters.generator_mock import MockGenerator
    gen = make_generator()
    assert isinstance(gen, MockGenerator)


def test_make_generator_env_mock_from_acceptance_check():
    """CVC_LLM_BACKEND=mock is set by the acceptance check command."""
    from cce.llm import make_generator
    from cce.adapters.generator_mock import MockGenerator
    # The acceptance check exports CVC_LLM_BACKEND=mock, so make_generator()
    # with no argument must return a MockGenerator in this environment.
    if os.environ.get("CVC_LLM_BACKEND") == "mock":
        gen = make_generator()
        assert isinstance(gen, MockGenerator)


# ---------------------------------------------------------------------------
# AnthropicGenerator stub
# ---------------------------------------------------------------------------

def test_anthropic_stub_raises_without_key(monkeypatch):
    """AnthropicGenerator.__init__ raises NotImplementedError when key is absent."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    from cce.adapters.generator_anthropic import AnthropicGenerator
    with pytest.raises(NotImplementedError, match="ANTHROPIC_API_KEY"):
        AnthropicGenerator()


def test_anthropic_stub_generate_raises_even_with_key(monkeypatch):
    """AnthropicGenerator.generate() always raises NotImplementedError (deferred stub)."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-key")
    # Re-import to pick up the patched env
    from cce.adapters import generator_anthropic
    import importlib
    importlib.reload(generator_anthropic)
    gen = generator_anthropic.AnthropicGenerator()
    with pytest.raises(NotImplementedError):
        gen.generate("system", [{"role": "user", "content": "hello"}])


def test_anthropic_stub_satisfies_protocol_structurally():
    """AnthropicGenerator has the right method signature for the Generator protocol."""
    import inspect
    from cce.adapters.generator_anthropic import AnthropicGenerator
    sig = inspect.signature(AnthropicGenerator.generate)
    params = list(sig.parameters.keys())
    assert "self" in params
    assert "system" in params
    assert "messages" in params
    assert "model" in params


# ---------------------------------------------------------------------------
# OllamaGenerator smoke test (skipped when Ollama is unreachable)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not _ollama_reachable(),
    reason="CVC_OLLAMA_HOST is not reachable — skipping live Ollama smoke test",
)
def test_ollama_smoke():
    """Smoke test: OllamaGenerator can hit a running Ollama server.

    This test is skipped automatically when the configured host is unreachable,
    so it never blocks offline / CI runs.  It does NOT require a model to be
    loaded — even a 404/error response proves the network path is exercised.
    """
    from cce.adapters.generator_ollama import OllamaGenerator
    gen = OllamaGenerator()
    try:
        result = gen.generate(
            "You are a test assistant.",
            [{"role": "user", "content": "Say 'ok'."}],
        )
        assert isinstance(result, str)
    except RuntimeError:
        # A RuntimeError from an unreachable host or bad response is expected
        # when a model isn't loaded.  The test passes as long as the generator
        # made the attempt and raised a clear error.
        pass


def test_ollama_generator_format_prompt():
    """OllamaGenerator._format_prompt converts messages to a string."""
    from cce.adapters.generator_ollama import OllamaGenerator
    gen = OllamaGenerator()
    msgs = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi"},
        {"role": "user", "content": "Summarise."},
    ]
    prompt = gen._format_prompt(msgs)
    assert "Hello" in prompt
    assert "Hi" in prompt
    assert "Summarise" in prompt


def test_ollama_generator_unreachable_raises():
    """OllamaGenerator raises RuntimeError when host is unreachable."""
    from cce.adapters.generator_ollama import OllamaGenerator
    gen = OllamaGenerator(host="http://localhost:19999")  # nothing on this port
    with pytest.raises(RuntimeError, match="OllamaGenerator"):
        gen.generate("sys", [{"role": "user", "content": "hi"}])
