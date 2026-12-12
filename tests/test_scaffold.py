"""Acceptance tests for T1 — cce package scaffold.

Checks:
  - `import cce` works
  - Every contract dataclass can be instantiated
  - EvidenceItem.citation produces the exact expected string (with and without year)
  - MockGenerator.generate() is deterministic (same input -> same output)
  - Config module loads and expands ~ in path defaults
"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))


# ---------------------------------------------------------------------------
# import
# ---------------------------------------------------------------------------

def test_import_cce():
    import cce
    assert cce is not None


def test_import_cce_config():
    from cce import config
    assert config is not None


def test_import_cce_contracts():
    from cce import contracts
    assert contracts is not None


def test_import_cce_interfaces():
    from cce import interfaces
    assert interfaces is not None


def test_import_cce_adapters():
    from cce import adapters
    assert adapters is not None


def test_import_mock_generator():
    from cce.adapters import generator_mock
    assert generator_mock is not None


# ---------------------------------------------------------------------------
# contracts — instantiation
# ---------------------------------------------------------------------------

def test_brief_instantiates():
    from cce.contracts import Brief
    b = Brief(id="b1", kind="draft", topic="CVC trends", params={"length": "short"})
    assert b.id == "b1"
    assert b.kind == "draft"
    assert b.topic == "CVC trends"
    assert b.params == {"length": "short"}


def test_evidence_item_instantiates():
    from cce.contracts import EvidenceItem
    e = EvidenceItem(
        text="Some important finding.",
        source_path="docs/foo.pdf",
        title="Foo Doc",
        section="Intro",
        year="2024",
        page_no="3",
        score=0.8,
    )
    assert e.text == "Some important finding."
    assert e.score == 0.8
    assert e.year == "2024"
    assert e.page_no == "3"


def test_evidence_item_default_score():
    from cce.contracts import EvidenceItem
    e = EvidenceItem(
        text="text", source_path="p", title="T", section="S", year="2020", page_no="1"
    )
    assert e.score == 0.0


def test_draft_instantiates():
    from cce.contracts import Draft, EvidenceItem
    ev = EvidenceItem(text="t", source_path="p", title="T", section="S", year="2024", page_no="1")
    d = Draft(
        id="d1",
        brief_id="b1",
        content="Draft content here.",
        model="mock",
        claims=[("Claim A", [0])],
        evidence=[ev],
    )
    assert d.id == "d1"
    assert d.model == "mock"
    assert len(d.evidence) == 1


def test_final_instantiates():
    from cce.contracts import Final
    f = Final(id="f1", brief_id="b1", draft_id="d1", content="Final content.", edited_by="human")
    assert f.id == "f1"
    assert f.edited_by == "human"


def test_reward_instantiates():
    from cce.contracts import Reward
    r = Reward(
        brief_id="b1",
        draft_id="d1",
        value=0.75,
        components={"stylistic": 0.5, "factual": 0.25},
        attribution={"retriever": 0.1},
        method="typed_edit",
    )
    assert r.value == 0.75
    assert r.method == "typed_edit"
    assert "stylistic" in r.components


def test_grounding_report_instantiates():
    from cce.contracts import GroundingReport
    gr = GroundingReport(
        overall=0.9,
        verdicts=[{"claim": "CVCs are growing", "verdict": "supported"}],
    )
    assert gr.overall == 0.9
    assert len(gr.verdicts) == 1


def test_eval_score_instantiates():
    from cce.contracts import EvalScore
    es = EvalScore(
        axes={"grounding": 4, "relevance": 4, "voice": 3, "insight": 4, "coherence": 5},
        rationale={"grounding": "Well cited", "voice": "Matches house tone"},
    )
    assert es.axes["grounding"] == 4
    assert es.axes["coherence"] == 5


def test_exemplar_instantiates():
    from cce.contracts import Exemplar
    ex = Exemplar(text="Great example passage.", source_citation="Intro | Doc (2024) | p.1")
    assert ex.text == "Great example passage."
    assert ex.source_citation == "Intro | Doc (2024) | p.1"


def test_synthetic_pair_instantiates():
    from cce.contracts import SyntheticPair
    sp = SyntheticPair(
        id="sp1",
        strategy="degrade",
        provenance="fixture",
        axis="voice",
        brief={"topic": "CVC trends"},
        positive="This is the positive passage.",
        negative="This is a bland negative.",
        source_citation="Section | Doc (2024) | p.1",
        verified=True,
    )
    assert sp.id == "sp1"
    assert sp.verified is True
    assert sp.axis == "voice"


def test_synthetic_pair_none_fields():
    from cce.contracts import SyntheticPair
    sp = SyntheticPair(
        id="sp2",
        strategy="invert",
        provenance="fixture",
        axis="grounding",
        brief=None,
        positive="Positive text.",
        negative=None,
        source_citation="S | T | p.1",
        verified=False,
    )
    assert sp.brief is None
    assert sp.negative is None


# ---------------------------------------------------------------------------
# EvidenceItem.citation — exact string contract
# ---------------------------------------------------------------------------

def test_citation_with_year():
    from cce.contracts import EvidenceItem
    e = EvidenceItem(
        text="text",
        source_path="docs/foo.pdf",
        title="Foo Title",
        section="Methods",
        year="2023",
        page_no="7",
    )
    assert e.citation == "Methods | Foo Title (2023) | p.7"


def test_citation_without_year():
    from cce.contracts import EvidenceItem
    e = EvidenceItem(
        text="text",
        source_path="docs/bar.pdf",
        title="Bar Title",
        section="Results",
        year="",
        page_no="42",
    )
    assert e.citation == "Results | Bar Title | p.42"


def test_citation_format_from_fixture(fixture_corpus):
    """Verify citation format on the conftest fixture corpus."""
    # Item 0: has year
    e0 = fixture_corpus[0]
    assert e0.citation == "Introduction | CVC Overview 2024 (2024) | p.1"

    # Item 1: has year
    e1 = fixture_corpus[1]
    assert e1.citation == "Strategy | Example Ventures Profile (2023) | p.5"

    # Item 2: no year — no parenthetical
    e2 = fixture_corpus[2]
    assert e2.citation == "Framework | Portfolio Strategy Guide | p.12"


# ---------------------------------------------------------------------------
# MockGenerator — determinism
# ---------------------------------------------------------------------------

def test_mock_generator_deterministic(mock_generator):
    system = "You are a helpful assistant."
    messages = [{"role": "user", "content": "Write about CVC trends."}]
    r1 = mock_generator.generate(system, messages)
    r2 = mock_generator.generate(system, messages)
    assert r1 == r2


def test_mock_generator_different_inputs_differ(mock_generator):
    system = "You are a helpful assistant."
    msg1 = [{"role": "user", "content": "About CVC."}]
    msg2 = [{"role": "user", "content": "About something entirely different."}]
    assert mock_generator.generate(system, msg1) != mock_generator.generate(system, msg2)


def test_mock_generator_model_param_affects_output(mock_generator):
    system = "sys"
    messages = [{"role": "user", "content": "hello"}]
    r_default = mock_generator.generate(system, messages)
    r_with_model = mock_generator.generate(system, messages, model="llama3.1:8b")
    # model=None vs model="llama3.1:8b" should produce different hashes
    assert r_default != r_with_model


def test_mock_generator_no_network():
    """MockGenerator must not make any network calls."""
    import socket
    from cce.adapters.generator_mock import MockGenerator
    gen = MockGenerator()
    original_connect = socket.socket.connect

    def deny_network(self, *args, **kwargs):
        raise RuntimeError("Network access not allowed in mock generator")

    socket.socket.connect = deny_network
    try:
        result = gen.generate("system", [{"role": "user", "content": "test"}])
        assert result  # non-empty
        assert result.startswith("[mock:")
    finally:
        socket.socket.connect = original_connect


def test_mock_generator_output_format():
    from cce.adapters.generator_mock import MockGenerator
    gen = MockGenerator()
    result = gen.generate("sys", [{"role": "user", "content": "hi"}])
    assert result.startswith("[mock:")
    assert len(result) > 6  # at least the prefix + some hash chars


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------

def test_config_expands_tilde():
    import cce.config
    assert "~" not in cce.config.BASE
    assert "~" not in cce.config.DRAFTER_DB


def test_config_defaults_model_and_host():
    """LLM_MODEL and OLLAMA_HOST use their documented defaults (not overridden by acceptance check)."""
    import cce.config
    assert cce.config.LLM_MODEL == "llama3.1:8b"
    assert cce.config.OLLAMA_HOST == "http://localhost:11434"


def test_config_backend_set_by_env():
    """CVC_LLM_BACKEND=mock is set by the acceptance check command."""
    import cce.config
    # The acceptance check sets CVC_LLM_BACKEND=mock, so this must be "mock"
    assert cce.config.LLM_BACKEND == "mock"


# ---------------------------------------------------------------------------
# interfaces — Protocol structure (structural subtype checks)
# ---------------------------------------------------------------------------

def test_mock_generator_satisfies_generator_protocol():
    from cce.interfaces import Generator
    from cce.adapters.generator_mock import MockGenerator
    gen = MockGenerator()
    assert isinstance(gen, Generator)
