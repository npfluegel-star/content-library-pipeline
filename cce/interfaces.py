"""Typing Protocol interfaces for the CCE.

Concrete implementations live in cce/adapters/ and cce/*.py modules.
Each Protocol defines the contract; implementations are duck-typed.
"""
from typing import Protocol, runtime_checkable

from cce.contracts import (
    Brief,
    Draft,
    EvidenceItem,
    EvalScore,
    Final,
    GroundingReport,
    Reward,
    SyntheticPair,
)


@runtime_checkable
class Retriever(Protocol):
    """Retrieve evidence items from the content library."""

    def retrieve(self, query: str, *, limit: int = 8) -> list[EvidenceItem]:
        ...


@runtime_checkable
class VoiceSpec(Protocol):
    """Supplies the voice guide and exemplars for a specific voice."""

    def system_prompt(self) -> str:
        ...

    def exemplars(self, brief: Brief, k: int = 5) -> list:
        ...


@runtime_checkable
class Generator(Protocol):
    """LLM text generator (Ollama, Mock, Anthropic)."""

    def generate(self, system: str, messages: list, *, model: str | None = None) -> str:
        ...


@runtime_checkable
class GroundingChecker(Protocol):
    """Verify that draft claims are supported by evidence."""

    def check(self, draft: Draft, evidence: list[EvidenceItem]) -> GroundingReport:
        ...


@runtime_checkable
class CaptureStore(Protocol):
    """Durable store for the brief→draft→final→reward flywheel."""

    def save_brief(self, brief: Brief) -> None:
        ...

    def save_draft(self, draft: Draft, grounding: GroundingReport | None = None) -> None:
        ...

    def save_final(self, final: Final) -> None:
        ...

    def pairs(self) -> list:
        ...


@runtime_checkable
class RewardFn(Protocol):
    """Compute a typed-edit Reward from a draft/final pair."""

    def score(self, draft: Draft, final: Final) -> Reward:
        ...


@runtime_checkable
class Evaluator(Protocol):
    """Multi-axis LLM judge that returns an EvalScore."""

    def evaluate(
        self, draft: Draft, evidence: list[EvidenceItem], voice: VoiceSpec
    ) -> EvalScore:
        ...


@runtime_checkable
class SyntheticGenerator(Protocol):
    """Generate synthetic (positive, negative) training pairs."""

    def invert_briefs(self, passages: list) -> list[SyntheticPair]:
        ...

    def degrade(self, passage: str, axis: str) -> SyntheticPair:
        ...
