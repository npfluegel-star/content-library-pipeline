"""Frozen dataclass contracts for the Content Cognition Engine.

Citation format (matches mcp_server.py / scripts/search.py):
    f"{section} | {title}{yr} | p.{page_no}"
    where yr = f" ({year})" if year else ""

year and page_no are always strings (mirroring the FTS5/chunk schema).
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Brief:
    id: str
    kind: str
    topic: str
    params: dict


@dataclass(frozen=True)
class EvidenceItem:
    text: str
    source_path: str
    title: str
    section: str
    year: str
    page_no: str
    score: float = 0.0

    @property
    def citation(self) -> str:
        yr = f" ({self.year})" if self.year else ""
        return f"{self.section} | {self.title}{yr} | p.{self.page_no}"


@dataclass(frozen=True)
class Draft:
    id: str
    brief_id: str
    content: str
    model: str
    claims: list
    evidence: list


@dataclass(frozen=True)
class Final:
    id: str
    brief_id: str
    draft_id: str
    content: str
    edited_by: str


@dataclass(frozen=True)
class Reward:
    brief_id: str
    draft_id: str
    value: float
    components: dict
    attribution: dict
    method: str


@dataclass(frozen=True)
class GroundingReport:
    overall: float
    verdicts: list


@dataclass(frozen=True)
class EvalScore:
    axes: dict
    rationale: dict


@dataclass(frozen=True)
class Exemplar:
    text: str
    source_citation: str


@dataclass(frozen=True)
class SyntheticPair:
    id: str
    strategy: str
    provenance: str
    axis: str
    brief: dict | None
    positive: str
    negative: str | None
    source_citation: str
    verified: bool
