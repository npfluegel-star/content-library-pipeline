"""SqliteCaptureStore — durable SQLite store for the brief→draft→final→reward flywheel.

Schema lives at CVC_DRAFTER_DB (default ~/.cvc-drafter/drafter.db) and is
independent of the content library database ($CVC_BASE/db/library.db),
which is wiped on every `make index`.

The db_path is read dynamically from os.environ at instantiation time so
that tests can monkeypatch CVC_DRAFTER_DB without reloading config modules.
"""

import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from cce.contracts import Brief, Draft, EvidenceItem, Final, GroundingReport, Reward


_DDL = """
CREATE TABLE IF NOT EXISTS briefs (
    id          TEXT PRIMARY KEY,
    kind        TEXT,
    topic       TEXT,
    params_json TEXT,
    created_at  TEXT
);
CREATE TABLE IF NOT EXISTS drafts (
    id             TEXT PRIMARY KEY,
    brief_id       TEXT,
    content        TEXT,
    model          TEXT,
    claims_json    TEXT,
    evidence_json  TEXT,
    grounding_json TEXT,
    created_at     TEXT
);
CREATE TABLE IF NOT EXISTS finals (
    id         TEXT PRIMARY KEY,
    brief_id   TEXT,
    draft_id   TEXT,
    content    TEXT,
    edited_by  TEXT,
    created_at TEXT
);
CREATE TABLE IF NOT EXISTS rewards (
    id              TEXT PRIMARY KEY,
    brief_id        TEXT,
    draft_id        TEXT,
    final_id        TEXT,
    value           REAL,
    components_json TEXT,
    attribution_json TEXT,
    method          TEXT,
    created_at      TEXT
);
CREATE TABLE IF NOT EXISTS eval_runs (
    id          TEXT PRIMARY KEY,
    kind        TEXT,
    target_id   TEXT,
    axes_json   TEXT,
    metrics_json TEXT,
    judge_model TEXT,
    created_at  TEXT
);
CREATE TABLE IF NOT EXISTS synthetic (
    id              TEXT PRIMARY KEY,
    strategy        TEXT,
    provenance      TEXT,
    axis            TEXT,
    brief_json      TEXT,
    positive_text   TEXT,
    negative_text   TEXT,
    source_citation TEXT,
    verified        INTEGER,
    created_at      TEXT
);
"""


class SqliteCaptureStore:
    """Persist brief→draft→final→reward tuples in a local SQLite database.

    Parameters
    ----------
    db_path:
        Path to the SQLite file.  Defaults to the value of the
        ``CVC_DRAFTER_DB`` environment variable, or ``~/.cvc-drafter/drafter.db``
        if the variable is unset.  The parent directory is created on first use.
    """

    def __init__(self, db_path: str | None = None) -> None:
        if db_path is None:
            db_path = os.environ.get(
                "CVC_DRAFTER_DB", "~/.cvc-drafter/drafter.db"
            )
        self._db_path = str(Path(db_path).expanduser())
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(_DDL)

    # ------------------------------------------------------------------
    # CaptureStore protocol
    # ------------------------------------------------------------------

    def save_brief(self, brief: Brief) -> None:
        """Persist a Brief to the briefs table."""
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO briefs"
                " (id, kind, topic, params_json, created_at)"
                " VALUES (?,?,?,?,?)",
                (
                    brief.id,
                    brief.kind,
                    brief.topic,
                    json.dumps(brief.params),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

    def save_draft(
        self, draft: Draft, grounding: "GroundingReport | None" = None
    ) -> None:
        """Persist a Draft (and optional GroundingReport) to the drafts table."""
        grounding_json: str | None = None
        if grounding is not None:
            grounding_json = json.dumps(
                {"overall": grounding.overall, "verdicts": grounding.verdicts}
            )

        ev_json = json.dumps(
            [
                {
                    "text": ev.text,
                    "source_path": ev.source_path,
                    "title": ev.title,
                    "section": ev.section,
                    "year": ev.year,
                    "page_no": ev.page_no,
                    "score": ev.score,
                }
                for ev in draft.evidence
            ]
        )

        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO drafts"
                " (id, brief_id, content, model, claims_json,"
                "  evidence_json, grounding_json, created_at)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (
                    draft.id,
                    draft.brief_id,
                    draft.content,
                    draft.model,
                    json.dumps(draft.claims),
                    ev_json,
                    grounding_json,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

    def save_final(
        self, final: Final, reward: "Reward | None" = None
    ) -> None:
        """Persist a Final and optional Reward to their respective tables."""
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO finals"
                " (id, brief_id, draft_id, content, edited_by, created_at)"
                " VALUES (?,?,?,?,?,?)",
                (
                    final.id,
                    final.brief_id,
                    final.draft_id,
                    final.content,
                    final.edited_by,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            if reward is not None:
                conn.execute(
                    "INSERT OR REPLACE INTO rewards"
                    " (id, brief_id, draft_id, final_id, value,"
                    "  components_json, attribution_json, method, created_at)"
                    " VALUES (?,?,?,?,?,?,?,?,?)",
                    (
                        str(uuid.uuid4()),
                        reward.brief_id,
                        reward.draft_id,
                        final.id,
                        reward.value,
                        json.dumps(reward.components),
                        json.dumps(reward.attribution),
                        reward.method,
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )

    def pairs(
        self, kind: str | None = None
    ) -> Iterator[tuple["Brief", "Draft", "Final | None", "Reward | None"]]:
        """Yield (brief, draft, final, reward) tuples from the store.

        Parameters
        ----------
        kind:
            If provided, filter by briefs.kind (e.g. "draft").
        """
        with self._connect() as conn:
            if kind is not None:
                brief_rows = conn.execute(
                    "SELECT id FROM briefs WHERE kind=?", (kind,)
                ).fetchall()
            else:
                brief_rows = conn.execute("SELECT id FROM briefs").fetchall()

            for brow in brief_rows:
                brief = self._load_brief(conn, brow["id"])
                if brief is None:
                    continue
                draft_rows = conn.execute(
                    "SELECT id FROM drafts WHERE brief_id=?", (brief.id,)
                ).fetchall()
                for drow in draft_rows:
                    draft = self._load_draft(conn, drow["id"])
                    if draft is None:
                        continue
                    final, reward = self._load_final_reward(conn, draft.id)
                    yield (brief, draft, final, reward)

    # ------------------------------------------------------------------
    # Lookup helpers (used by CLI subcommands)
    # ------------------------------------------------------------------

    def get_brief(self, brief_id: str) -> "Brief | None":
        """Return a Brief by id, or None if not found."""
        with self._connect() as conn:
            return self._load_brief(conn, brief_id)

    def get_draft(self, draft_id: str) -> "Draft | None":
        """Return a Draft by id, or None if not found."""
        with self._connect() as conn:
            return self._load_draft(conn, draft_id)

    # ------------------------------------------------------------------
    # Private row-loading helpers
    # ------------------------------------------------------------------

    def _load_brief(self, conn: sqlite3.Connection, brief_id: str) -> "Brief | None":
        row = conn.execute(
            "SELECT * FROM briefs WHERE id=?", (brief_id,)
        ).fetchone()
        if row is None:
            return None
        return Brief(
            id=row["id"],
            kind=row["kind"],
            topic=row["topic"],
            params=json.loads(row["params_json"] or "{}"),
        )

    def _load_draft(self, conn: sqlite3.Connection, draft_id: str) -> "Draft | None":
        row = conn.execute(
            "SELECT * FROM drafts WHERE id=?", (draft_id,)
        ).fetchone()
        if row is None:
            return None
        ev_data = json.loads(row["evidence_json"] or "[]")
        evidence = [EvidenceItem(**ev) for ev in ev_data]
        claims_raw = json.loads(row["claims_json"] or "[]")
        # claims may be stored as [[text, [indices]], ...] — convert to tuples
        claims = [
            (c[0], c[1])
            if isinstance(c, (list, tuple)) and len(c) == 2
            else c
            for c in claims_raw
        ]
        return Draft(
            id=row["id"],
            brief_id=row["brief_id"],
            content=row["content"],
            model=row["model"],
            claims=claims,
            evidence=evidence,
        )

    def _load_final_reward(
        self, conn: sqlite3.Connection, draft_id: str
    ) -> tuple["Final | None", "Reward | None"]:
        final_row = conn.execute(
            "SELECT * FROM finals WHERE draft_id=?", (draft_id,)
        ).fetchone()
        if final_row is None:
            return None, None

        final = Final(
            id=final_row["id"],
            brief_id=final_row["brief_id"],
            draft_id=final_row["draft_id"],
            content=final_row["content"],
            edited_by=final_row["edited_by"],
        )

        reward_row = conn.execute(
            "SELECT * FROM rewards WHERE draft_id=? AND final_id=?",
            (draft_id, final_row["id"]),
        ).fetchone()
        reward: Reward | None = None
        if reward_row is not None:
            reward = Reward(
                brief_id=reward_row["brief_id"],
                draft_id=reward_row["draft_id"],
                value=reward_row["value"],
                components=json.loads(reward_row["components_json"] or "{}"),
                attribution=json.loads(reward_row["attribution_json"] or "{}"),
                method=reward_row["method"],
            )
        return final, reward
