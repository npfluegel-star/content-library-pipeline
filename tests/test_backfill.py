"""tests/test_backfill.py — Cycle B backfill module tests.

All tests run offline with CVC_LLM_BACKEND=mock.  No real corpus is accessed.
Fixture passages and topics are injected directly so no CVCRetriever or
live LLM call is ever made.

Covers:
  - backfill_rewards returns the count of persisted tuples.
  - store.pairs() yields n (brief, draft, final, reward) tuples.
  - Every Reward.components is populated with all 5 typed-edit buckets.
  - Final.content equals the injected real passage text.
  - n-limit is respected.
  - backfill_eval_labels persists n eval_runs rows with kind="backfill_eval".
  - Each eval_runs row has all 5 axis scores (floats in [0, 1]).
  - Default topic list is used when topics=None.
  - Nothing writes outside CVC_DRAFTER_DB.
"""

import json
import sys
import pathlib

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from cce.adapters.generator_mock import MockGenerator
from cce.capture import SqliteCaptureStore


# ---------------------------------------------------------------------------
# Fixture data
# ---------------------------------------------------------------------------

FIXTURE_PASSAGES = [
    (
        "Corporate venture capital has matured into a central pillar of enterprise "
        "innovation strategy, yet structural tensions between financial return and "
        "strategic value remain largely unresolved across the industry."
    ),
    (
        "Portfolio construction in CVC differs fundamentally from traditional VC "
        "in alignment and time horizon. A company that exits below return threshold "
        "but delivers five years of co-development value is, by most CVC mandates, "
        "a success."
    ),
    (
        "The most durable CVC programs treat their corporate parent not as a "
        "constraint but as the single most differentiated asset on the cap table: "
        "distribution reach, procurement relationships, and domain credibility that "
        "no financial VC can replicate."
    ),
]

FIXTURE_TOPICS = [
    "corporate venture capital strategy",
    "deep tech innovation investment",
    "climate innovation CVC partnerships",
]

_N_PASSAGES = len(FIXTURE_PASSAGES)
_N_TOPICS = len(FIXTURE_TOPICS)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_gen() -> MockGenerator:
    """Deterministic MockGenerator — no network, no file I/O."""
    return MockGenerator()


@pytest.fixture
def isolated_store(tmp_path, monkeypatch) -> SqliteCaptureStore:
    """SqliteCaptureStore in tmp_path; CVC_DRAFTER_DB monkeypatched to match."""
    db_path = str(tmp_path / "drafter.db")
    monkeypatch.setenv("CVC_DRAFTER_DB", db_path)
    return SqliteCaptureStore(db_path=db_path)


# ---------------------------------------------------------------------------
# B2: backfill_rewards
# ---------------------------------------------------------------------------

class TestBackfillRewards:

    def test_returns_count(self, isolated_store, mock_gen):
        """backfill_rewards returns the number of tuples persisted."""
        from cce.backfill import backfill_rewards
        count = backfill_rewards(
            generator=mock_gen,
            n=_N_PASSAGES,
            store=isolated_store,
            passages=FIXTURE_PASSAGES,
        )
        assert count == _N_PASSAGES

    def test_persists_n_tuples_via_pairs(self, isolated_store, mock_gen):
        """store.pairs() yields exactly n (brief, draft, final, reward) tuples."""
        from cce.backfill import backfill_rewards
        backfill_rewards(
            generator=mock_gen,
            n=_N_PASSAGES,
            store=isolated_store,
            passages=FIXTURE_PASSAGES,
        )
        results = list(isolated_store.pairs())
        assert len(results) == _N_PASSAGES

    def test_all_tuples_non_none(self, isolated_store, mock_gen):
        """Every pair has non-None brief, draft, final, and reward."""
        from cce.backfill import backfill_rewards
        backfill_rewards(
            generator=mock_gen,
            n=_N_PASSAGES,
            store=isolated_store,
            passages=FIXTURE_PASSAGES,
        )
        for brief, draft, final, reward in isolated_store.pairs():
            assert brief is not None, "Brief must not be None"
            assert draft is not None, "Draft must not be None"
            assert final is not None, "Final must not be None after backfill"
            assert reward is not None, "Reward must not be None after backfill"

    def test_reward_components_populated_all_five_buckets(self, isolated_store, mock_gen):
        """Reward.components has all 5 typed-edit buckets (the full vector)."""
        from cce.backfill import backfill_rewards
        backfill_rewards(
            generator=mock_gen,
            n=_N_PASSAGES,
            store=isolated_store,
            passages=FIXTURE_PASSAGES,
        )
        expected_keys = {"cosmetic", "stylistic", "structural", "factual", "additive"}
        for _, _, _, reward in isolated_store.pairs():
            assert reward is not None
            assert isinstance(reward.components, dict), (
                "Reward.components must be a dict"
            )
            missing = expected_keys - set(reward.components.keys())
            assert not missing, (
                f"Reward.components is missing keys: {missing}"
            )

    def test_final_content_is_real_passage(self, isolated_store, mock_gen):
        """Final.content matches the injected real passage text (not draft content)."""
        from cce.backfill import backfill_rewards
        backfill_rewards(
            generator=mock_gen,
            n=_N_PASSAGES,
            store=isolated_store,
            passages=FIXTURE_PASSAGES,
        )
        final_texts = {
            final.content
            for _, _, final, _ in isolated_store.pairs()
            if final is not None
        }
        for passage in FIXTURE_PASSAGES:
            assert passage in final_texts, (
                f"Expected real passage not found in persisted finals"
            )

    def test_brief_and_draft_ids_consistent(self, isolated_store, mock_gen):
        """draft.brief_id == brief.id, final.draft_id == draft.id for every pair."""
        from cce.backfill import backfill_rewards
        backfill_rewards(
            generator=mock_gen,
            n=_N_PASSAGES,
            store=isolated_store,
            passages=FIXTURE_PASSAGES,
        )
        for brief, draft, final, _ in isolated_store.pairs():
            assert draft.brief_id == brief.id, (
                f"draft.brief_id {draft.brief_id!r} != brief.id {brief.id!r}"
            )
            if final is not None:
                assert final.draft_id == draft.id, (
                    f"final.draft_id {final.draft_id!r} != draft.id {draft.id!r}"
                )

    def test_respects_n_limit(self, isolated_store, mock_gen):
        """backfill_rewards processes at most n passages (n < len(passages))."""
        from cce.backfill import backfill_rewards
        count = backfill_rewards(
            generator=mock_gen,
            n=2,
            store=isolated_store,
            passages=FIXTURE_PASSAGES,  # 3 passages but n=2
        )
        assert count == 2
        assert len(list(isolated_store.pairs())) == 2

    def test_empty_passages_returns_zero(self, isolated_store, mock_gen):
        """backfill_rewards with empty passages list returns 0."""
        from cce.backfill import backfill_rewards
        count = backfill_rewards(
            generator=mock_gen,
            n=5,
            store=isolated_store,
            passages=[],
        )
        assert count == 0
        assert list(isolated_store.pairs()) == []

    def test_no_writes_outside_drafter_db(self, tmp_path, monkeypatch, mock_gen):
        """backfill_rewards creates only the drafter.db (and optional WAL/SHM) in tmp_path."""
        import os
        db_path = str(tmp_path / "drafter.db")
        monkeypatch.setenv("CVC_DRAFTER_DB", db_path)
        # Record which files exist before store creation
        files_before = set(os.listdir(tmp_path))
        store = SqliteCaptureStore(db_path=db_path)

        from cce.backfill import backfill_rewards
        backfill_rewards(
            generator=mock_gen,
            n=2,
            store=store,
            passages=FIXTURE_PASSAGES[:2],
        )

        files_after = set(os.listdir(tmp_path))
        new_files = files_after - files_before
        for f in new_files:
            # SQLite may create drafter.db, drafter.db-wal, drafter.db-shm
            assert f.startswith("drafter"), (
                f"Unexpected file '{f}' written outside drafter.db"
            )


# ---------------------------------------------------------------------------
# B3: backfill_eval_labels
# ---------------------------------------------------------------------------

class TestBackfillEvalLabels:

    def test_returns_count(self, isolated_store, mock_gen):
        """backfill_eval_labels returns the number of eval rows persisted."""
        from cce.backfill import backfill_eval_labels
        count = backfill_eval_labels(
            generator=mock_gen,
            n=_N_TOPICS,
            store=isolated_store,
            topics=FIXTURE_TOPICS,
        )
        assert count == _N_TOPICS

    def test_persists_n_eval_rows(self, isolated_store, mock_gen):
        """eval_runs table has exactly n rows with kind='backfill_eval'."""
        from cce.backfill import backfill_eval_labels
        backfill_eval_labels(
            generator=mock_gen,
            n=_N_TOPICS,
            store=isolated_store,
            topics=FIXTURE_TOPICS,
        )
        with isolated_store._connect() as conn:
            row_count = conn.execute(
                "SELECT COUNT(*) FROM eval_runs WHERE kind='backfill_eval'"
            ).fetchone()[0]
        assert row_count == _N_TOPICS

    def test_eval_rows_have_all_five_axes(self, isolated_store, mock_gen):
        """Each eval_runs row's axes_json has all 5 axis keys."""
        from cce.backfill import backfill_eval_labels
        backfill_eval_labels(
            generator=mock_gen,
            n=_N_TOPICS,
            store=isolated_store,
            topics=FIXTURE_TOPICS,
        )
        expected_axes = {"grounding", "relevance", "voice", "insight", "coherence"}
        with isolated_store._connect() as conn:
            rows = conn.execute(
                "SELECT axes_json FROM eval_runs WHERE kind='backfill_eval'"
            ).fetchall()
        assert len(rows) == _N_TOPICS
        for row in rows:
            axes = json.loads(row[0])
            missing = expected_axes - set(axes.keys())
            assert not missing, (
                f"eval_runs axes_json is missing keys: {missing}"
            )

    def test_eval_axis_scores_are_floats_in_range(self, isolated_store, mock_gen):
        """All 5 axis scores are floats in [0, 1]."""
        from cce.backfill import backfill_eval_labels
        backfill_eval_labels(
            generator=mock_gen,
            n=_N_TOPICS,
            store=isolated_store,
            topics=FIXTURE_TOPICS,
        )
        with isolated_store._connect() as conn:
            rows = conn.execute(
                "SELECT axes_json FROM eval_runs WHERE kind='backfill_eval'"
            ).fetchall()
        for row in rows:
            axes = json.loads(row[0])
            for axis, score in axes.items():
                assert isinstance(score, float), (
                    f"Score for '{axis}' is {type(score).__name__}, not float"
                )
                assert 0.0 <= score <= 1.0, (
                    f"Score {score} for '{axis}' is out of [0, 1]"
                )

    def test_respects_n_limit(self, isolated_store, mock_gen):
        """backfill_eval_labels processes at most n topics."""
        from cce.backfill import backfill_eval_labels
        count = backfill_eval_labels(
            generator=mock_gen,
            n=2,
            store=isolated_store,
            topics=FIXTURE_TOPICS,  # 3 topics but n=2
        )
        assert count == 2
        with isolated_store._connect() as conn:
            row_count = conn.execute(
                "SELECT COUNT(*) FROM eval_runs WHERE kind='backfill_eval'"
            ).fetchone()[0]
        assert row_count == 2

    def test_uses_default_topics_when_none(self, isolated_store, mock_gen):
        """backfill_eval_labels uses _DEFAULT_TOPICS when topics=None."""
        from cce.backfill import backfill_eval_labels, _DEFAULT_TOPICS
        count = backfill_eval_labels(
            generator=mock_gen,
            n=len(_DEFAULT_TOPICS),
            store=isolated_store,
            topics=None,
        )
        assert count == len(_DEFAULT_TOPICS)
        with isolated_store._connect() as conn:
            row_count = conn.execute(
                "SELECT COUNT(*) FROM eval_runs WHERE kind='backfill_eval'"
            ).fetchone()[0]
        assert row_count == len(_DEFAULT_TOPICS)

    def test_no_writes_outside_drafter_db(self, tmp_path, monkeypatch, mock_gen):
        """backfill_eval_labels creates only the drafter.db (and WAL/SHM) in tmp_path."""
        import os
        db_path = str(tmp_path / "drafter.db")
        monkeypatch.setenv("CVC_DRAFTER_DB", db_path)
        files_before = set(os.listdir(tmp_path))
        store = SqliteCaptureStore(db_path=db_path)

        from cce.backfill import backfill_eval_labels
        backfill_eval_labels(
            generator=mock_gen,
            n=2,
            store=store,
            topics=FIXTURE_TOPICS[:2],
        )

        files_after = set(os.listdir(tmp_path))
        new_files = files_after - files_before
        for f in new_files:
            assert f.startswith("drafter"), (
                f"Unexpected file '{f}' written outside drafter.db"
            )
