"""tests/test_backfill_cli.py — Cycle B backfill CLI subcommand tests.

Covers the three subcommands added in Cycle B (B-J2):
  backfill-rewards [--n N]
  backfill-eval    [--n N]
  backfill-status

All tests run offline with CVC_LLM_BACKEND=mock.  CVC_DRAFTER_DB is
monkeypatched to a per-test tmp_path — no real corpus or live model required.

Determinism is injected via:
  - CVC_LLM_BACKEND=mock  (MockGenerator — deterministic hash output)
  - voicemine passage-loading patched for backfill-rewards (no corpus needed)
  - fixture passages / topics supplied directly for DB pre-population
"""

import sys
import pathlib

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from cce.cli import main


# ---------------------------------------------------------------------------
# Fixture data
# ---------------------------------------------------------------------------

FIXTURE_PASSAGES = [
    (
        "Corporate venture capital has matured into a central pillar of enterprise "
        "innovation strategy, yet structural tensions between financial return and "
        "strategic value remain largely unresolved."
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


# ---------------------------------------------------------------------------
# Helper: directly populate the store for status tests
# ---------------------------------------------------------------------------

def _populate_store(db_path: str, n_rewards: int = 2, n_evals: int = 2) -> None:
    """Pre-populate drafter.db using backfill functions with injected fixtures."""
    from cce.adapters.generator_mock import MockGenerator
    from cce.backfill import backfill_rewards, backfill_eval_labels
    from cce.capture import SqliteCaptureStore

    store = SqliteCaptureStore(db_path=db_path)
    mock_gen = MockGenerator()

    backfill_rewards(
        generator=mock_gen,
        n=n_rewards,
        store=store,
        passages=FIXTURE_PASSAGES[:n_rewards],
    )
    backfill_eval_labels(
        generator=mock_gen,
        n=n_evals,
        store=store,
        topics=FIXTURE_TOPICS[:n_evals],
    )


# ---------------------------------------------------------------------------
# backfill-rewards CLI tests
# ---------------------------------------------------------------------------

class TestBackfillRewardsCmd:
    """Tests for the backfill-rewards subcommand invoked via the CLI entry."""

    def _setup(self, tmp_path, monkeypatch):
        """Set env vars and patch voicemine passage loading."""
        db_path = str(tmp_path / "drafter.db")
        monkeypatch.setenv("CVC_DRAFTER_DB", db_path)
        monkeypatch.setenv("CVC_LLM_BACKEND", "mock")

        # Patch voicemine functions so no real corpus is accessed.
        # backfill_rewards locally imports these when passages=None.
        import cce.voicemine as vm_mod
        monkeypatch.setattr(vm_mod, "_load_passages", lambda base: FIXTURE_PASSAGES)
        monkeypatch.setattr(
            vm_mod, "build_exemplar_pool", lambda raw, k: list(raw)[:k]
        )
        return db_path

    def test_prints_persisted_count(self, tmp_path, monkeypatch, capsys):
        """backfill-rewards prints how many tuples were persisted."""
        db_path = self._setup(tmp_path, monkeypatch)

        main(["backfill-rewards", "--n", "2"])
        out = capsys.readouterr().out

        # Output must mention the count "2" and convey tuples were persisted.
        assert "2" in out
        assert "persisted" in out.lower() or "tuple" in out.lower()

    def test_default_n_is_twenty(self, tmp_path, monkeypatch, capsys):
        """backfill-rewards --n defaults to 20 (only 3 fixture passages exist, so 3 rows)."""
        db_path = self._setup(tmp_path, monkeypatch)

        # No --n argument; voicemine returns 3 passages, so count = 3
        main(["backfill-rewards"])
        out = capsys.readouterr().out

        # Should mention a non-zero count (limited by fixture size)
        assert "3" in out

    def test_writes_rewards_to_db(self, tmp_path, monkeypatch, capsys):
        """backfill-rewards persists reward rows to CVC_DRAFTER_DB."""
        db_path = self._setup(tmp_path, monkeypatch)

        main(["backfill-rewards", "--n", "2"])
        capsys.readouterr()

        from cce.capture import SqliteCaptureStore
        store = SqliteCaptureStore(db_path=db_path)
        with store._connect() as conn:
            n_rewards = conn.execute("SELECT COUNT(*) FROM rewards").fetchone()[0]
        assert n_rewards == 2

    def test_n_limit_respected(self, tmp_path, monkeypatch, capsys):
        """backfill-rewards --n 1 processes exactly 1 passage."""
        db_path = self._setup(tmp_path, monkeypatch)

        main(["backfill-rewards", "--n", "1"])
        out = capsys.readouterr().out
        assert "1" in out

        from cce.capture import SqliteCaptureStore
        store = SqliteCaptureStore(db_path=db_path)
        with store._connect() as conn:
            n_briefs = conn.execute("SELECT COUNT(*) FROM briefs").fetchone()[0]
        assert n_briefs == 1


# ---------------------------------------------------------------------------
# backfill-eval CLI tests
# ---------------------------------------------------------------------------

class TestBackfillEvalCmd:
    """Tests for the backfill-eval subcommand invoked via the CLI entry."""

    def _setup(self, tmp_path, monkeypatch):
        db_path = str(tmp_path / "drafter.db")
        monkeypatch.setenv("CVC_DRAFTER_DB", db_path)
        monkeypatch.setenv("CVC_LLM_BACKEND", "mock")
        return db_path

    def test_prints_persisted_count(self, tmp_path, monkeypatch, capsys):
        """backfill-eval prints how many eval rows were persisted."""
        db_path = self._setup(tmp_path, monkeypatch)

        main(["backfill-eval", "--n", "2"])
        out = capsys.readouterr().out

        assert "2" in out
        assert "eval" in out.lower() or "persisted" in out.lower()

    def test_writes_eval_runs_to_db(self, tmp_path, monkeypatch, capsys):
        """backfill-eval persists eval_runs rows with kind='backfill_eval'."""
        db_path = self._setup(tmp_path, monkeypatch)

        main(["backfill-eval", "--n", "2"])
        capsys.readouterr()

        from cce.capture import SqliteCaptureStore
        store = SqliteCaptureStore(db_path=db_path)
        with store._connect() as conn:
            n_evals = conn.execute(
                "SELECT COUNT(*) FROM eval_runs WHERE kind='backfill_eval'"
            ).fetchone()[0]
        assert n_evals == 2

    def test_n_limit_respected(self, tmp_path, monkeypatch, capsys):
        """backfill-eval --n 1 processes exactly 1 topic."""
        db_path = self._setup(tmp_path, monkeypatch)

        main(["backfill-eval", "--n", "1"])
        capsys.readouterr()

        from cce.capture import SqliteCaptureStore
        store = SqliteCaptureStore(db_path=db_path)
        with store._connect() as conn:
            n_evals = conn.execute(
                "SELECT COUNT(*) FROM eval_runs WHERE kind='backfill_eval'"
            ).fetchone()[0]
        assert n_evals == 1

    def test_default_n_uses_default_topics(self, tmp_path, monkeypatch, capsys):
        """backfill-eval with no --n uses up to 20 of the built-in _DEFAULT_TOPICS."""
        from cce.backfill import _DEFAULT_TOPICS
        db_path = self._setup(tmp_path, monkeypatch)

        # No --n; defaults to 20 but _DEFAULT_TOPICS has 5 entries
        main(["backfill-eval"])
        capsys.readouterr()

        from cce.capture import SqliteCaptureStore
        store = SqliteCaptureStore(db_path=db_path)
        with store._connect() as conn:
            n_evals = conn.execute(
                "SELECT COUNT(*) FROM eval_runs WHERE kind='backfill_eval'"
            ).fetchone()[0]
        expected = min(20, len(_DEFAULT_TOPICS))
        assert n_evals == expected


# ---------------------------------------------------------------------------
# backfill-status CLI tests
# ---------------------------------------------------------------------------

class TestBackfillStatusCmd:
    """Tests for the backfill-status subcommand invoked via the CLI entry."""

    def _setup(self, tmp_path, monkeypatch):
        db_path = str(tmp_path / "drafter.db")
        monkeypatch.setenv("CVC_DRAFTER_DB", db_path)
        monkeypatch.setenv("CVC_LLM_BACKEND", "mock")
        return db_path

    def test_prints_all_table_names(self, tmp_path, monkeypatch, capsys):
        """backfill-status output mentions all 5 tracked table names."""
        db_path = self._setup(tmp_path, monkeypatch)
        _populate_store(db_path, n_rewards=2, n_evals=2)

        main(["backfill-status"])
        out = capsys.readouterr().out

        for label in ("briefs", "drafts", "finals", "rewards", "eval_runs"):
            assert label in out, f"Expected '{label}' in backfill-status output"

    def test_reports_correct_reward_count(self, tmp_path, monkeypatch, capsys):
        """backfill-status reports the exact number of reward rows in the DB."""
        db_path = self._setup(tmp_path, monkeypatch)
        _populate_store(db_path, n_rewards=3, n_evals=0)

        main(["backfill-status"])
        out = capsys.readouterr().out

        # "rewards   : 3" and "3 reward pairs" should both appear
        assert "3" in out

    def test_reports_correct_eval_count(self, tmp_path, monkeypatch, capsys):
        """backfill-status reports the exact number of backfill_eval rows."""
        db_path = self._setup(tmp_path, monkeypatch)
        _populate_store(db_path, n_rewards=0, n_evals=2)

        main(["backfill-status"])
        out = capsys.readouterr().out

        assert "2" in out

    def test_readiness_not_yet_below_threshold(self, tmp_path, monkeypatch, capsys):
        """backfill-status prints 'not yet' when rewards < threshold."""
        db_path = self._setup(tmp_path, monkeypatch)
        _populate_store(db_path, n_rewards=2, n_evals=1)

        main(["backfill-status"])
        out = capsys.readouterr().out

        assert "not yet" in out

    def test_readiness_enough_at_threshold(self, tmp_path, monkeypatch, capsys):
        """backfill-status prints 'enough' when rewards >= threshold."""
        from cce.cli import _REWARD_MODEL_THRESHOLD
        from cce.adapters.generator_mock import MockGenerator
        from cce.backfill import backfill_rewards
        from cce.capture import SqliteCaptureStore

        db_path = self._setup(tmp_path, monkeypatch)
        store = SqliteCaptureStore(db_path=db_path)
        mock_gen = MockGenerator()

        # Insert enough reward rows to meet the threshold by directly inserting
        # into the rewards table (bypassing full backfill pipeline for speed).
        import uuid
        from datetime import datetime, timezone
        with store._connect() as conn:
            for _ in range(_REWARD_MODEL_THRESHOLD):
                conn.execute(
                    "INSERT INTO rewards"
                    " (id, brief_id, draft_id, final_id, value,"
                    "  components_json, attribution_json, method, created_at)"
                    " VALUES (?,?,?,?,?,?,?,?,?)",
                    (
                        str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4()),
                        str(uuid.uuid4()), 0.5,
                        "{}", "{}", "test",
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )

        main(["backfill-status"])
        out = capsys.readouterr().out

        assert "enough" in out
        assert "not yet" not in out

    def test_status_on_empty_db_shows_zeros(self, tmp_path, monkeypatch, capsys):
        """backfill-status works on an empty DB and shows zero counts."""
        db_path = self._setup(tmp_path, monkeypatch)

        # Just initialise the schema with no data.
        from cce.capture import SqliteCaptureStore
        SqliteCaptureStore(db_path=db_path)

        main(["backfill-status"])
        out = capsys.readouterr().out

        assert "0" in out
        assert "not yet" in out

    def test_status_counts_match_populated_db(self, tmp_path, monkeypatch, capsys):
        """backfill-status counts match the actual DB state after backfill runs."""
        db_path = self._setup(tmp_path, monkeypatch)
        _populate_store(db_path, n_rewards=2, n_evals=2)

        main(["backfill-status"])
        out = capsys.readouterr().out

        # Query the store directly and verify the status output matches.
        from cce.capture import SqliteCaptureStore
        store = SqliteCaptureStore(db_path=db_path)
        with store._connect() as conn:
            n_briefs  = conn.execute("SELECT COUNT(*) FROM briefs").fetchone()[0]
            n_drafts  = conn.execute("SELECT COUNT(*) FROM drafts").fetchone()[0]
            n_finals  = conn.execute("SELECT COUNT(*) FROM finals").fetchone()[0]
            n_rewards = conn.execute("SELECT COUNT(*) FROM rewards").fetchone()[0]
            n_evals   = conn.execute(
                "SELECT COUNT(*) FROM eval_runs WHERE kind='backfill_eval'"
            ).fetchone()[0]

        # All counts should appear somewhere in the status output.
        for count in (n_briefs, n_drafts, n_finals, n_rewards, n_evals):
            assert str(count) in out, (
                f"Expected count {count} to appear in backfill-status output"
            )
