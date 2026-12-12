"""RewardModel — maps (draft_text -> reward_value) for voice-axis replacement.

Trains a small sklearn Ridge regressor on (draft, reward) pairs accumulated in
drafter.db.  Featurization tries MiniLM embeddings (via the shared loader in
cce.eval) and falls back to TfidfVectorizer when the model is unavailable,
which is always the case in offline / CI environments.

Persistence is via joblib so the fitted regressor + vectorizer survive across
process restarts.

Public API
----------
RewardModel()
    export_training_data(store=None, db_path=None) -> list[tuple[str, float]]
    featurize(texts) -> numpy.ndarray
    train(pairs) -> self
    predict(text) -> float
    save(path)
    load(path)   (classmethod)
    held_out_eval(pairs) -> dict
"""

import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split, cross_val_score
import joblib


class RewardModel:
    """Heuristic-free firm-likeness predictor trained on accrued pairs.

    Workflow
    --------
    1. ``export_training_data()`` — pull (text, reward) pairs from drafter.db.
    2. ``train(pairs)`` — featurize + fit Ridge regressor.
    3. ``predict(text)`` — score a single draft.
    4. ``save(path)`` / ``RewardModel.load(path)`` — joblib persistence.
    5. ``held_out_eval(pairs)`` — honest held-out R² + Pearson evaluation.
    """

    def __init__(self) -> None:
        self._regressor: Ridge | None = None
        self._vectorizer: TfidfVectorizer | None = None
        # None = not yet determined; True = MiniLM; False = TF-IDF
        self._use_embeddings: bool | None = None
        self._embed_model: Any = None

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def export_training_data(
        self,
        store=None,
        db_path: str | None = None,
    ) -> list[tuple[str, float]]:
        """Read (draft.content, reward.value) pairs from drafter.db.

        Parameters
        ----------
        store:
            SqliteCaptureStore instance.  Its ``._db_path`` is used when
            provided.
        db_path:
            Explicit path to a drafter.db file.  Used when no store is
            injected.  Defaults to ``CVC_DRAFTER_DB`` env var or
            ``~/.cvc-drafter/drafter.db``.

        Returns
        -------
        list of ``(draft_content, reward_value)`` tuples — empty when the
        database does not exist or contains no joined rows.
        """
        if store is not None:
            resolved = store._db_path
        elif db_path is not None:
            resolved = str(Path(db_path).expanduser())
        else:
            resolved = str(
                Path(
                    os.environ.get("CVC_DRAFTER_DB", "~/.cvc-drafter/drafter.db")
                ).expanduser()
            )

        pairs: list[tuple[str, float]] = []
        try:
            conn = sqlite3.connect(resolved)
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT d.content, r.value"
                " FROM drafts d"
                " JOIN rewards r ON d.id = r.draft_id"
                " WHERE d.content IS NOT NULL AND r.value IS NOT NULL"
            ).fetchall()
            conn.close()
            pairs = [(str(row["content"]), float(row["value"])) for row in rows]
        except Exception:
            pass
        return pairs

    # ------------------------------------------------------------------
    # Featurization
    # ------------------------------------------------------------------

    def _init_embed_model(self) -> None:
        """Attempt to load MiniLM; idempotent once the model is loaded.

        After ``load()``, ``_use_embeddings`` may be ``True`` while
        ``_embed_model`` is still ``None`` (the model object is not
        serialised by joblib).  This method handles that case by
        re-attempting to load the shared embedding model.
        """
        # Short-circuit: TF-IDF mode confirmed, or model already in memory.
        if self._use_embeddings is False:
            return
        if self._embed_model is not None:
            return
        # Either first determination (None) or after load() with True but no model.
        try:
            # Mirror the sys.path setup from cce/eval.py so 'semantic' is importable.
            _scripts_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "scripts",
            )
            if _scripts_dir not in sys.path:
                sys.path.insert(0, _scripts_dir)
            # Trigger the shared MiniLM loader.
            from cce.eval import _init_embeddings  # noqa: PLC0415
            _init_embeddings()
            from cce.eval import _embed_model  # noqa: PLC0415
            if _embed_model is not None:
                self._embed_model = _embed_model
                self._use_embeddings = True
            else:
                self._use_embeddings = False
        except Exception:
            self._use_embeddings = False

    def featurize(self, texts: list[str]) -> np.ndarray:
        """Embed *texts* using MiniLM or TF-IDF fallback.

        When TF-IDF mode is active and the vectorizer has not been fit yet
        (first call before or during ``train()``), this method fits the
        vectorizer in-place.  Subsequent calls transform only.

        Parameters
        ----------
        texts:
            List of draft strings to embed.

        Returns
        -------
        ``numpy.ndarray`` of shape ``(len(texts), n_features)``.
        """
        self._init_embed_model()

        if self._use_embeddings and self._embed_model is not None:
            return self._embed_model.encode(texts, convert_to_numpy=True)

        # TF-IDF path -------------------------------------------------------
        if self._vectorizer is None:
            self._vectorizer = TfidfVectorizer(
                min_df=1,
                max_features=10_000,
                sublinear_tf=True,
            )
        if hasattr(self._vectorizer, "vocabulary_"):
            # Vectorizer already fit — transform only.
            return self._vectorizer.transform(texts).toarray()
        # First call — fit and transform.
        return self._vectorizer.fit_transform(texts).toarray()

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, pairs: list[tuple[str, float]]) -> "RewardModel":
        """Fit the Ridge regressor on *(draft_text, reward_value)* pairs.

        Resets the internal TF-IDF vectorizer so it is re-fit on the
        current training corpus, ensuring vocabulary consistency.

        Parameters
        ----------
        pairs:
            Non-empty list of ``(text, value)`` tuples.

        Returns
        -------
        ``self`` (for chaining).

        Raises
        ------
        ValueError
            If *pairs* is empty.
        """
        if not pairs:
            raise ValueError("train() requires at least one (text, value) pair.")

        texts = [p[0] for p in pairs]
        values = np.array([p[1] for p in pairs], dtype=float)

        # Reset vectorizer so featurize() will re-fit on this corpus.
        self._vectorizer = None

        X = self.featurize(texts)
        self._regressor = Ridge(alpha=1.0)
        self._regressor.fit(X, values)
        return self

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, text: str) -> float:
        """Predict firm-likeness for a single draft string.

        Parameters
        ----------
        text:
            Draft content to score.

        Returns
        -------
        float — predicted reward value.

        Raises
        ------
        RuntimeError
            If the model has not been trained yet.
        """
        if self._regressor is None:
            raise RuntimeError(
                "RewardModel has not been trained.  Call train() first."
            )
        X = self.featurize([text])
        return float(self._regressor.predict(X)[0])

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Persist the fitted model (regressor + vectorizer) via joblib.

        Parameters
        ----------
        path:
            Destination file path.  Parent directories are created if absent.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "regressor": self._regressor,
            "vectorizer": self._vectorizer,
            "use_embeddings": self._use_embeddings,
        }
        joblib.dump(payload, path)

    @classmethod
    def load(cls, path: str | Path) -> "RewardModel":
        """Restore a persisted RewardModel from *path*.

        Parameters
        ----------
        path:
            File written by ``save()``.

        Returns
        -------
        ``RewardModel`` instance ready for ``predict()``.
        """
        payload = joblib.load(path)
        model = cls()
        model._regressor = payload["regressor"]
        model._vectorizer = payload["vectorizer"]
        model._use_embeddings = payload.get("use_embeddings")
        return model

    # ------------------------------------------------------------------
    # Held-out evaluation
    # ------------------------------------------------------------------

    def held_out_eval(
        self,
        pairs: list[tuple[str, float]],
        test_size: float = 0.25,
        random_state: int = 42,
    ) -> dict:
        """Train on a split and report honest held-out metrics.

        Splits *pairs* into train and test subsets, fits a fresh
        ``RewardModel`` on the training portion, and evaluates on the
        test portion.  The constant-mean baseline is also computed so
        callers can verify the model adds signal.

        Parameters
        ----------
        pairs:
            Full labeled dataset as ``(text, value)`` tuples.
            Requires at least 4 pairs.
        test_size:
            Fraction of data for the test set (default 0.25).
        random_state:
            Random seed for reproducible splits (default 42).

        Returns
        -------
        dict with keys:
            ``r2``          — coefficient of determination on the test set.
            ``pearson``     — Pearson *r* between predictions and true values.
            ``baseline_r2`` — R² of predicting the constant training mean on
                              the test set (should be ≈ 0).

        Raises
        ------
        ValueError
            If fewer than 4 pairs are provided.
        """
        if len(pairs) < 4:
            raise ValueError(
                f"held_out_eval requires at least 4 pairs; got {len(pairs)}."
            )

        train_pairs, test_pairs = train_test_split(
            pairs, test_size=test_size, random_state=random_state
        )

        # Fit a fresh model on training pairs only.
        eval_model = RewardModel()
        eval_model.train(train_pairs)

        y_test = np.array([p[1] for p in test_pairs], dtype=float)
        y_pred = np.array(
            [eval_model.predict(p[0]) for p in test_pairs], dtype=float
        )

        # Coefficient of determination
        r2 = float(r2_score(y_test, y_pred))

        # Pearson correlation
        if y_test.std() < 1e-12 or y_pred.std() < 1e-12:
            pearson = 0.0
        else:
            pearson = float(np.corrcoef(y_test, y_pred)[0, 1])

        # Baseline: predict the constant training mean on the test set.
        train_mean = float(np.mean([p[1] for p in train_pairs]))
        y_baseline = np.full_like(y_test, fill_value=train_mean)
        baseline_r2 = float(r2_score(y_test, y_baseline))

        return {"r2": r2, "pearson": pearson, "baseline_r2": baseline_r2}


class LikenessModel:
    """firm-likeness classifier — the WORKING voice signal.

    Trained on (real corpus finals = 1, model drafts = 0) it predicts
    ``P(text reads like real firm vs a generic model draft)``.  LV2
    (2026-06-30) proved the heuristic voice axis is blind (sentence embeddings
    track topic, not style) and that regressing the near-constant edit-reward is
    unlearnable.  A real-vs-draft classifier separates them cleanly (validated
    AUC ~1.0), so this REPLACES the heuristic voice axis when a model is present.

    Reuses :class:`RewardModel`'s featurizer (MiniLM, TF-IDF fallback offline).
    """

    def __init__(self) -> None:
        self._clf: LogisticRegression | None = None
        self._feat = RewardModel()  # reused purely for featurize()

    # ------------------------------------------------------------------
    def export_real_and_drafts(self, store=None, db_path: str | None = None):
        """Return ``(finals, drafts)`` text lists from drafter.db."""
        if store is not None:
            resolved = store._db_path
        elif db_path is not None:
            resolved = str(Path(db_path).expanduser())
        else:
            resolved = str(Path(
                os.environ.get("CVC_DRAFTER_DB", "~/.cvc-drafter/drafter.db")
            ).expanduser())
        finals: list[str] = []
        drafts: list[str] = []
        try:
            conn = sqlite3.connect(resolved)
            conn.row_factory = sqlite3.Row
            finals = [str(r["content"]) for r in conn.execute(
                "SELECT content FROM finals WHERE content IS NOT NULL")]
            drafts = [str(r["content"]) for r in conn.execute(
                "SELECT content FROM drafts WHERE content IS NOT NULL")]
            conn.close()
        except Exception:
            pass
        return finals, drafts

    # ------------------------------------------------------------------
    def train(self, finals: list[str], drafts: list[str]) -> "LikenessModel":
        """Fit the classifier on real finals (label 1) vs model drafts (label 0)."""
        if not finals or not drafts:
            raise ValueError("train() needs both real finals and model drafts.")
        texts = list(finals) + list(drafts)
        y = np.array([1] * len(finals) + [0] * len(drafts))
        self._feat._vectorizer = None  # re-fit featurizer on this corpus
        X = self._feat.featurize(texts)
        self._clf = LogisticRegression(max_iter=1000)
        self._clf.fit(X, y)
        return self

    # ------------------------------------------------------------------
    def predict_likeness(self, text: str) -> float:
        """Return ``P(real firm)`` in [0, 1] for *text*."""
        if self._clf is None:
            raise RuntimeError("LikenessModel not trained. Call train() first.")
        X = self._feat.featurize([text])
        return float(self._clf.predict_proba(X)[0][1])

    # ------------------------------------------------------------------
    def held_out_auc(self, finals: list[str], drafts: list[str], cv: int = 5) -> dict:
        """Cross-validated AUC + accuracy separating real finals from drafts."""
        texts = list(finals) + list(drafts)
        y = np.array([1] * len(finals) + [0] * len(drafts))
        self._feat._vectorizer = None
        X = self._feat.featurize(texts)
        k = max(2, min(cv, len(finals), len(drafts)))
        clf = LogisticRegression(max_iter=1000)
        try:
            auc = float(cross_val_score(clf, X, y, cv=k, scoring="roc_auc").mean())
            acc = float(cross_val_score(clf, X, y, cv=k, scoring="accuracy").mean())
        except Exception:
            auc, acc = float("nan"), float("nan")
        return {"auc": auc, "accuracy": acc, "n_real": len(finals), "n_draft": len(drafts)}

    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "clf": self._clf,
            "vectorizer": self._feat._vectorizer,
            "use_embeddings": self._feat._use_embeddings,
        }, path)

    @classmethod
    def load(cls, path: str | Path) -> "LikenessModel":
        payload = joblib.load(path)
        m = cls()
        m._clf = payload["clf"]
        m._feat._vectorizer = payload.get("vectorizer")
        m._feat._use_embeddings = payload.get("use_embeddings")
        return m
