"""Tests proving exact mathematical rank-1 unlearning, k-NN memory, and persistence for AnalyticContinualClassifier."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from imacheck_ml.config import ContinualConfig
from imacheck_ml.continual.analytic_head import AnalyticContinualClassifier


def _random_embeddings(n: int, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 1.0, size=(n, dim)).astype(np.float64)


def test_exact_single_sample_unlearning_matches_never_seen() -> None:
    dim = 32
    embs = _random_embeddings(15, dim, seed=101)
    labels = [i % 2 for i in range(15)]
    query = _random_embeddings(5, dim, seed=202)

    clf = AnalyticContinualClassifier(embedding_dim=dim, ridge_lambda=0.75)
    ref = AnalyticContinualClassifier(embedding_dim=dim, ridge_lambda=0.75)

    # Fit first 14 samples on both classifiers
    for i in range(14):
        clf.add_sample(f"s_{i}", embs[i], labels[i])
        ref.add_sample(f"s_{i}", embs[i], labels[i])

    # Add 15th sample only to `clf`, verify weights actually changed, then unlearn it
    w_before = clf.w.copy()
    clf.add_sample("s_target", embs[14], labels[14])
    assert not np.allclose(clf.w, w_before, atol=1e-4)
    assert clf.has_sample("s_target")

    removed = clf.unlearn_sample("s_target")
    assert removed is True
    assert not clf.has_sample("s_target")
    assert clf.num_samples == ref.num_samples == 14

    # Exact mathematical equality well tighter than 1e-5
    np.testing.assert_allclose(clf.A, ref.A, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(clf.b, ref.b, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(clf.w, ref.w, atol=1e-10, rtol=1e-10)

    for q in query:
        p_clf = clf.predict(q, base_ai_prob=0.42)
        p_ref = ref.predict(q, base_ai_prob=0.42)
        assert abs(p_clf.rls_prob - p_ref.rls_prob) < 1e-10
        assert abs(p_clf.knn_prob - p_ref.knn_prob) < 1e-10
        assert abs(p_clf.blended_prob - p_ref.blended_prob) < 1e-10


def test_exact_multi_sample_arbitrary_order_unlearning() -> None:
    dim = 48
    embs = _random_embeddings(24, dim, seed=7)
    labels = [1 if i % 3 == 0 else 0 for i in range(24)]
    to_remove = {0, 5, 11, 17, 23}

    clf = AnalyticContinualClassifier(embedding_dim=dim, ridge_lambda=1.2)
    ref = AnalyticContinualClassifier(embedding_dim=dim, ridge_lambda=1.2)

    for i in range(24):
        weight = 1.0 + 0.25 * (i % 3)
        clf.add_sample(f"item_{i}", embs[i], labels[i], weight=weight)
        if i not in to_remove:
            ref.add_sample(f"item_{i}", embs[i], labels[i], weight=weight)

    # Unlearn in non-insertion order
    for idx in (11, 0, 23, 5, 17):
        assert clf.unlearn_sample(f"item_{idx}") is True

    # Unlearning an already removed or unknown ID returns False safely
    assert clf.unlearn_sample("item_11") is False
    assert clf.unlearn_sample("does_not_exist") is False

    np.testing.assert_allclose(clf.w, ref.w, atol=1e-10, rtol=1e-10)
    assert clf.num_samples == ref.num_samples == 19

    # Verify predictions on the unlearned embeddings also match `ref`
    for idx in to_remove:
        pred_clf = clf.predict(embs[idx], base_ai_prob=0.65)
        pred_ref = ref.predict(embs[idx], base_ai_prob=0.65)
        assert abs(pred_clf.blended_prob - pred_ref.blended_prob) < 1e-10
        assert abs(pred_clf.max_similarity - pred_ref.max_similarity) < 1e-10


def test_unlearning_all_samples_restores_clean_base_behavior() -> None:
    dim = 16
    embs = _random_embeddings(6, dim, seed=99)
    clf = AnalyticContinualClassifier(embedding_dim=dim)

    for i in range(6):
        clf.add_sample(f"x_{i}", embs[i], i % 2)
    for i in range(6):
        assert clf.unlearn_sample(f"x_{i}") is True

    assert clf.num_samples == 0
    np.testing.assert_allclose(clf.w, np.zeros(dim + 1), atol=1e-12)
    pred = clf.predict(embs[0], base_ai_prob=0.73)
    assert pred.blended_prob == pytest.approx(0.73, abs=1e-6)
    assert pred.adaptation_strength == 0.0


def test_idempotent_correction_and_knn_adaptation() -> None:
    dim = 16
    rng = np.random.default_rng(123)
    proto_ai = rng.normal(size=dim)
    proto_real = -proto_ai

    clf = AnalyticContinualClassifier(
        embedding_dim=dim,
        knn_k=3,
        warmup_samples_for_full_blend=2,
    )
    clf.add_sample("p_ai", proto_ai, label=1)
    clf.add_sample("p_real", proto_real, label=0)

    pred_ai = clf.predict(proto_ai, base_ai_prob=0.50)
    assert pred_ai.knn_prob > 0.90
    assert pred_ai.rls_prob > 0.55
    assert pred_ai.blended_prob > 0.60
    assert pred_ai.max_similarity == pytest.approx(1.0, abs=1e-6)

    # Re-label existing sample_id from AI (1) -> Real (0) cleanly without double counting
    clf.add_sample("p_ai", proto_ai, label=0)
    assert clf.num_samples == 2
    pred_corrected = clf.predict(proto_ai, base_ai_prob=0.50)
    assert pred_corrected.knn_prob < 0.10
    assert pred_corrected.blended_prob < 0.45


def test_json_and_npz_persistence_preserves_exact_unlearning(tmp_path: Path) -> None:
    dim = 24
    embs = _random_embeddings(10, dim, seed=55)
    labels = [i % 2 for i in range(10)]

    cfg = ContinualConfig(embedding_dim=dim, rls_ridge_lambda=0.8)
    clf = AnalyticContinualClassifier.from_config(cfg)
    for i in range(10):
        clf.add_sample(f"u_{i}", embs[i], labels[i], metadata={"source": "user_feedback"})

    json_path = clf.save_json(tmp_path / "head_state.json")
    npz_path = clf.save_npz(tmp_path / "head_state.npz")

    loaded_json = AnalyticContinualClassifier.load_json(json_path)
    loaded_npz = AnalyticContinualClassifier.load_npz(npz_path)

    for loaded in (loaded_json, loaded_npz):
        assert loaded.num_samples == 10
        np.testing.assert_allclose(loaded.w, clf.w, atol=1e-12)
        np.testing.assert_allclose(loaded.A, clf.A, atol=1e-12)
        np.testing.assert_allclose(loaded.b, clf.b, atol=1e-12)

    # Unlearn from both original and reloaded instances and prove exact match
    clf.unlearn_sample("u_3")
    loaded_json.unlearn_sample("u_3")
    loaded_npz.unlearn_sample("u_3")

    np.testing.assert_allclose(loaded_json.w, clf.w, atol=1e-10)
    np.testing.assert_allclose(loaded_npz.w, clf.w, atol=1e-10)
