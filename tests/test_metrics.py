"""Check src/metrics.py against scikit-learn (skipped if scikit-learn is not installed).

    python tests/test_metrics.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metrics import prf  # noqa: E402


def test_against_sklearn(trials=50, seed=0):
    try:
        from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
    except ImportError:
        print("SKIP test_against_sklearn: scikit-learn not installed")
        return False
    rng = np.random.default_rng(seed)
    tags = ["N", "NP", "V", "VP", "ADJ", "PUNC", "RARE"]
    for _ in range(trials):
        n = int(rng.integers(20, 400))
        gold = list(rng.choice(tags[:-1], n, p=[.35, .2, .15, .1, .1, .1]))
        pred = [g if rng.random() < .75 else str(rng.choice(tags)) for g in gold]
        r = prf(gold, pred)
        L = r["labels"]
        P, R, F, S = precision_recall_fscore_support(gold, pred, labels=L, zero_division=0)
        assert np.allclose([r["per_tag"][t]["precision"] for t in L], P)
        assert np.allclose([r["per_tag"][t]["recall"] for t in L], R)
        assert np.allclose([r["per_tag"][t]["f1"] for t in L], F)
        assert np.isclose(r["macro_f1"], f1_score(gold, pred, average="macro", zero_division=0))
        assert np.isclose(r["weighted_f1"], f1_score(gold, pred, average="weighted", zero_division=0))
        assert (r["confusion"] == confusion_matrix(gold, pred, labels=L)).all()
    return True


if __name__ == "__main__":
    if test_against_sklearn():
        print("PASS test_against_sklearn")
