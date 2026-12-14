"""Correctness tests for src/viterbi.py.

    python tests/test_viterbi.py        (or: python -m pytest tests/)

1. Brute force: on random small HMMs, Viterbi's path score equals the best score over ALL tag
   sequences. Scores are compared, not paths, because two different paths can tie exactly.
2. Trained model: on training sentences, Viterbi's score is never below the score of the gold tags.
3. Hand-checkable 2-tag example with a known answer.
"""
import itertools
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from viterbi import viterbi  # noqa: E402


def path_score(obs, path, lp, lA, lB):
    s = lp[path[0]] + lB[path[0], obs[0]]
    for a, b, o in zip(path, path[1:], obs[1:]):
        s += lA[a, b] + lB[b, o]
    return s


def test_brute_force(trials=300, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(trials):
        T, n, W = int(rng.integers(2, 5)), int(rng.integers(1, 6)), 6
        lp = np.log(rng.dirichlet(np.ones(T)))
        lA = np.log(rng.dirichlet(np.ones(T), T))
        lB = np.log(rng.dirichlet(np.ones(W), T))
        obs = [int(x) for x in rng.integers(0, W, n)]
        best_bf = max(path_score(obs, p, lp, lA, lB) for p in itertools.product(range(T), repeat=n))
        path, best, _, _ = viterbi(obs, lp, lA, lB, return_trellis=True)
        assert math.isclose(best, best_bf, rel_tol=0, abs_tol=1e-9)
        assert math.isclose(path_score(obs, path, lp, lA, lB), best, rel_tol=0, abs_tol=1e-9)


def test_known_answer():
    # 2 tags {0: N, 1: V}, 2 words {0: "dogs", 1: "run"}
    pi = np.log([0.8, 0.2])
    A = np.log([[0.3, 0.7], [0.6, 0.4]])
    B = np.log([[0.9, 0.1], [0.2, 0.8]])
    # N->V: .8*.9 * .7*.8 = .4032 beats N->N .8*.9*.3*.1, V->V .2*.2*.4*.8, V->N .2*.2*.6*.1
    path, best, _, _ = viterbi([0, 1], pi, A, B, return_trellis=True)
    assert path == [0, 1] and math.isclose(math.exp(best), 0.4032)


def test_not_worse_than_gold(n_sents=300):
    from data_io import read_tsv
    from hmm import HMM
    train_path = ROOT / "data" / "processed" / "train.tsv"
    if not train_path.exists():
        print("skip: run src/preprocess.py first")
        return
    sents = read_tsv(train_path)
    m = HMM(alpha=0.01, k=1, unk_mode="classes").fit(sents)
    for words, tags in sents[:n_sents]:
        obs = [m.map_word(w)[0] for w in words]
        _, best, _, _ = viterbi(obs, m.log_pi, m.log_A, m.log_B, return_trellis=True)
        gold = path_score(obs, [m.tag2i[t] for t in tags], m.log_pi, m.log_A, m.log_B)
        assert best >= gold - 1e-9


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
