"""Supervised first-order HMM: counting, add-alpha smoothing, <UNK> handling, save/load.

Unknown words: training words with frequency <= k are replaced by an <UNK> token before counting;
at tagging time every word not in V is mapped the same way.
  unk_mode="single"  : one <UNK> token (the spec's |V|+1)
  unk_mode="classes" : optional extension, <UNK_...> classes from surface features
                       (punctuation, digits, Latin script, common Amharic prefixes/final syllables)
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tokenize_am import is_punct_token  # noqa: E402
from viterbi import viterbi  # noqa: E402

UNK = "<UNK>"
# Prefixes checked longest-first: የሚ (relative verb), እንደ/ስለ, የ (genitive), በ/ለ/ከ (prepositions)
UNK_PREFIXES = ["የሚ", "እንደ", "ስለ", "የ", "በ", "ለ", "ከ"]
# Final syllables carrying common suffixes: ች plural, ን accusative, ው definite/3sg, ና 'and',
# ም 'also', ል verb 3sg (…ዋል/…ል), ት feminine/definite/verb
UNK_SUFFIXES = ["ች", "ን", "ው", "ና", "ም", "ል", "ት"]
_DIGIT_RE = re.compile(r"[0-9፩-፼]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def all_unk_tokens(mode):
    if mode == "single":
        return [UNK]
    toks = ["<UNK_PUNCT>", "<UNK_NUM>", "<UNK_LATIN>"]
    for p in UNK_PREFIXES + ["-"]:
        for s in UNK_SUFFIXES + ["-"]:
            toks.append(f"<UNK_{p}_{s}>")
    return toks


def unk_class(word, mode):
    if mode == "single":
        return UNK
    if is_punct_token(word):
        return "<UNK_PUNCT>"
    if _DIGIT_RE.search(word):
        return "<UNK_NUM>"
    if _LATIN_RE.search(word):
        return "<UNK_LATIN>"
    p = next((p for p in UNK_PREFIXES if word.startswith(p) and len(word) > len(p)), "-")
    s = word[-1] if word[-1] in UNK_SUFFIXES else "-"
    return f"<UNK_{p}_{s}>"


class HMM:
    def __init__(self, alpha=1.0, k=1, unk_mode="single"):
        self.alpha, self.k, self.unk_mode = alpha, k, unk_mode

    # ------------------------------------------------------------------ training
    def fit(self, sents):
        """sents: list of (words, tags) from the TRAINING set only."""
        a = self.alpha
        self.tags = sorted({t for _, ts in sents for t in ts})
        self.tag2i = {t: i for i, t in enumerate(self.tags)}
        freq = Counter(w for ws, _ in sents for w in ws)
        self.vocab = sorted(w for w, c in freq.items() if c > self.k)        # V (real words)
        self.unk_tokens = all_unk_tokens(self.unk_mode)                       # U
        self.columns = self.vocab + self.unk_tokens
        self.col2i = {w: i for i, w in enumerate(self.columns)}
        self.train_words = set(freq)                                          # for known/unknown reporting

        T, N = len(self.tags), len(self.columns)
        C_init, C_trans, C_emit = np.zeros(T), np.zeros((T, T)), np.zeros((T, N))
        self.n_rare_replaced = 0
        for words, tags in sents:
            ti = [self.tag2i[t] for t in tags]
            C_init[ti[0]] += 1
            for prev, cur in zip(ti[:-1], ti[1:]):           # within the sentence only
                C_trans[prev, cur] += 1
            for w, t in zip(words, ti):
                col = self.col2i.get(w)
                if col is None:                              # frequency <= k  ->  <UNK...>
                    col = self.col2i[unk_class(w, self.unk_mode)]
                    self.n_rare_replaced += 1
                C_emit[t, col] += 1
        self.C_init, self.C_trans, self.C_emit = C_init, C_trans, C_emit

        self.log_pi = np.log((C_init + a) / (C_init.sum() + a * T))
        self.log_A = np.log((C_trans + a) / (C_trans.sum(1, keepdims=True) + a * T))
        self.log_B = np.log((C_emit + a) / (C_emit.sum(1, keepdims=True) + a * N))
        return self

    # ------------------------------------------------------------------ tagging
    def map_word(self, w):
        """Return (emission column, mapped token). Unknown words go to their <UNK> column."""
        col = self.col2i.get(w)
        if col is not None:
            return col, w
        u = unk_class(w, self.unk_mode)
        return self.col2i[u], u

    def tag(self, words):
        mapped = [self.map_word(w) for w in words]
        path = viterbi([c for c, _ in mapped], self.log_pi, self.log_A, self.log_B)
        return [self.tags[i] for i in path], [m for _, m in mapped]

    # ------------------------------------------------------------------ checks
    def check_distributions(self, tol=1e-9):
        ok_pi = abs(np.exp(self.log_pi).sum() - 1) < tol
        ok_A = np.allclose(np.exp(self.log_A).sum(1), 1, atol=tol)
        ok_B = np.allclose(np.exp(self.log_B).sum(1), 1, atol=tol)
        assert ok_pi and ok_A and ok_B, "a distribution does not sum to 1"
        return True

    # ------------------------------------------------------------------ persistence
    def save(self, model_dir: Path, extra_meta=None):
        model_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(model_dir / "hmm_params.npz", log_pi=self.log_pi, log_A=self.log_A,
                            log_B=self.log_B, C_init=self.C_init, C_trans=self.C_trans, C_emit=self.C_emit)
        meta = {"alpha": self.alpha, "k": self.k, "unk_mode": self.unk_mode, "tags": self.tags,
                "n_vocab": len(self.vocab), "unk_tokens": self.unk_tokens, **(extra_meta or {})}
        (model_dir / "hmm_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        (model_dir / "vocab.json").write_text(json.dumps({"columns": self.columns,
                                                          "train_words": sorted(self.train_words)},
                                                         ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, model_dir: Path):
        meta = json.loads((model_dir / "hmm_meta.json").read_text(encoding="utf-8"))
        voc = json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))
        p = np.load(model_dir / "hmm_params.npz")
        m = cls(meta["alpha"], meta["k"], meta["unk_mode"])
        m.tags = meta["tags"]
        m.tag2i = {t: i for i, t in enumerate(m.tags)}
        m.unk_tokens = meta["unk_tokens"]
        m.columns = voc["columns"]
        m.vocab = m.columns[: meta["n_vocab"]]
        m.col2i = {w: i for i, w in enumerate(m.columns)}
        m.train_words = set(voc["train_words"])
        for name in ["log_pi", "log_A", "log_B", "C_init", "C_trans", "C_emit"]:
            setattr(m, name, p[name])
        m.meta = meta
        return m


def accuracy(model, sents):
    """Token accuracy overall, on words seen in training (known) and never seen (unknown/OOV)."""
    tot = cor = kn = kn_c = un = un_c = 0
    for words, gold in sents:
        pred, _ = model.tag(words)
        for w, g, p in zip(words, gold, pred):
            hit = g == p
            tot += 1; cor += hit
            if w in model.train_words:
                kn += 1; kn_c += hit
            else:
                un += 1; un_c += hit
    return {"acc": cor / tot, "acc_known": kn_c / max(kn, 1), "acc_unknown": un_c / max(un, 1),
            "tokens": tot, "unknown_tokens": un}
