"""Evaluation on the WIC test set, with the most-frequent-tag baseline.
    python src/evaluate.py
"""
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from baseline import MostFrequentTag  # noqa: E402
from data_io import read_tsv, read_tsv_with_ids  # noqa: E402
from hmm import HMM  # noqa: E402
from metrics import accuracy_split, prf  # noqa: E402
from tagset import TAG_INFO  # noqa: E402

OUT = config.OUTPUTS_DIR / "phase5_evaluation"


def run_systems(model, base, sents):
    gold, hmm, mft, known, rows = [], [], [], [], []
    for sid, words, tags in sents:
        p_hmm, mapped = model.tag(words)
        p_mft = base.tag(words)
        for i, (w, g, h, b, mp) in enumerate(zip(words, tags, p_hmm, p_mft, mapped), 1):
            k = w in model.train_words
            gold.append(g); hmm.append(h); mft.append(b); known.append(k)
            rows.append([sid, i, w, g, h, b, int(k), mp if mp != w else ""])
    return gold, hmm, mft, known, rows


def evaluate(gold, pred, known):
    r = prf(gold, pred)
    r.update(accuracy_split(gold, pred, known))
    nonp = [i for i, g in enumerate(gold) if g != config.PUNC_TAG]
    r["accuracy_excl_punc"] = float(np.mean([gold[i] == pred[i] for i in nonp]))
    return r


def heatmap(C, labels, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    rows = C.sum(1, keepdims=True)
    N = np.divide(C, rows, out=np.zeros_like(C, dtype=float), where=rows > 0)
    annot = np.where(N >= 0.01, np.vectorize(lambda x: f"{x:.2f}")(N), "")
    fig, ax = plt.subplots(figsize=(15, 13))
    sns.heatmap(N, xticklabels=labels, yticklabels=labels, cmap="Blues", vmin=0, vmax=1, annot=annot, fmt="",
                annot_kws={"size": 5.5}, cbar_kws={"label": "share of gold tag (row-normalised)"}, ax=ax,
                linewidths=0.2, linecolor="#eeeeee")
    ax.set_xlabel("predicted tag"); ax.set_ylabel("gold tag (sorted by test frequency)")
    ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=170); plt.close(fig)
    return N


def top_confusions(C, labels, k=5):
    pairs = [(C[i, j], labels[i], labels[j], C[i].sum()) for i in range(len(labels)) for j in range(len(labels))
             if i != j and C[i, j] > 0]
    return sorted(pairs, key=lambda x: -x[0])[:k]


def pct(x):
    return f"{100 * x:.2f}"


def main():
    train = read_tsv(config.PROCESSED_DIR / "train.tsv")
    val = read_tsv_with_ids(config.PROCESSED_DIR / "val.tsv")
    test = read_tsv_with_ids(config.PROCESSED_DIR / "test.tsv")
    model = HMM.load(config.MODELS_DIR)
    base = MostFrequentTag().fit(train)
    train_tag_counts = Counter(t for _, ts in train for t in ts)
    OUT.mkdir(parents=True, exist_ok=True)

    res = {}
    for split, sents in [("validation", val), ("test", test)]:
        gold, hmm, mft, known, rows = run_systems(model, base, sents)
        res[(split, "HMM")] = evaluate(gold, hmm, known)
        res[(split, "Baseline")] = evaluate(gold, mft, known)
        if split == "test":
            test_rows = rows
            test_gold = gold

    # ---- summary
    header = ["split", "system", "accuracy", "accuracy_excl_punc", "known_accuracy", "unknown_accuracy",
              "macro_f1", "weighted_f1", "tokens", "unknown_tokens"]
    summ = []
    for (split, sysname), r in res.items():
        summ.append([split, sysname, r["accuracy"], r["accuracy_excl_punc"], r["known_accuracy"],
                     r["unknown_accuracy"], r["macro_f1"], r["weighted_f1"],
                     r["known_tokens"] + r["unknown_tokens"], r["unknown_tokens"]])
    with open(OUT / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(header)
        w.writerows([[a, b] + [f"{x:.4f}" if isinstance(x, float) else x for x in rest] for a, b, *rest in summ])

    H, B = res[("test", "HMM")], res[("test", "Baseline")]

    # ---- per tag
    labels = sorted(set(H["labels"]) | set(B["labels"]), key=lambda t: (-Counter(test_gold)[t], t))
    with open(OUT / "per_tag.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tag", "train_count", "test_support", "hmm_precision", "hmm_recall", "hmm_f1", "hmm_predicted",
                    "base_precision", "base_recall", "base_f1"])
        for t in labels:
            h = H["per_tag"].get(t, {}); b = B["per_tag"].get(t, {})
            w.writerow([t, train_tag_counts[t], h.get("support", b.get("support", 0)),
                        *(f"{h.get(m, 0):.4f}" for m in ["precision", "recall", "f1"]), h.get("predicted", 0),
                        *(f"{b.get(m, 0):.4f}" for m in ["precision", "recall", "f1"])])

    # ---- confusion (HMM, plus baseline figure)
    from metrics import confusion
    C = confusion([r[3] for r in test_rows], [r[4] for r in test_rows], labels)
    Cb = confusion([r[3] for r in test_rows], [r[5] for r in test_rows], labels)
    N = heatmap(C, labels, OUT / "confusion_rownorm.png", "HMM confusion matrix on WIC test (row-normalised)")
    heatmap(Cb, labels, OUT / "confusion_baseline_rownorm.png", "Baseline confusion matrix on WIC test (row-normalised)")
    for name, M, fmt in [("confusion_counts.csv", C, "{}"), ("confusion_rownorm.csv", N, "{:.4f}")]:
        with open(OUT / name, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["gold\\pred"] + labels)
            for i, t in enumerate(labels):
                w.writerow([t] + [fmt.format(x) for x in M[i]])
    top = top_confusions(C, labels)
    top_b = top_confusions(Cb, labels)

    # ---- predictions for error analysis
    with open(OUT / "test_predictions.tsv", "w", encoding="utf-8") as f:
        f.write("sent_id\tposition\tword\tgold\thmm\tbaseline\tknown\tmapped_to\n")
        for r in test_rows:
            f.write("\t".join(map(str, r)) + "\n")

    # ---- results.md
    def sysrow(split, name):
        r = res[(split, name)]
        return (f"| {name} | {pct(r['accuracy'])} | {pct(r['accuracy_excl_punc'])} | {pct(r['known_accuracy'])} | "
                f"{pct(r['unknown_accuracy'])} | {pct(r['macro_f1'])} | {pct(r['weighted_f1'])} |")

    nT = H["known_tokens"] + H["unknown_tokens"]
    L = ["# Phase 5 — Evaluation on the WIC test set", "",
         f"Test set: {len(test)} sentences, {nT} tokens, {H['unknown_tokens']} unknown "
         f"({pct(H['unknown_tokens'] / nT)}%; unknown = never seen in training). "
         f"Model: α={model.alpha}, k={model.k}, <UNK> mode={model.unk_mode}, all chosen on validation. "
         "The test set was used once, here.", "",
         "## 1. HMM vs most-frequent-tag baseline (test)", "",
         "| system | accuracy % | acc. excl. PUNC % | known % | unknown % | macro F1 % | weighted F1 % |",
         "|---|---|---|---|---|---|---|", sysrow("test", "HMM"), sysrow("test", "Baseline"), "",
         f"Baseline: each known word gets its most frequent training tag, unknown words get "
         f"**{base.default}** (most frequent tag overall).", "",
         "Validation (for reference; this is the data the settings were chosen on):", "",
         "| system | accuracy % | acc. excl. PUNC % | known % | unknown % | macro F1 % | weighted F1 % |",
         "|---|---|---|---|---|---|---|", sysrow("validation", "HMM"), sysrow("validation", "Baseline"), "",
         "Macro F1 averages the per-tag F1 over every tag that occurs in the gold or the predicted tags "
         "(each tag counts equally); weighted F1 weights each tag by its gold frequency.", "",
         "## 2. Per-tag precision, recall and F1 (test, sorted by frequency)", "",
         "| tag | meaning | train count | test support | HMM P | HMM R | HMM F1 | baseline F1 |",
         "|---|---|---|---|---|---|---|---|"]
    for t in labels:
        h = H["per_tag"].get(t, {}); b = B["per_tag"].get(t, {})
        L.append(f"| {t} | {TAG_INFO.get(t, '')} | {train_tag_counts[t]} | {h.get('support', 0)} | "
                 f"{h.get('precision', 0):.3f} | {h.get('recall', 0):.3f} | **{h.get('f1', 0):.3f}** | {b.get('f1', 0):.3f} |")
    L += ["", "## 3. Confusion matrix", "",
          "Row-normalised (each row = how the gold tag was tagged): `confusion_rownorm.png` "
          "(counts in `confusion_counts.csv`; baseline in `confusion_baseline_rownorm.png`).", "",
          "Five most frequent confusions (HMM):", "",
          "| gold → predicted | count | share of gold tag | share of all errors |", "|---|---|---|---|"]
    n_err = int(C.sum() - np.trace(C))
    L += [f"| {g} → {p} | {c} | {pct(c / s)}% | {pct(c / n_err)}% |" for c, g, p, s in top]
    L += ["", f"Together they are {pct(sum(c for c, *_ in top) / n_err)}% of the {n_err} HMM errors.", "",
          "Five most frequent confusions (baseline), for comparison:", "",
          "| gold → predicted | count |", "|---|---|"]
    L += [f"| {g} → {p} | {c} |" for c, g, p, s in top_b]
    L += ["", "Every test token with gold, HMM and baseline tags: `test_predictions.tsv`."]
    (OUT / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    print("\n".join(L[:22]))
    print("\nTop confusions:", [(g, p, c) for c, g, p, _ in top])


if __name__ == "__main__":
    main()
