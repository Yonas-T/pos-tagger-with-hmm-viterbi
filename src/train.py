### fit the final HMM on the training set with the settings chosen on validation

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from data_io import read_tsv  # noqa: E402
from hmm import HMM  # noqa: E402


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float)
    ap.add_argument("--k", type=int)
    ap.add_argument("--unk", choices=["single", "classes"])
    args = ap.parse_args()

    best_path = config.MODELS_DIR / "best_config.json"
    best = json.loads(best_path.read_text()) if best_path.exists() else {"alpha": 1.0, "k": 1, "unk_mode": "single"}
    alpha = args.alpha if args.alpha is not None else best["alpha"]
    k = args.k if args.k is not None else best["k"]
    unk = args.unk or best["unk_mode"]

    train = read_tsv(config.PROCESSED_DIR / "train.tsv")
    m = HMM(alpha=alpha, k=k, unk_mode=unk).fit(train)
    m.check_distributions()
    m.save(config.MODELS_DIR, extra_meta={"trained_on": "train.tsv", "n_train_sentences": len(train),
                                          "seed": config.SEED,
                                          "homophone_normalisation": config.NORMALIZE_HOMOPHONES,
                                          "mwe_mode": config.MWE_MODE})

    out = config.PHASE2_OUT
    out.mkdir(parents=True, exist_ok=True)
    tags, T = m.tags, len(m.tags)
    pi, A, B = np.exp(m.log_pi), np.exp(m.log_A), np.exp(m.log_B)

    # ---- pi
    order = np.argsort(-pi)
    write_csv(out / "pi.csv", ["tag", "count_sentence_start", "pi"],
              [[tags[i], int(m.C_init[i]), f"{pi[i]:.6f}"] for i in order])

    # ---- A
    write_csv(out / "A.csv", ["prev\\next"] + tags, [[tags[i]] + [f"{x:.6f}" for x in A[i]] for i in range(T)])
    write_csv(out / "A_counts.csv", ["prev\\next"] + tags, [[tags[i]] + [int(x) for x in m.C_trans[i]] for i in range(T)])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    fig, ax = plt.subplots(figsize=(15, 12.5))
    sns.heatmap(A, xticklabels=tags, yticklabels=tags, cmap="viridis", ax=ax, annot=True, fmt=".2f",
                annot_kws={"size": 5.5}, cbar_kws={"label": "P(next tag | previous tag)"})
    ax.set_xlabel("next tag  t"); ax.set_ylabel("previous tag  t′")
    ax.set_title(f"Transition matrix A (add-α smoothed, α={alpha}) — rows sum to 1")
    fig.tight_layout(); fig.savefig(out / "A_heatmap.png", dpi=170); plt.close(fig)

    # ---- B
    top_rows, md_rows = [], []
    for i, t in enumerate(tags):
        top = np.argsort(-m.C_emit[i])[:10]
        words = [(m.columns[j], int(m.C_emit[i, j]), B[i, j]) for j in top if m.C_emit[i, j] > 0]
        for rank, (w, c, p) in enumerate(words, 1):
            top_rows.append([t, rank, w, c, f"{p:.5f}"])
        md_rows.append(f"| {t} | {int(m.C_emit[i].sum())} | " + ", ".join(f"{w} ({p:.3f})" for w, _, p in words) + " |")
    write_csv(out / "B_top_words.csv", ["tag", "rank", "word", "count", "P(w|t)"], top_rows)
    (out / "B_top_words.md").write_text(
        "# Top-10 emissions per tag, P(w | t)\n\n| tag | C(t) | top words (P) |\n|---|---|---|\n"
        + "\n".join(md_rows) + "\n", encoding="utf-8")
    ti, wi = np.nonzero(m.C_emit)
    write_csv(out / "B_seen_pairs.csv", ["tag", "word", "count", "P(w|t)"],
              [[tags[a], m.columns[b], int(m.C_emit[a, b]), f"{B[a, b]:.8f}"] for a, b in zip(ti, wi)])
    N = len(m.columns)
    floor = alpha / (m.C_emit.sum(1) + alpha * N)
    write_csv(out / "B_tag_floor.csv", ["tag", "C(t)", "P(unseen w | t)"],
              [[t, int(m.C_emit[i].sum()), f"{floor[i]:.3e}"] for i, t in enumerate(tags)])

    write_report(out, m, train, alpha, k, unk, best, pi, A, B, floor)
    print(f"Saved model to {config.MODELS_DIR} and tables to {out}")
    print(f"alpha={alpha} k={k} unk={unk} |T|={T} |V|={len(m.vocab)} |U|={len(m.unk_tokens)}")


def write_report(out, m, train, alpha, k, unk, best, pi, A, B, floor):
    tags, T, N = m.tags, len(m.tags), len(m.columns)
    n_sent = len(train)
    n_tok = sum(len(w) for w, _ in train)
    top_pi = ", ".join(f"{tags[i]} {pi[i]:.3f}" for i in np.argsort(-pi)[:5])
    zero_trans = int((m.C_trans == 0).sum())
    pairs = sorted(((m.C_trans[a, b], tags[a], tags[b], A[a, b]) for a in range(T) for b in range(T)
                    if m.C_trans[a].sum() >= 200), key=lambda x: -x[3])[:8]
    unk_cols = [m.col2i[u] for u in m.unk_tokens]
    unk_by_tag = m.C_emit[:, unk_cols].sum(1)
    unk_top = ", ".join(f"{tags[i]} {int(unk_by_tag[i])}" for i in np.argsort(-unk_by_tag)[:6])
    tuning = (config.PHASE2_OUT / "tuning_validation.md")
    lines = [
        "# Phase 2 — HMM parameter estimation",
        "",
        f"Fitted on the training set only: {n_sent} sentences, {n_tok} tokens, |T| = {T} tags.",
        f"Settings: **α = {alpha}, k = {k}, <UNK> mode = {unk}**"
        + (f" — chosen on validation (accuracy {100 * best['val_acc']:.2f}%, see `tuning_validation.md`)."
           if tuning.exists() else "."),
        "",
        "## A. Initial probabilities π",
        "",
        "π(t) = (C(sentences starting with t) + α) / (C(sentences) + α|T|)",
        "",
        f"Most frequent sentence-initial tags: {top_pi}. "
        f"{int((m.C_init == 0).sum())} tags never start a training sentence; smoothing gives each "
        f"π = {alpha / (n_sent + alpha * T):.2e} instead of 0. Full table: `pi.csv`.",
        "",
        "## B. Transition probabilities A",
        "",
        "A(t′→t) = (C(t′,t) + α) / (C(t′,·) + α|T|), counted only inside sentences; "
        "C(t′,·) excludes sentence-final positions, so every row sums to 1.",
        "",
        f"{zero_trans} of {T * T} tag pairs ({100 * zero_trans / (T * T):.1f}%) never occur in training. "
        "Without smoothing their log-probability is −∞ and Viterbi could never pass through them.",
        "",
        "Strongest transitions (previous tags with ≥ 200 occurrences):",
        "",
        "| t′ → t | count | A |", "|---|---|---|",
    ] + [f"| {a} → {b} | {int(c)} | {p:.3f} |" for c, a, b, p in pairs] + [
        "",
        "Matrix: `A.csv` (counts in `A_counts.csv`), heatmap `A_heatmap.png`.",
        "",
        "## C. Emission probabilities B",
        "",
        "B(t,w) = (C(t,w) + α) / (C(t) + α(|V| + |U|))",
        "",
        f"|V| = {len(m.vocab)} word types with training frequency > {k}; |U| = {len(m.unk_tokens)} "
        f"<UNK> column(s), so each tag row has {N} columns. "
        f"{m.n_rare_replaced} training tokens with frequency ≤ {k} were mapped to <UNK> before counting; "
        f"they are mostly {unk_top}, which is what the model expects for an unknown word.",
        "",
        f"An unseen (tag, word) pair gets α / (C(t) + α(|V|+|U|)), between {floor.min():.1e} and "
        f"{floor.max():.1e} depending on the tag (`B_tag_floor.csv`).",
        "",
        "Top words per tag: `B_top_words.md`. Every seen pair: `B_seen_pairs.csv`. "
        "Full smoothed B (log space): `models/hmm_params.npz` (key `log_B`) with columns in `models/vocab.json`.",
        "",
        "## D–E. Smoothing and unknown words",
        "",
        "α, k and the <UNK> mode were chosen on validation (`tuning_validation.md`). "
        + ("The `classes` mode is the optional extension: an unknown word is mapped to one of "
           f"{len(m.unk_tokens)} classes by punctuation / digits / Latin script / common prefix "
           "(የሚ, እንደ, ስለ, የ, በ, ለ, ከ) / final syllable (ች, ን, ው, ና, ም, ል, ት)." if unk == "classes" else ""),
        "",
        "## Checks",
        "",
        "π, every row of A and every row of B sum to 1 (asserted in code).",
    ]
    (out / "phase2_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
