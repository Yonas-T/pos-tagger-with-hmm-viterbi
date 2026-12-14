### worked example: trace Viterbi by hand on a 3–4 word sentence and check it against viterbi.py.

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from data_io import read_tsv  # noqa: E402
from hmm import HMM  # noqa: E402
from tokenize_am import tokenize  # noqa: E402
from viterbi import viterbi  # noqa: E402

OUT = config.OUTPUTS_DIR / "phase3_viterbi"

# "The regional government announced." Composed from training-vocabulary words: WIC has almost no
# 3-4 word sentences (headlines and body sentences average ~25 tokens). Every word is ambiguous in
# training (የክልሉ: NP/N/ADJP, መንግስት: N/NP, አስታወቀ: V/VP). Gold follows WIC conventions
# (genitive የ- noun = NP).
DEFAULT_SENTENCE = "የክልሉ መንግስት አስታወቀ ።"
DEFAULT_GOLD = ["NP", "N", "V", "PUNC"]


def seen_tags(m, w):
    col, mapped = m.map_word(w)
    return {m.tags[i] for i in np.nonzero(m.C_emit[:, col])[0]}, mapped


def candidate_set(m, words):
    S = set()
    for w in words:
        S |= seen_tags(m, w)[0]
    return sorted(S)  # same relative order as m.tags (alphabetical) -> same tie-breaking as argmax


def full_path(m, words):
    return m.tag(words)[0]


def pick_sentence(m):
    """Deterministic choice from validation: 4 tokens, all known, <=5 candidate tags, an ambiguous word,
    reduced-model path == full-model path == gold. Prefer one where context overrides the emission."""
    val = read_tsv(config.PROCESSED_DIR / "val.tsv")
    best = None
    for words, gold in val:
        if not 4 <= len(words) <= 5 or any(w not in m.col2i for w in words):
            continue
        S = candidate_set(m, words)
        if len(S) > 5 or max(len(seen_tags(m, w)[0]) for w in words) < 2:
            continue
        path, _, _ = hand_trace(m, words, S)
        if path != list(gold) or full_path(m, words) != list(gold):
            continue
        # does context change some word's tag vs its emission-only argmax?
        overridden = any(max(S, key=lambda t: m.log_B[m.tag2i[t], m.col2i[w]]) != g for w, g in zip(words, gold))
        score = (overridden, len(words) == 4, len(S))
        if best is None or score > best[0]:
            best = (score, words, gold)
    if best is None:
        sys.exit("No short validation sentence meets the criteria; use --sentence instead.")
    return best[1], best[2]


def hand_trace(m, words, S):
    """Scalar Viterbi over tag set S. Returns (path, V list-of-dicts, record of every step)."""
    cols = [m.map_word(w)[0] for w in words]
    lp = {t: float(m.log_pi[m.tag2i[t]]) for t in S}
    lA = {(a, b): float(m.log_A[m.tag2i[a], m.tag2i[b]]) for a in S for b in S}
    lB = {(t, i): float(m.log_B[m.tag2i[t], c]) for t in S for i, c in enumerate(cols)}
    n = len(words)

    # 1. initialisation
    V, bp, rec = [{t: lp[t] + lB[(t, 0)] for t in S}], [{}], {"steps": []}
    # 2. recursion
    for i in range(1, n):
        V.append({}); bp.append({}); rows = []
        for t in S:
            cands = [(p, V[i - 1][p] + lA[(p, t)]) for p in S]
            arg, best = max(cands, key=lambda x: x[1])          # first maximum wins (like argmax)
            V[i][t] = best + lB[(t, i)]
            bp[i][t] = arg
            rows.append((t, cands, arg, best, lB[(t, i)], V[i][t]))
        rec["steps"].append(rows)
    # 3. termination
    last = max(S, key=lambda t: V[-1][t])
    # 4. backtracking
    path, back = [last], []
    for i in range(n - 1, 0, -1):
        prev = bp[i][path[-1]]
        back.append((i, path[-1], prev))
        path.append(prev)
    path.reverse()
    rec.update(lp=lp, lA=lA, lB=lB, bp=bp, last=last, back=back, best=V[-1][last])
    return path, V, rec


def f(x):
    return f"{x:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentence", default=DEFAULT_SENTENCE,
                    help="raw Amharic sentence (tokenised with the shared tokeniser)")
    ap.add_argument("--gold", default=None, help="space-separated gold tags (optional)")
    ap.add_argument("--from-val", action="store_true",
                    help="pick a short validation sentence instead (WIC has almost none of 3-4 words)")
    args = ap.parse_args()
    m = HMM.load(config.MODELS_DIR)

    if args.from_val:
        words, gold = pick_sentence(m)
    else:
        words = tokenize(args.sentence, config.NORMALIZE_HOMOPHONES)
        gold = args.gold.split() if args.gold else (DEFAULT_GOLD if args.sentence == DEFAULT_SENTENCE else None)
    S = candidate_set(m, words)
    path, V, r = hand_trace(m, words, S)
    n = len(words)

    # ---------- check against viterbi.py (same tag subset) and against the full model
    idx = [m.tag2i[t] for t in S]
    cols = [m.map_word(w)[0] for w in words]
    np_path, np_best, np_V, np_bp = viterbi(list(range(n)), m.log_pi[idx], m.log_A[np.ix_(idx, idx)],
                                            m.log_B[np.ix_(idx, cols)], return_trellis=True)
    hand_V = np.array([[V[i][t] for t in S] for i in range(n)])
    assert np.allclose(hand_V, np_V, atol=1e-12), "V differs"
    assert all(S[np_bp[i][j]] == r["bp"][i][t] for i in range(1, n) for j, t in enumerate(S)), "bp differs"
    assert [S[j] for j in np_path] == path, "path differs"
    full = full_path(m, words)
    match_full = full == path

    # ---------- write tables
    L = [f"# Worked Viterbi example", "",
         f"Sentence ({n} tokens): **{' '.join(words)}**"
         + (" — “The regional government announced.”" if words == tokenize(DEFAULT_SENTENCE) else ""), ""]
    if gold:
        src = "validation set" if args.from_val else "composed from training-vocabulary words"
        L += [f"Source: {src}. Expected (gold) tags: {' '.join(gold)}", ""]
    L += [f"Candidate tags (tags each word was seen with in training): {', '.join(S)}. "
          f"All values are the trained model's (α={m.alpha}, k={m.k}, <UNK>={m.unk_mode}); "
          "scores are natural logs.", "",
          "## 1. Parameters used", "", "### π", "", "| t | π(t) | log π(t) |", "|---|---|---|"]
    L += [f"| {t} | {math.exp(r['lp'][t]):.4g} | {f(r['lp'][t])} |" for t in S]
    L += ["", "### A (row = previous tag t′, column = t), shown as log A (probability)", "",
          "| t′ \\ t | " + " | ".join(S) + " |", "|---|" + "---|" * len(S)]
    L += [f"| {a} | " + " | ".join(f"{f(r['lA'][(a, b)])} ({math.exp(r['lA'][(a, b)]):.3g})" for b in S) + " |"
          for a in S]
    L += ["", "### B, shown as log B(t, w) (probability)", "",
          "| t \\ w | " + " | ".join(words) + " |", "|---|" + "---|" * n]
    L += [f"| {t} | " + " | ".join(f"{f(r['lB'][(t, i)])} ({math.exp(r['lB'][(t, i)]):.3g})" for i in range(n)) + " |"
          for t in S]

    L += ["", f"## 2. Initialisation (i = 1, w₁ = {words[0]})", "",
          "V₁(t) = log π(t) + log B(t, w₁)", "", "| t | log π(t) | log B(t, w₁) | V₁(t) |", "|---|---|---|---|"]
    L += [f"| {t} | {f(r['lp'][t])} | {f(r['lB'][(t, 0)])} | **{f(V[0][t])}** |" for t in S]

    for i, rows in enumerate(r["steps"], start=2):
        L += ["", f"## 3.{i - 1} Recursion i = {i}, wᵢ = {words[i - 1]}", "",
              f"Vᵢ(t) = max over t′ [V{i - 1}(t′) + log A(t′→t)] + log B(t, {words[i - 1]})", "",
              "| t | candidates V(t′) + log A(t′→t) | best t′ (bp) | max | log B | Vᵢ(t) |",
              "|---|---|---|---|---|---|"]
        for t, cands, arg, best, lb, v in rows:
            cs = "; ".join(f"{p}: {f(V[i - 2][p])} + {f(r['lA'][(p, t)])} = {f(c)}" for p, c in cands)
            L.append(f"| {t} | {cs} | **{arg}** | {f(best)} | {f(lb)} | **{f(v)}** |")

    L += ["", "## 4. V matrix (rows = position)", "", "| i | w | " + " | ".join(S) + " |", "|---|---|" + "---|" * len(S)]
    L += [f"| {i + 1} | {words[i]} | " + " | ".join(
        ("**" + f(V[i][t]) + "**") if t == path[i] else f(V[i][t]) for t in S) + " |" for i in range(n)]
    L += ["", "## 5. Backpointer matrix bpᵢ(t)", "", "| i | w | " + " | ".join(S) + " |", "|---|---|" + "---|" * len(S)]
    L += [f"| {i + 1} | {words[i]} | " + " | ".join(r["bp"][i].get(t, "—") if i else "—" for t in S) + " |"
          for i in range(n)]
    L += ["", "## 6. Termination", "",
          f"t*ₙ = argmax_t Vₙ(t) = **{r['last']}** with log score {f(r['best'])} "
          f"(P(W, T̂) = {math.exp(r['best']):.3e}).", "",
          "## 7. Backtracking", ""]
    L += [f"- i = {i + 1}: t*{i} = bp{i + 1}({cur}) = **{prev}**" for i, cur, prev in r["back"]]
    L += ["", "## 8. Output", "", "| word | tag |", "|---|---|"]
    L += [f"| {w} | {t} |" for w, t in zip(words, path)]
    L += ["", "## 9. Checks", "",
          "- Hand trace V matrix, backpointers and path are identical to `viterbi.py` on the same tags: **yes** (asserted).",
          f"- Full {len(m.tags)}-tag model gives the same tags: **{'yes' if match_full else 'no — ' + ' '.join(full)}**."]
    if gold:
        L.append(f"- Matches gold tags: **{'yes' if path == list(gold) else 'no'}**.")
        ov = [(w, max(S, key=lambda t: r['lB'][(t, i)]), g) for i, (w, g) in enumerate(zip(words, gold))
              if max(S, key=lambda t: r['lB'][(t, i)]) != g]
        for w, e, g in ov:
            L.append(f"- Context at work: **{w}** has its highest emission under {e}, but the transitions "
                     f"make **{g}** win.")

    OUT.mkdir(parents=True, exist_ok=True)
    text = "\n".join(L) + "\n"
    (OUT / "worked_example.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
