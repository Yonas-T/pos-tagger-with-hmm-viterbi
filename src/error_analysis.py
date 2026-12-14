"""Evidence for the error analysis.

    python src/error_analysis.py      (after src/evaluate.py and, optionally, src/gpac.py)
"""
import csv
import gzip
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from data_io import read_tsv, read_tsv_with_ids  # noqa: E402
from hmm import HMM  # noqa: E402
from tokenize_am import is_punct_token, tokenize  # noqa: E402

OUT = config.OUTPUTS_DIR / "phase7_error_analysis"
RARE_TAG = 300          # training count below which a tag is called rare


def read_pred(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def ctx(rows, i, width=4, key="hmm"):
    """Sentence window around token i: word/GOLD with predicted tag shown for errors."""
    lo, hi = max(0, i - width), min(len(rows), i + width + 1)
    parts = []
    for j in range(lo, hi):
        r = rows[j]
        mark = f"{r['word']}/{r['gold']}" + (f"→{r[key]}" if r["gold"] != r[key] else "")
        parts.append(f"**{mark}**" if j == i else mark)
    return ("… " if lo > 0 else "") + " ".join(parts) + (" …" if hi < len(rows) else "")


def mwe_parts():
    """Tags that each word received as a NON-FIRST part of a WIC multi-word token (raw corpus)."""
    parts = defaultdict(Counter)
    with gzip.open(config.RAW_WIC, "rt", encoding="utf-8", errors="surrogateescape") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) == 3 and " " in p[0].strip() and p[1].strip():
                toks = [t for t in tokenize(p[0], config.NORMALIZE_HOMOPHONES) if not is_punct_token(t)]
                for t in toks[1:]:
                    parts[t][p[1].strip()] += 1
    return parts


def main():
    pred_path = config.OUTPUTS_DIR / "phase5_evaluation" / "test_predictions.tsv"
    if not pred_path.exists():
        sys.exit("Run src/evaluate.py first.")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = read_pred(pred_path)
    sents = defaultdict(list)
    for r in rows:
        sents[r["sent_id"]].append(r)
    train = read_tsv(config.PROCESSED_DIR / "train.tsv")
    model = HMM.load(config.MODELS_DIR)
    T = model.tags
    ti = model.tag2i

    word_tags = defaultdict(Counter)
    tag_count = Counter()
    tri = Counter()
    for words, tags in train:
        for w, t in zip(words, tags):
            word_tags[w][t] += 1
            tag_count[t] += 1
        for a, b, c in zip(tags, tags[1:], tags[2:]):
            tri[(a, b, c)] += 1
    big = model.C_trans
    mwe = mwe_parts()

    # ---------------------------------------------------------------- 1. cause breakdown
    errors = []
    for sid, rs in sents.items():
        for i, r in enumerate(rs):
            if r["gold"] != r["hmm"]:
                errors.append((sid, i, r))
    buckets, examples = Counter(), defaultdict(list)

    def add(cause, sid, i, note):
        buckets[cause] += 1
        examples[cause].append((sid, i, note))

    for sid, i, r in errors:
        w, g, p = r["word"], r["gold"], r["hmm"]
        wt = word_tags.get(w)
        if wt is None:
            add("unknown word (never seen in training)", sid, i,
                f"mapped to {r['mapped_to']}")
        elif sum(wt.values()) <= model.k:
            add(f"word seen ≤ k={model.k} times in training, so treated as <UNK>", sid, i,
                f"training {dict(wt)}; mapped to {r['mapped_to']}")
        elif wt[g] == 0 and wt[p] >= 20 * max(1, sum(wt.values()) - wt[p]) and wt[p] >= 50:
            add("gold tag contradicts the corpus (likely annotation inconsistency)", sid, i,
                f"training {dict(wt)}")
        elif p in mwe.get(w, {}) and mwe[w][p] >= 3 and wt[p] >= wt[g]:
            add("tokenisation: part of split multi-word tokens", sid, i,
                f"as a non-first part of multi-word tokens: {dict(mwe[w].most_common(3))}; training {dict(wt)}")
        elif tag_count[g] < RARE_TAG:
            add(f"rare gold tag (< {RARE_TAG} training tokens)", sid, i,
                f"{g} has {tag_count[g]} training tokens; word in training: {dict(wt)}")
        elif wt[g] == 0:
            add("word never seen with the gold tag (unseen word–tag pair, smoothing only)", sid, i,
                f"training tags of the word: {dict(wt)}")
        elif len(wt) > 1:
            add("ambiguous known word, context chose the wrong tag", sid, i, f"training {dict(wt)}")
        else:
            add("other", sid, i, f"training {dict(wt)}")

    # ---------------------------------------------------------------- 2. first-order limitation
    fo = []
    for sid, i, r in errors:
        if i < 2 or r["word"] not in word_tags:
            continue
        rs = sents[sid]
        p2, p1 = rs[i - 2]["gold"], rs[i - 1]["gold"]
        g, p = r["gold"], r["hmm"]
        if p1 not in ti or g not in ti or p not in ti or p2 not in ti:
            continue
        bi_g, bi_p = big[ti[p1], ti[g]], big[ti[p1], ti[p]]
        tr_g, tr_p = tri[(p2, p1, g)], tri[(p2, p1, p)]
        if bi_p > bi_g and tr_g > tr_p and tr_g >= 5:
            fo.append((-(tr_g + 1) / (tr_p + 1), sid, i, f"C({p1}→{g}) = {int(bi_g)} < C({p1}→{p}) = {int(bi_p)}, but "
                                f"C({p2},{p1}→{g}) = {tr_g} > C({p2},{p1}→{p}) = {tr_p}"))
    fo = [x[1:] for x in sorted(fo)]

    # ---------------------------------------------------------------- 3. smoothing
    test = read_tsv_with_ids(config.PROCESSED_DIR / "test.tsv")
    alt = {}
    for a in [1.0, 0.001]:
        m = HMM(alpha=a, k=model.k, unk_mode=model.unk_mode).fit(train)
        alt[a] = [t for _, words, _ in test for t in m.tag(words)[0]]
    final = [r["hmm"] for r in rows]
    gold = [r["gold"] for r in rows]
    flips = {}
    for a, pr in alt.items():
        better = [k for k in range(len(rows)) if pr[k] == gold[k] != final[k]]
        worse = [k for k in range(len(rows)) if final[k] == gold[k] != pr[k]]
        acc = np.mean([x == y for x, y in zip(pr, gold)])
        flips[a] = (acc, better, worse)
    pos = {}
    for sid, rs in sents.items():
        for i, r in enumerate(rs):
            pos[len(pos)] = (sid, i)

    # ---------------------------------------------------------------- 5. GPAC
    gp = config.PHASE6_OUT / "application" / "gpac_auto_tagged.tsv"
    gpac_lines = []
    if gp.exists():
        G = read_pred(gp)
        never = {w for w in ["?", "(", ")", "፦", "!"] if w not in word_tags}
        c = defaultdict(Counter)
        for r in G:
            if r["word"] in never:
                c[r["word"]][r["predicted_tag"]] += 1
        gpac_lines = [f"| `{w}` | {sum(v.values())} | {v['PUNC']} | "
                      + ", ".join(f"{t} {n}" for t, n in v.items() if t != "PUNC") + " |" for w, v in c.items()]
        gsent = defaultdict(list)
        for r in G:
            gsent[r["sentence_id"]].append(r)
        bracket_ex = []
        for sid, rs in gsent.items():
            for i, r in enumerate(rs):
                if r["word"] in ("(", ")") and r["predicted_tag"] != "PUNC" and len(bracket_ex) < 3:
                    lo, hi = max(0, i - 4), min(len(rs), i + 5)
                    bracket_ex.append(f"- {sid}: " + " ".join(
                        (f"**{x['word']}/{x['predicted_tag']}**" if j == i else f"{x['word']}/{x['predicted_tag']}")
                        for j, x in enumerate(rs[lo:hi], lo)))
    man = config.PHASE6_OUT / "evaluation" / "manual_eval_errors.tsv"

    # ---------------------------------------------------------------- write
    n_err = len(errors)
    L = ["# Phase 7 — Error evidence (generated)", "",
         f"WIC test: {len(rows)} tokens, {n_err} HMM errors. Model: α={model.alpha}, k={model.k}, "
         f"<UNK> mode={model.unk_mode}. The analysis itself is in `error_analysis.md`.", "",
         "## 1. All test errors by cause", "",
         "Each error is counted once, under the first cause that applies, in this order.", "",
         "| cause | errors | share |", "|---|---|---|"]
    order = ["unknown word (never seen in training)",
             f"word seen ≤ k={model.k} times in training, so treated as <UNK>",
             "gold tag contradicts the corpus (likely annotation inconsistency)",
             "tokenisation: part of split multi-word tokens",
             f"rare gold tag (< {RARE_TAG} training tokens)",
             "word never seen with the gold tag (unseen word–tag pair, smoothing only)",
             "ambiguous known word, context chose the wrong tag", "other"]
    L += [f"| {c} | {buckets[c]} | {100 * buckets[c] / n_err:.1f}% |" for c in order]
    L += ["", "## 2. First-order limitation", "",
          f"{len(fo)} errors on known words where the bigram counts favour the wrong tag but the trigram counts "
          "(two previous gold tags, ≥ 5 occurrences) favour the gold tag — errors a second-order HMM could fix.", ""]
    L += [f"- `{s}` {ctx(sents[s], i)}  \n  {note}" for s, i, note in fo[:8]]
    L += ["", "## 3. Smoothing (α)", "",
          "| α | test accuracy | tokens fixed vs final model | tokens broken vs final model |", "|---|---|---|---|",
          f"| {model.alpha} (final) | {100 * np.mean([x == y for x, y in zip(final, gold)]):.2f}% | — | — |"]
    for a, (acc, b, w) in flips.items():
        L.append(f"| {a} | {100 * acc:.2f}% | {len(b)} | {len(w)} |")
    L += ["", "Examples where α = 1.0 tags differently from the final model:", ""]
    b1 = flips[1.0][2][:3] + flips[1.0][1][:2]
    for k in b1:
        sid, i = pos[k]
        L.append(f"- {ctx(sents[sid], i)}  \n  final: {final[k]}, α=1.0: {alt[1.0][k]}, gold: {gold[k]}; "
                 f"word in training: {dict(word_tags.get(rows[k]['word'], {})) or 'unseen'}")
    L += ["", "## 4. Tokenisation (split multi-word tokens)", "",
          f"{buckets['tokenisation: part of split multi-word tokens']} errors where the word is mostly seen as a "
          "non-first part of WIC multi-word tokens with the predicted tag.", ""]
    L += [f"- {ctx(sents[s], i)}  \n  {n}" for s, i, n in examples["tokenisation: part of split multi-word tokens"][:8]]
    L += ["", "## 5. Domain shift (GPAC)", ""]
    if gpac_lines:
        L += ["Punctuation that never occurs in WIC training, as tagged in the 600-sentence GPAC sample:", "",
              "| token | occurrences | tagged PUNC | other tags |", "|---|---|---|---|"] + gpac_lines
        L += ["", "Examples:", ""] + bracket_ex
    else:
        L.append("GPAC output not found (run src/gpac.py).")
    L.append("")
    L.append(f"Manual GPAC sample errors: `{man.relative_to(config.ROOT)}`" if man.exists()
             else "Manual GPAC evaluation not done yet; its errors will be in "
                  "`outputs/phase6_gpac/evaluation/manual_eval_errors.tsv`.")
    L += ["", "## 6. Candidate examples per cause", ""]
    for c in order:
        L += [f"### {c}", ""]
        seen = set()
        for s, i, n in examples[c]:
            key = (sents[s][i]["word"], sents[s][i]["gold"], sents[s][i]["hmm"])
            if key in seen:
                continue
            seen.add(key)
            L.append(f"- `{s}` {ctx(sents[s], i)}  \n  {n}")
            if len(seen) >= 6:
                break
        L.append("")
    (OUT / "error_evidence.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()
