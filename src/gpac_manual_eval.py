### agreement between annotators and model accuracy on the manually tagged GPAC sample.

import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from metrics import prf  # noqa: E402
from tagset import TAG_INFO  # noqa: E402

EVAL = config.PHASE6_OUT / "evaluation"


def read_sheet(path):
    if not path.exists():
        return None
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return [(r["sentence_id"], int(r["position"]), r["word"], (r.get("gold_tag") or "").strip().upper()) for r in rows]


def check(sheet, name):
    bad = [(s, i, w, t) for s, i, w, t in sheet if t and t not in TAG_INFO]
    if bad:
        sys.exit(f"{name}: {len(bad)} tags not in the WIC tagset, e.g. {bad[:5]}")
    return sum(bool(t) for *_, t in sheet)


def cohen_kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[t] * cb[t] for t in set(a) | set(b)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0, po


def main():
    A = read_sheet(EVAL / "annotation_sheet_A.csv")
    B = read_sheet(EVAL / "annotation_sheet_B.csv")
    if A is None:
        print("SKIP gpac_manual_eval.py: no annotation sheets yet (run src/gpac.py first).")
        return
    nA = check(A, "sheet A")
    nB = check(B, "sheet B") if B else 0
    if nA == 0:
        print(f"SKIP gpac_manual_eval.py: annotation sheets are still empty ({len(A)} tokens to tag; "
              f"see {EVAL / 'annotation_guidelines.md'}).")
        return
    if nA < len(A):
        sys.exit(f"sheet A is incomplete: {nA}/{len(A)} tokens tagged")

    L = ["# Phase 6 — GPAC manual evaluation", ""]
    who = json.loads((EVAL / "annotators.json").read_text(encoding="utf-8")) if (EVAL / "annotators.json").exists() else {}
    L += [f"Annotators: A = {who.get('annotator_A', '?')}, B = {who.get('annotator_B', '?')}; "
          f"adjudication: {who.get('adjudicator', '?')}. {who.get('notes', '')}", "",
          f"Sample: {len({s for s, *_ in A})} GPAC sentences, {len(A)} tokens, tagged with the WIC tagset "
          "without seeing the model's output.", ""]

    # ---- agreement
    gold_path = EVAL / "gold_adjudicated.csv"
    if B and nB == len(B):
        ta, tb = [t for *_, t in A], [t for *_, t in B]
        kappa, po = cohen_kappa(ta, tb)
        dis = [(a[0], a[1], a[2], a[3], b[3]) for a, b in zip(A, B) if a[3] != b[3]]
        with open(EVAL / "disagreements.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["sentence_id", "position", "word", "tag_A", "tag_B", "agreed_tag"])
            w.writerows([list(d) + [""] for d in dis])
        L += ["## 1. Inter-annotator agreement", "",
              f"| measure | value |", "|---|---|",
              f"| raw agreement | {100 * po:.2f}% ({len(A) - len(dis)}/{len(A)} tokens) |",
              f"| Cohen's κ | {kappa:.3f} |", "",
              "Most frequent disagreements (A vs B): "
              + ", ".join(f"{a}/{b} ×{c}" for (a, b), c in Counter((d[3], d[4]) for d in dis).most_common(6)), ""]
        if gold_path.exists():
            gold_sheet = read_sheet(gold_path)
            if check(gold_sheet, "gold_adjudicated") < len(gold_sheet):
                sys.exit("gold_adjudicated.csv is incomplete")
            gold_src = "adjudicated tags (gold_adjudicated.csv)"
        elif not dis:
            gold_sheet, gold_src = A, "sheets A and B (identical)"
        else:
            # write a ready-to-edit gold file: agreed tags filled, disagreements empty
            with open(gold_path.with_name("gold_adjudicated_TODO.csv"), "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f); w.writerow(["sentence_id", "position", "word", "gold_tag"])
                w.writerows([[a[0], a[1], a[2], a[3] if a[3] == b[3] else ""] for a, b in zip(A, B)])
            print(f"{len(dis)} disagreements. Resolve them in gold_adjudicated_TODO.csv (or disagreements.csv), "
                  "save it as gold_adjudicated.csv and run again.\n"
                  f"Agreement so far: {100 * po:.2f}%, kappa = {kappa:.3f}")
            return
    else:
        gold_sheet, gold_src = A, "annotator A only (no second annotation, so no agreement figure)"
        L += ["## 1. Inter-annotator agreement", "", "Not measured: only one annotator.", ""]

    # ---- model vs gold
    with open(EVAL / "model_predictions_DO_NOT_OPEN_BEFORE_ANNOTATING.tsv", encoding="utf-8") as f:
        pred = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    assert len(pred) == len(gold_sheet) and all(p["word"] == g[2] for p, g in zip(pred, gold_sheet)), \
        "sheet rows do not match the model predictions (were rows added, removed or edited?)"
    gold = [g[3] for g in gold_sheet]
    hyp = [p["predicted_tag"] for p in pred]
    known = [p["unknown"] == "0" for p in pred]
    r = prf(gold, hyp)
    acc_k = sum(g == h for g, h, k in zip(gold, hyp, known) if k) / max(sum(known), 1)
    acc_u = sum(g == h for g, h, k in zip(gold, hyp, known) if not k) / max(len(known) - sum(known), 1)

    L += ["## 2. Model accuracy against the manual tags", "", f"Gold = {gold_src}.", "",
          "| measure | GPAC manual sample | WIC test (for comparison) |", "|---|---|---|",
          f"| accuracy | **{100 * r['accuracy']:.2f}%** | 84.09% |",
          f"| known-word accuracy | {100 * acc_k:.2f}% ({sum(known)} tokens) | 87.49% |",
          f"| unknown-word accuracy | {100 * acc_u:.2f}% ({len(known) - sum(known)} tokens) | 59.25% |",
          f"| unknown-token rate (never seen in training) | {100 * (1 - sum(known) / len(known)):.2f}% | 12.05% |",
          f"| macro F1 | **{100 * r['macro_f1']:.2f}%** | 57.04% |",
          f"| weighted F1 | {100 * r['weighted_f1']:.2f}% | 83.56% |", "",
          f"With {len(gold)} tokens these figures have a wide margin of error: the 95% confidence interval for "
          f"accuracy is about ±{100 * 1.96 * (r['accuracy'] * (1 - r['accuracy']) / len(gold)) ** 0.5:.1f} points "
          "(normal approximation), and macro F1 rests on few examples per tag.", "",
          "Per tag (tags present in the sample):", "",
          "| tag | support | P | R | F1 |", "|---|---|---|---|---|"]
    for t in sorted(r["labels"], key=lambda t: -r["per_tag"][t]["support"]):
        q = r["per_tag"][t]
        L.append(f"| {t} | {q['support']} | {q['precision']:.2f} | {q['recall']:.2f} | {q['f1']:.2f} |")
    errs = [(p["sentence_id"], p["position"], p["word"], g, p["predicted_tag"], p["unknown"], p["mapped_to"])
            for p, g in zip(pred, gold) if g != p["predicted_tag"]]
    top = Counter((e[3], e[4]) for e in errs).most_common(8)
    L += ["", "Most frequent errors (gold → predicted): " + ", ".join(f"{g}→{p} ×{c}" for (g, p), c in top), "",
          "Every error: `manual_eval_errors.tsv`."]
    with open(EVAL / "manual_eval_errors.tsv", "w", encoding="utf-8") as f:
        f.write("sentence_id\tposition\tword\tgold\tpredicted\tunknown\tmapped_to\n")
        for e in errs:
            f.write("\t".join(map(str, e)) + "\n")
    (EVAL / "manual_eval_results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
