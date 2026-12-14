### choose alpha, k and the <UNK> mode on the VALIDATION set (the test set is never read).

import csv
import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from data_io import read_tsv  # noqa: E402
from hmm import HMM, accuracy  # noqa: E402


def main():
    train = read_tsv(config.PROCESSED_DIR / "train.tsv")
    val = read_tsv(config.PROCESSED_DIR / "val.tsv")
    out = config.PHASE2_OUT
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for unk_mode, k, alpha in itertools.product(config.TUNE_UNK_MODES, config.TUNE_KS, config.TUNE_ALPHAS):
        t0 = time.time()
        m = HMM(alpha=alpha, k=k, unk_mode=unk_mode).fit(train)
        r = accuracy(m, val)
        rows.append({"unk_mode": unk_mode, "k": k, "alpha": alpha, "val_acc": r["acc"],
                     "val_acc_known": r["acc_known"], "val_acc_unknown": r["acc_unknown"],
                     "vocab_size": len(m.vocab), "seconds": round(time.time() - t0, 1)})
        print(f"unk={unk_mode:7s} k={k} alpha={alpha:<6} acc={r['acc']:.4f} "
              f"known={r['acc_known']:.4f} unknown={r['acc_unknown']:.4f}", flush=True)

    best = max(rows, key=lambda r: r["val_acc"])
    best_single = max((r for r in rows if r["unk_mode"] == "single"), key=lambda r: r["val_acc"])

    with open(out / "tuning_validation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    def fmt(r):
        mark = " **← best**" if r is best else (" ← best single-<UNK>" if r is best_single else "")
        return (f"| {r['unk_mode']} | {r['k']} | {r['alpha']} | {100 * r['val_acc']:.2f} | "
                f"{100 * r['val_acc_known']:.2f} | {100 * r['val_acc_unknown']:.2f} | {r['vocab_size']} |{mark}")

    md = ["# Validation tuning (alpha × k × <UNK> mode)", "",
          f"Train: {len(train)} sentences. Validation: {len(val)} sentences, "
          f"{sum(len(w) for w, _ in val)} tokens. The test set is not used.", "",
          "Unknown = word never seen in training (independent of k).", "",
          "| <UNK> mode | k | alpha | val acc % | known % | unknown % | \\|V\\| |",
          "|---|---|---|---|---|---|---|"] + [fmt(r) for r in rows]
    md += ["", f"Selected: unk_mode={best['unk_mode']}, k={best['k']}, alpha={best['alpha']} "
               f"(validation accuracy {100 * best['val_acc']:.2f}%).",
           f"Best with the spec's single <UNK>: k={best_single['k']}, alpha={best_single['alpha']} "
           f"({100 * best_single['val_acc']:.2f}%)."]
    (out / "tuning_validation.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    sel = {"alpha": best["alpha"], "k": best["k"], "unk_mode": best["unk_mode"],
           "val_acc": best["val_acc"], "chosen_on": "validation",
           "best_single_unk": {"alpha": best_single["alpha"], "k": best_single["k"],
                               "val_acc": best_single["val_acc"]}}
    (config.MODELS_DIR / "best_config.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    print("\nSelected:", sel)


if __name__ == "__main__":
    main()
