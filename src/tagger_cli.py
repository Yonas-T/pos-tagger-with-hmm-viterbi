"""Amharic POS tagger command-line tool.

Usage
    python src/tagger_cli.py "የክልሉ መንግስት አዲስ መንገድ ገነባ ።"      tag one or more sentences
    python src/tagger_cli.py                                      interactive: type a sentence, Enter
    echo "ልጆቹ ትምህርት ቤት ሄዱ ።" | python src/tagger_cli.py         read from a pipe
    python src/tagger_cli.py --file demo/sentences_not_in_wic.txt one sentence (or more) per line
    python src/tagger_cli.py --tsv "..."                          sentence_id, word, tag, unk as TSV
    python src/tagger_cli.py --legend                             print the tagset
"""
import argparse
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tagger_core import Tagger  # noqa: E402
from tagset import TAG_INFO  # noqa: E402


def display_width(s):
    """Terminal columns: Ethiopic letters are 1 column, combining marks 0, wide East-Asian 2."""
    return sum(0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def pad(s, width):
    return s + " " * max(width - display_width(s), 0)


def print_table(results, start_id=1, out=sys.stdout):
    for k, res in enumerate(results, start=start_id):
        toks = res["tokens"]
        w = max([display_width(t["word"]) for t in toks] + [4]) + 2
        out.write(f"\nSentence {k}: {' '.join(t['word'] for t in toks)}\n")
        out.write(f"  {'#':>3}  {pad('word', w)}{'tag':<7} note\n")
        for i, t in enumerate(toks, 1):
            note = f"* unknown -> {t['mapped']}" if t["unk"] else ""
            desc = TAG_INFO.get(t["tag"], "")
            out.write(f"  {i:>3}  {pad(t['word'], w)}{t['tag']:<7} {note or ''}{'' if note else '(' + desc + ')'}\n")
        n_unk = sum(t["unk"] for t in toks)
        out.write(f"  unknown words: {n_unk}/{len(toks)}   log P(W,T) = {res['log_score']:.2f}\n")


def print_tsv(results, start_id=1, out=sys.stdout, header=True):
    if header:
        out.write("sentence_id\tword\ttag\tunknown\tmapped_to\n")
    for k, res in enumerate(results, start=start_id):
        for t in res["tokens"]:
            out.write(f"{k}\t{t['word']}\t{t['tag']}\t{int(t['unk'])}\t{t['mapped'] or ''}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="*", help="Amharic text to tag")
    ap.add_argument("--file", type=Path, help="UTF-8 text file, one or more sentences per line")
    ap.add_argument("--tsv", action="store_true", help="output TSV instead of a table")
    ap.add_argument("--legend", action="store_true", help="print the WIC tagset and exit")
    args = ap.parse_args()

    if args.legend:
        for t, d in TAG_INFO.items():
            print(f"{t:<7} {d}")
        return

    tagger = Tagger()
    emit = print_tsv if args.tsv else print_table

    if args.text or args.file or not sys.stdin.isatty():
        if args.text:
            text = " ".join(args.text)
        elif args.file:
            text = args.file.read_text(encoding="utf-8")
        else:
            text = sys.stdin.read()
        results = []
        for line in text.splitlines():           # a line break also ends a sentence
            if line.strip():
                results.extend(tagger.tag_text(line))
        emit(results)
        return

    # interactive mode
    i = tagger.info()
    print(f"Amharic HMM POS tagger  (α={i['alpha']}, k={i['k']}, <UNK>={i['unk_mode']}, "
          f"{i['tags']} tags, {i['vocab']} words)")
    print("Type an Amharic sentence and press Enter. Empty line or 'q' to quit. '--legend' shows the tagset.")
    n = 1
    while True:
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print(); break
        if line in ("", "q", "quit", "exit"):
            break
        if line == "--legend":
            for t, d in TAG_INFO.items():
                print(f"  {t:<7} {d}")
            continue
        res = tagger.tag_text(line)
        emit(res, start_id=n) if not args.tsv else emit(res, start_id=n, header=(n == 1))
        n += len(res)


if __name__ == "__main__":
    main()
