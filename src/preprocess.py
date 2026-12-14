"""WIC corpus preprocessing.

Reads data/raw/wic.vert.gz and writes:
    data/processed/{train,val,test}.tsv           sentence-level word/tag files
    outputs/phase1_preprocessing/
        preprocessing_log.md                       every decision that changes the corpus, with counts
        corpus_summary.csv / .md                   sentences, tokens, types, tags per subset + overall
        tag_inventory.csv / .md                    count and share of each tag (overall and per subset)
        split_manifest.json                        seed + article ids in each subset
        malformed_examples.tsv                     every dropped/fixed raw line with its line number

WIC format (found by inspecting the file, see the log):
    <doc id="...">          article start (1,065 articles, no closing tag)
    <title> ... </title>    headline tokens (tagged like body text)
    <dateline ... />        place/date metadata, no tokens
    word<TAB>TAG<TAB>SERA   one token per line; 3rd column is a Latin transliteration (unused)
"""
import argparse
import collections
import csv
import gzip
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from data_io import write_tsv  # noqa: E402
from tokenize_am import SENT_END, is_punct_token, normalize, tokenize  # noqa: E402

TAG_RE = re.compile(r"^[A-Z]+$")
PAGE_NUM_RE = re.compile(r"^[\d ]+$")


class Log:
    """Counts every corpus-changing event and keeps examples for the report."""

    def __init__(self):
        self.counts = collections.Counter()
        self.examples = collections.defaultdict(list)
        self.rows = []  # (line_no, event, raw_line) for malformed_examples.tsv

    def add(self, event, example=None, line_no=None, raw=None, n=1):
        self.counts[event] += n
        if example is not None and len(self.examples[event]) < 6:
            self.examples[event].append(example)
        if raw is not None:
            self.rows.append((line_no, event, raw))


# ----------------------------------------------------------------------------- 1. parse
def read_raw(path: Path, log: Log) -> list:
    """Return [{doc_id, segments}] where each segment is a list of (word, tag, line_no).

    A segment is the title or the body; sentences never cross a segment boundary.
    """
    docs, doc, seg = [], None, None
    # surrogateescape: 8 lines carry raw cp1252 bytes, only in the ignored transliteration column
    with gzip.open(path, "rt", encoding="utf-8", errors="surrogateescape") as f:
        lines = f.read().split("\n")
    log.counts["raw_lines"] = len(lines)

    def new_segment():
        nonlocal seg
        seg = []
        doc["segments"].append(seg)

    for i, line in enumerate(lines, start=1):
        if line.strip() == "":
            log.add("blank_line")
            continue
        if line.startswith("<doc"):
            doc_id = re.search(r'id="([^"]+)"', line).group(1)
            doc = {"doc_id": doc_id, "segments": []}
            docs.append(doc)
            new_segment()
            log.add("markup_doc")
            continue
        if line.startswith("<title"):
            new_segment(); log.add("markup_title"); continue
        if line.startswith("</title"):
            new_segment(); log.add("markup_title_end"); continue
        if line.startswith("<dateline"):
            log.add("markup_dateline_skipped"); continue
        if line.startswith("<"):
            log.add("markup_other_skipped", line, i, line); continue

        parts = line.split("\t")
        if len(parts) == 3:
            word, tag = parts[0], parts[1].strip()
            if word.strip() == "":
                log.add(f"drop_empty_word_tag_{tag or 'NONE'}", repr(line), i, line)
                continue
            if not TAG_RE.match(tag):
                log.add("drop_missing_or_invalid_tag", repr(line), i, line)
                continue
            seg.append((word, tag, i))
            log.counts["raw_token_lines"] += 1
        elif len(parts) == 2:
            a, b = parts[0].strip(), parts[1].strip()
            if a == "።" and b == "::":
                # sentence-final full stop whose tag column is missing (only the transliteration is there)
                seg.append(("።", config.PUNC_TAG, i))
                log.add("fix_fullstop_missing_tag_set_PUNC", repr(line), i, line)
                log.counts["raw_token_lines"] += 1
            elif PAGE_NUM_RE.match(a) and a == b:
                log.add("drop_page_number_line_before_next_doc", repr(line), i, line)
            else:
                log.add("drop_two_column_line_other", repr(line), i, line)
        else:
            log.add("drop_wrong_column_count", repr(line), i, line)
    return docs


# ------------------------------------------------------------------ 2. clean tokens
def clean_token(word: str, tag: str, log: Log, mwe_mode: str, homophones: bool):
    """Turn one WIC (word, tag) into one or more (token, tag, bad) triples.

    bad=True marks a word-like token that WIC tagged PUNC (an annotation error); the
    sentence containing it is dropped later, because its true tag is unknown.
    """
    if re.search("[\x80-\x9f]", word):
        log.add("strip_or_map_C1_control_chars_in_word", repr(word))
    plain = normalize(word, homophones=False)
    normed = normalize(word, homophones=homophones)
    if homophones and plain != normed:
        log.add("normalise_homophone_letters_changed_token", f"{plain} -> {normed}")
    if word.strip() != plain:
        log.add("normalise_quotes_or_separators_changed_token", f"{word.strip()!r} -> {plain!r}")

    pieces = tokenize(word, homophones=homophones)
    if not pieces:
        log.add("drop_token_empty_after_normalisation", repr(word))
        return []

    n_word_pieces = sum(not is_punct_token(p) for p in pieces)
    if n_word_pieces > 1:
        log.add("multiword_token_" + mwe_mode, f"{normed} [{tag}]")

    out, buf = [], []

    def flush():
        if buf:
            out.append(("_".join(buf), tag, tag == config.PUNC_TAG))
            buf.clear()

    for p in pieces:
        if is_punct_token(p):
            flush()
            if tag != config.PUNC_TAG:
                log.add("detach_punctuation_from_word_token_tag_PUNC", f"{normed} [{tag}] -> {p!r}")
            out.append((p, config.PUNC_TAG, False))
        else:
            if tag == config.PUNC_TAG:
                log.add("word_tokens_tagged_PUNC_annotation_error", f"{normed!r}")
            if mwe_mode == "join":
                buf.append(p)
            else:
                out.append((p, tag, tag == config.PUNC_TAG))
    flush()
    if len(out) > 1:
        log.counts["tokens_added_by_splitting"] += len(out) - 1
    return out


# ------------------------------------------------------------- 3. sentence segmentation
def segment_doc(doc, log, mwe_mode, homophones):
    sentences = []
    for seg in doc["segments"]:
        cur = []
        for word, tag, _ in seg:
            for tok, t, bad in clean_token(word, tag, log, mwe_mode, homophones):
                cur.append((tok, t, bad))
                if t == config.PUNC_TAG and tok in SENT_END:
                    sentences.append(cur)
                    cur = []
        if cur:
            log.add("sentence_closed_at_title_or_article_end_without_final_punct",
                    " ".join(w for w, _, _ in cur)[:80])
            sentences.append(cur)

    kept = []
    for s in sentences:
        if any(bad for _, _, bad in s):
            log.add("drop_sentence_containing_word_tagged_PUNC",
                    " ".join(w for w, _, _ in s)[:100])
            log.counts["tokens_lost_in_dropped_sentences"] += len(s)
            continue
        if all(t == config.PUNC_TAG for _, t, _ in s):
            log.add("drop_sentence_with_only_punctuation", " ".join(w for w, _, _ in s))
            log.counts["tokens_lost_in_dropped_sentences"] += len(s)
            continue
        kept.append({"doc_id": doc["doc_id"], "words": [w for w, _, _ in s], "tags": [t for _, t, _ in s]})
    return kept


# ---------------------------------------------------------------------- 4. split
def split_articles(doc_ids, seed, shares):
    ids = sorted(doc_ids)                     # deterministic order before shuffling
    random.Random(seed).shuffle(ids)
    n = len(ids)
    n_train = round(shares[0] * n)
    n_val = round(shares[1] * n)
    return {"train": ids[:n_train], "val": ids[n_train:n_train + n_val], "test": ids[n_train + n_val:]}


# ---------------------------------------------------------------------- 5. stats
def subset_stats(sents, n_docs):
    toks = [w for s in sents for w in s["words"]]
    tags = [t for s in sents for t in s["tags"]]
    lens = [len(s["words"]) for s in sents]
    return {
        "articles": n_docs,
        "sentences": len(sents),
        "tokens": len(toks),
        "tokens_excl_punc": sum(t != config.PUNC_TAG for t in tags),
        "word_types": len(set(toks)),
        "tags": len(set(tags)),
        "avg_sent_len": round(sum(lens) / max(len(lens), 1), 2),
        "max_sent_len": max(lens) if lens else 0,
    }


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=config.RAW_WIC)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--mwe", choices=["split", "join"], default=config.MWE_MODE)
    ap.add_argument("--no-homophones", action="store_true", help="disable homophone letter normalisation")
    args = ap.parse_args()
    homophones = config.NORMALIZE_HOMOPHONES and not args.no_homophones

    out_dir = config.PHASE1_OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    log = Log()

    # raw tag inventory (before any change) for the before/after comparison
    docs = read_raw(args.raw, log)
    raw_tags = collections.Counter(t for d in docs for seg in d["segments"] for _, t, _ in seg)

    all_sents = []
    for d in docs:
        all_sents.extend(segment_doc(d, log, args.mwe, homophones))

    split = split_articles([d["doc_id"] for d in docs], args.seed, config.SPLIT)
    doc2subset = {doc: name for name, ids in split.items() for doc in ids}
    subsets = {name: [] for name in split}
    for s in all_sents:
        subsets[doc2subset[s["doc_id"]]].append(s)

    # sentence ids: <subset>_<n>, unique and stable given the seed
    for name, sents in subsets.items():
        for k, s in enumerate(sents, start=1):
            s["sent_id"] = f"{name}_{k:05d}"
        write_tsv(config.PROCESSED_DIR / f"{name}.tsv", sents)

    # ----- checks
    assert all(len(s["words"]) == len(s["tags"]) for s in all_sents)
    assert not (set(split["train"]) & set(split["val"]) or set(split["train"]) & set(split["test"])
                or set(split["val"]) & set(split["test"]))
    assert sum(len(v) for v in subsets.values()) == len(all_sents)

    # ----- summary table
    stats = {name: subset_stats(sents, len(split[name])) for name, sents in subsets.items()}
    stats["overall"] = subset_stats(all_sents, len(docs))
    cols = list(stats["overall"].keys())
    rows = [[name] + [stats[name][c] for c in cols] for name in ["train", "val", "test", "overall"]]
    write_csv(out_dir / "corpus_summary.csv", ["subset"] + cols, rows)

    train_vocab = {w for s in subsets["train"] for w in s["words"]}
    oov_rows = []
    for name in ["val", "test"]:
        toks = [w for s in subsets[name] for w in s["words"]]
        oov = sum(w not in train_vocab for w in toks)
        oov_rows.append([name, len(toks), oov, f"{100 * oov / len(toks):.2f}%"])

    # ----- tag inventory
    tag_counts = {name: collections.Counter(t for s in sents for t in s["tags"]) for name, sents in subsets.items()}
    overall_tags = collections.Counter(t for s in all_sents for t in s["tags"])
    total = sum(overall_tags.values())
    tag_rows = []
    for t, c in overall_tags.most_common():
        tag_rows.append([t, raw_tags.get(t, 0), c, f"{100 * c / total:.2f}%",
                         tag_counts["train"][t], tag_counts["val"][t], tag_counts["test"][t]])
    tag_header = ["tag", "raw_count", "count", "share", "train", "val", "test"]
    write_csv(out_dir / "tag_inventory.csv", tag_header, tag_rows)
    missing = [t for t in overall_tags if tag_counts["val"][t] == 0 or tag_counts["test"][t] == 0]

    # ----- manifest + malformed rows
    json.dump({"seed": args.seed, "shares": config.SPLIT, "unit": "article (doc id)",
               "settings": {"homophone_normalisation": homophones, "mwe_mode": args.mwe},
               **{k: v for k, v in split.items()}},
              open(out_dir / "split_manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(out_dir / "malformed_examples.tsv", "w", encoding="utf-8") as f:
        f.write("line_no\tevent\traw_line\n")
        for ln, ev, raw in log.rows:
            f.write(f"{ln}\t{ev}\t{raw!r}\n")

    # ----- markdown report pieces
    md = [md_table(["subset"] + cols, rows)]
    (out_dir / "corpus_summary.md").write_text(
        "# Corpus summary\n\n" + md[0] + "\n\nOOV rate against the training vocabulary (before <UNK> mapping):\n\n"
        + md_table(["subset", "tokens", "oov_tokens", "oov_rate"], oov_rows) + "\n", encoding="utf-8")
    (out_dir / "tag_inventory.md").write_text(
        "# Tag inventory (after preprocessing)\n\n`raw_count` = tag count in the raw file before any change.\n\n"
        + md_table(tag_header, tag_rows) + "\n", encoding="utf-8")
    write_log(out_dir / "preprocessing_log.md", log, args, homophones, docs, raw_tags, overall_tags,
              stats, rows, cols, oov_rows, missing)

    print(md[0])
    print("\nOOV:", oov_rows)
    print("\nTags missing from val/test:", missing)
    print(f"\nWrote {config.PROCESSED_DIR} and {out_dir}")


def write_log(path, log, args, homophones, docs, raw_tags, overall_tags, stats, rows, cols, oov_rows, missing):
    c = log.counts
    ev = lambda k: c.get(k, 0)  # noqa: E731
    empty_word = {k: v for k, v in c.items() if k.startswith("drop_empty_word_tag_")}

    decisions = [
        ("Read", "Markup lines `<doc>`, `<title>`, `</title>`, `<dateline>`",
         "`<doc>` starts an article; title and body are separate segments (no sentence crosses them); "
         "`<dateline>` is metadata and skipped",
         f"{ev('markup_doc')} docs, {ev('markup_title')} titles, {ev('markup_dateline_skipped')} datelines"),
        ("Read", "Third column (SERA transliteration)", "Ignored; only word and tag are kept",
         f"{ev('raw_token_lines')} token lines"),
        ("Malformed", "Token line with empty word (`\\tTAG\\t`)", "Dropped (no word to tag)",
         ", ".join(f"{k.replace('drop_empty_word_tag_', '')}: {v}" for k, v in empty_word.items())
         + f" (total {sum(empty_word.values())})"),
        ("Malformed", "Page-number lines (`1\\t1`, `1 298\\t1 298`) just before the next `<doc>`",
         "Dropped (page footer, not text)", ev("drop_page_number_line_before_next_doc")),
        ("Malformed", "`።\\t::` full stop with the tag column missing", "Fixed: tag set to PUNC",
         ev("fix_fullstop_missing_tag_set_PUNC")),
        ("Malformed", "Other wrong-column lines", "Dropped",
         ev("drop_two_column_line_other") + ev("drop_wrong_column_count") + ev("drop_missing_or_invalid_tag")),
        ("Normalise", "Quote variants (“ ” « » \\x93), `፡፡`/`::` → `።`, single `፡` → space",
         "Applied to every token (same function as the tagger and GPAC)",
         f"{ev('normalise_quotes_or_separators_changed_token')} tokens changed"),
        ("Encoding", "Stray cp1252 control characters (`\\x93` used as a quote token; `\\x97`, `\\x91` "
         "inside 6 words where an Ethiopic letter was corrupted)",
         "`\\x93`/`\\x94` → `\"`; other C1 controls removed (the 6 words stay slightly misspelled)",
         ev("strip_or_map_C1_control_chars_in_word")),
        ("Normalise", "Homophone letters ሐ/ኀ→ሀ, ሠ→ሰ, ዐ→አ, ፀ→ጸ, ሃ→ሀ, ኣ→አ (whole series)",
         "Applied" if homophones else "Disabled (--no-homophones)",
         f"{ev('normalise_homophone_letters_changed_token')} tokens changed"),
        ("Normalise", "Token empty after normalisation (e.g. lone `፡`)", "Dropped",
         ev("drop_token_empty_after_normalisation")),
        ("Tokenise", "Multi-word tokens with an internal space (names, units, numbers: `አዲስ አበባ`, `ኪሎ ሜትር`)",
         "Split into whitespace parts, each keeps the original tag, so training tokens match the "
         "whitespace tokeniser used at tagging time" if args.mwe == "split"
         else "Joined with `_` into one token",
         f"{ev('multiword_token_' + args.mwe)} tokens"),
        ("Tokenise", "Punctuation attached to a word (`ወሎ፣` N, `መራ።` V)",
         "Punctuation detached as its own PUNC token; the word keeps its tag",
         f"{ev('detach_punctuation_from_word_token_tag_PUNC')} pieces"),
        ("Tokenise", "All splitting combined", "Net tokens added", ev("tokens_added_by_splitting")),
        ("Segment", "No `<s>` markup in WIC",
         "Sentence ends after a PUNC token `።`, `!`, `?` or `፧`, and at the end of a title or article",
         f"{ev('sentence_closed_at_title_or_article_end_without_final_punct')} sentences closed at a "
         "title/article end without final punctuation"),
        ("Tag error", "Word-like text tagged PUNC (whole headlines, `ላይ`, `ስነ-`, garbage such as `ቭ`)",
         "Whole sentence dropped (true tag unknown; dropping single tokens would create false transitions)",
         f"{ev('word_tokens_tagged_PUNC_annotation_error')} word pieces → "
         f"{ev('drop_sentence_containing_word_tagged_PUNC')} sentences dropped"),
        ("Segment", "Sentence with only punctuation", "Dropped",
         ev("drop_sentence_with_only_punctuation")),
        ("Summary", "Tokens lost in dropped sentences", "—", ev("tokens_lost_in_dropped_sentences")),
        ("Tagset", "WIC tags", "Kept unchanged: no renaming or merging",
         f"{len(raw_tags)} tags before, {len(overall_tags)} after"),
        ("Split", "Article-level 80/10/10", f"Shuffle sorted doc ids with random.Random({args.seed})",
         f"{stats['train']['articles']}/{stats['val']['articles']}/{stats['test']['articles']} articles"),
    ]

    lines = [
        "# Phase 1 — WIC preprocessing log",
        "",
        "Generated by `python src/preprocess.py`. Every number below is recomputed on each run.",
        "",
        "## 1. Raw file inspection",
        "",
        f"- File: `{args.raw.name}`, {c['raw_lines']} lines, UTF-8, **Ethiopic (Fidel) script** "
        "(same script as GPAC, so no transliteration step is needed).",
        "- Token lines: `word<TAB>TAG<TAB>SERA-transliteration`.",
        "- Articles: `<doc id=\"…\">` (no closing `</doc>`). Each has a `<title>…</title>` headline "
        "and a `<dateline …/>` metadata line.",
        "- **Sentence boundaries are not marked**: there is no `<s>` tag, so sentences are recovered from "
        "sentence-final punctuation.",
        "- Punctuation is tokenised and tagged `PUNC` (`።` full stop, `፣` comma, `፤` semicolon, `\"`, `/`, `-`).",
        "- Malformed lines: empty words, page-number lines, a full stop without a tag, "
        "word-like tokens tagged PUNC, multi-word tokens with spaces, punctuation glued to words. "
        "Every malformed raw line is listed in `malformed_examples.tsv`.",
        "",
        "## 2. Decisions that change the corpus",
        "",
        md_table(["stage", "case", "decision", "count"], decisions),
        "",
        "## 3. Examples",
        "",
    ]
    for k, exs in sorted(log.examples.items()):
        lines.append(f"- **{k}** ({c[k]}): " + "; ".join(f"`{e}`" for e in exs[:4]))
    lines += [
        "",
        "## 4. Result",
        "",
        md_table(["subset"] + cols, rows),
        "",
        "OOV rate against the training vocabulary (before `<UNK>` mapping):",
        "",
        md_table(["subset", "tokens", "oov_tokens", "oov_rate"], oov_rows),
        "",
        f"Tags absent from validation or test: {', '.join(missing) if missing else 'none'}.",
        "",
        "## 5. Settings",
        "",
        f"- seed = {args.seed}; split shares = {config.SPLIT}; homophone normalisation = {homophones}; "
        f"multi-word tokens = {args.mwe}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
