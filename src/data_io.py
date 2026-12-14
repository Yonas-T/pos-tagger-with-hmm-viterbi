"""Read/write the sentence-level TSV format used by every phase.

File format (UTF-8, tab-separated, header row): sent_id  doc_id  word  tag
"""
import csv
from pathlib import Path


def write_tsv(path: Path, sentences: list) -> None:
    """sentences: list of dicts {sent_id, doc_id, words, tags}."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\", lineterminator="\n")
        w.writerow(["sent_id", "doc_id", "word", "tag"])
        for s in sentences:
            assert len(s["words"]) == len(s["tags"])
            for word, tag in zip(s["words"], s["tags"]):
                w.writerow([s["sent_id"], s["doc_id"], word, tag])


def read_tsv_with_ids(path: Path) -> list:
    """Return list of (sent_id, words, tags)."""
    out, cur = [], None
    with open(path, encoding="utf-8") as f:
        r = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\")
        next(r)
        for sent_id, _doc, word, tag in r:
            if sent_id != cur:
                out.append((sent_id, [], []))
                cur = sent_id
            out[-1][1].append(word)
            out[-1][2].append(tag)
    return out


def read_tsv(path: Path) -> list:
    """Return list of (words, tags) tuples, one per sentence, in file order."""
    sents, cur_id, words, tags = [], None, [], []
    with open(path, encoding="utf-8") as f:
        r = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\")
        next(r)
        for sent_id, _doc, word, tag in r:
            if sent_id != cur_id and words:
                sents.append((words, tags))
                words, tags = [], []
            cur_id = sent_id
            words.append(word)
            tags.append(tag)
    if words:
        sents.append((words, tags))
    return sents
