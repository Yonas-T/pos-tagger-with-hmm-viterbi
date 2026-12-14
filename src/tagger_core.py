"""Shared tagging pipeline for the CLI and the GUI (Task 4).

    raw text -> normalise + tokenise (same rules as Task 1) -> split into sentences
             -> map unknown words to <UNK...> -> Viterbi -> tags

"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from hmm import HMM  # noqa: E402
from tokenize_am import split_sentences, tokenize  # noqa: E402
from viterbi import viterbi  # noqa: E402


class Tagger:
    def __init__(self, model_dir: Path = config.MODELS_DIR):
        if not (model_dir / "hmm_params.npz").exists():
            sys.exit(f"No trained model in {model_dir}. Run: python run_all.py  (or src/tune.py then src/train.py)")
        self.model = HMM.load(model_dir)
        self.homophones = self.model.meta.get("homophone_normalisation", config.NORMALIZE_HOMOPHONES)

    def tag_tokens(self, words):
        m = self.model
        mapped = [m.map_word(w) for w in words]
        path, score, _, _ = viterbi([c for c, _ in mapped], m.log_pi, m.log_A, m.log_B, return_trellis=True)
        return {"tokens": [{"word": w, "tag": m.tags[p], "unk": mp != w, "mapped": mp if mp != w else None}
                           for w, p, (_, mp) in zip(words, path, mapped)],
                "log_score": score}

    def tag_text(self, text):
        """Tag every sentence in a raw string. Returns a list of sentence results."""
        tokens = tokenize(text, self.homophones)
        return [self.tag_tokens(s) for s in split_sentences(tokens)]

    def info(self):
        m = self.model
        return {"alpha": m.alpha, "k": m.k, "unk_mode": m.unk_mode, "tags": len(m.tags),
                "vocab": len(m.vocab), "trained_on": m.meta.get("trained_on", "train.tsv")}
