"""Most-frequent-tag baseline

Each known word gets the tag it had most often in TRAINING; each unknown word gets the most
frequent tag overall. Ties are broken by tag name so the result is deterministic.
"""
from collections import Counter, defaultdict


class MostFrequentTag:
    def fit(self, sents):
        counts = defaultdict(Counter)
        for words, tags in sents:
            for w, t in zip(words, tags):
                counts[w][t] += 1
        self.word_tag = {w: min(c.items(), key=lambda kv: (-kv[1], kv[0]))[0] for w, c in counts.items()}
        overall = Counter(t for _, tags in sents for t in tags)
        self.default = min(overall.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        return self

    def tag(self, words):
        return [self.word_tag.get(w, self.default) for w in words]
