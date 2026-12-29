from collections import Counter

class SpellCheckerEngine:
    """Noisy-channel / Damerau-Levenshtein spelling correction starter."""

    def __init__(self, corpus_words):
        self.vocab = Counter(corpus_words)
        self.total_words = sum(self.vocab.values())
        self.vocab_size = len(self.vocab)

    def p_w(self, word: str) -> float:
        if not self.total_words or word not in self.vocab:
            return 0.0
        return self.vocab[word] / self.total_words

    def damerau_levenshtein_distance(self, s1: str, s2: str) -> int:
        len1, len2 = len(s1), len(s2)
        d = {}
        for i in range(-1, len1 + 1):
            d[(i, -1)] = i + 1
        for j in range(-1, len2 + 1):
            d[(-1, j)] = j + 1
        for i in range(len1):
            for j in range(len2):
                cost = 0 if s1[i] == s2[j] else 1
                d[(i, j)] = min(
                    d[(i - 1, j)] + 1,
                    d[(i, j - 1)] + 1,
                    d[(i - 1, j - 1)] + cost,
                )
                if i > 0 and j > 0 and s1[i] == s2[j - 1] and s1[i - 1] == s2[j]:
                    d[(i, j)] = min(d[(i, j)], d[(i - 2, j - 2)] + 1)
        return d.get((len1 - 1, len2 - 1), max(len1, len2))

    def get_candidates(self, word: str, max_distance: int = 2):
        return [
            (candidate, dist)
            for candidate in self.vocab
            if (dist := self.damerau_levenshtein_distance(word, candidate)) <= max_distance
        ]
