"""
keyword_search.py  --  BM25 keyword search: the baseline we compare against.

Why have a baseline at all? "Semantic search works" means nothing on its own.
The useful question is: does it beat the simple thing? BM25 is the standard
keyword-ranking method (it is what classic search engines were built on). It
scores a chunk higher when it contains the question's words, especially rare
words, and does not care about meaning at all.

So BM25 finds "attendance" when you ask about "attendance", but not when you
ask "how many classes can I skip?". Comparing the two on the same questions
shows what the embedding model actually adds - and where it does not help.

Pure Python, no extra libraries. Plurals are reduced with the simple
"S-stemmer" (classes -> classe, policies -> policy); nothing cleverer, so the
comparison stays easy to explain.
"""

import math
import re
from collections import Counter

TOKEN = re.compile(r"[a-z0-9]+")

STOPWORDS = set("""
a about after all also am an and any are as at be been before being but by can could did do
does for from had has have how i if in into is it its may me might more must my no not of on
or our shall should so such than that the their them then there these they this those to
under up upon us was we were what when where which while who whom why will with would you your
""".split())


def s_stem(word):
    """Harman's S-stemmer: removes plural endings only."""
    if word.endswith("ies") and not word.endswith(("eies", "aies")):
        return word[:-3] + "y"
    if word.endswith("es") and not word.endswith(("aes", "ees", "oes")):
        return word[:-1]
    if word.endswith("s") and not word.endswith(("us", "ss")):
        return word[:-1]
    return word


def tokenize(text):
    return [s_stem(t) for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:

    def __init__(self, texts, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        docs = [tokenize(t) for t in texts]
        self.term_counts = [Counter(d) for d in docs]
        self.lengths = [len(d) for d in docs]
        self.avg_length = (sum(self.lengths) / len(docs)) if docs else 0.0
        n_docs = len(docs)
        doc_freq = Counter(term for d in docs for term in set(d))
        # rare words count for more than common ones
        self.idf = {term: math.log(1 + (n_docs - df + 0.5) / (df + 0.5)) for term, df in doc_freq.items()}

    def scores(self, query):
        terms = tokenize(query)
        result = []
        for counts, length in zip(self.term_counts, self.lengths):
            score = 0.0
            for term in terms:
                f = counts.get(term, 0)
                if f:
                    norm = self.k1 * (1 - self.b + self.b * length / self.avg_length)
                    score += self.idf[term] * f * (self.k1 + 1) / (f + norm)
            result.append(score)
        return result

    def search(self, query, k=5):
        """[(index, score), ...] best first. Chunks sharing no word with the query are never returned."""
        scores = self.scores(query)
        order = sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: (-scores[i], i))
        return [(i, scores[i]) for i in order[:k]]


def shared_words(a, b):
    """Content words two texts have in common (after stop-word removal and S-stemming)."""
    return sorted(set(tokenize(a)) & set(tokenize(b)))
