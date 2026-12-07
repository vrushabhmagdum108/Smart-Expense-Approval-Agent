"""
RAG = Retrieval-Augmented Generation.

Simple idea:
  1. Split every policy document into small pieces ("chunks"), one per clause.
  2. Turn each chunk into a vector of numbers (an "embedding") that captures
     which words it contains and how important they are.
  3. When a claim comes in, turn the claim into a vector the same way and
     find the chunks whose vectors are closest (cosine similarity).
  4. Give ONLY those few relevant clauses to the LLM, so its answer is based
     on the real policy text instead of its own guesses.

For the embedding we use TF-IDF from scikit-learn: it runs locally, is free
and fast, and is easy to understand. We combine two views of the text:
whole words ("hotel", "receipt") and small letter groups ("cli", "lien")
so that "client" still matches "clients". In production you would swap it for a
neural embedding model (OpenAI, Gemini, sentence-transformers) and a vector
database (FAISS, Chroma, pgvector) - the flow stays exactly the same.
"""
import re
import threading
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from app import config


@dataclass
class Chunk:
    clause_id: str   # e.g. "TRV-3"
    title: str       # e.g. "Local cabs and taxis"
    document: str    # e.g. "Travel Policy"
    file: str        # e.g. "02_travel_policy.md"
    text: str        # the clause text itself

    def to_dict(self) -> dict:
        return self.__dict__.copy()


CLAUSE_HEADING = re.compile(r"^##\s+([A-Z]{2,5}-\d+)\s*:\s*(.+)$")


def split_into_chunks(file_name: str, markdown: str) -> list[Chunk]:
    """One chunk per '## ABC-1: Title' section."""
    doc_title = file_name
    chunks: list[Chunk] = []
    current = None
    for line in markdown.splitlines():
        if line.startswith("# ") and not line.startswith("## "):
            doc_title = line[2:].strip()
            continue
        match = CLAUSE_HEADING.match(line.strip())
        if match:
            current = Chunk(match.group(1), match.group(2).strip(), doc_title, file_name, "")
            chunks.append(current)
        elif current is not None:
            current.text += line + "\n"
    for chunk in chunks:
        chunk.text = chunk.text.strip()
    return [c for c in chunks if c.text]


class PolicyVectorStore:
    """A tiny in-memory vector store over the policy documents."""

    def __init__(self):
        self.chunks: list[Chunk] = []
        self.word_vectorizer: TfidfVectorizer | None = None
        self.char_vectorizer: TfidfVectorizer | None = None
        self.word_matrix = None
        self.char_matrix = None
        self.corpus: list[str] = []
        self._lock = threading.Lock()

    def build(self) -> int:
        chunks: list[Chunk] = []
        for path in sorted(config.POLICIES_DIR.glob("*.md")):
            chunks.extend(split_into_chunks(path.name, path.read_text(encoding="utf-8")))
        if not chunks:
            raise RuntimeError(f"No policy clauses found in {config.POLICIES_DIR}")

        # Each chunk is embedded with its title + document name for extra context.
        corpus = [f"{c.document}. {c.title}. {c.text}" for c in chunks]
        word_vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        word_matrix = word_vec.fit_transform(corpus)
        char_matrix = char_vec.fit_transform(corpus)

        with self._lock:
            self.chunks = chunks
            self.corpus = corpus
            self.word_vectorizer, self.word_matrix = word_vec, word_matrix
            self.char_vectorizer, self.char_matrix = char_vec, char_matrix
        return len(chunks)

    def keyword_scores(self, query: str) -> np.ndarray:
        """TF-IDF cosine similarity of the query with every chunk (0..1)."""
        with self._lock:
            if self.word_vectorizer is None:
                raise RuntimeError("Vector store not built yet")
            # TF-IDF vectors are L2-normalised, so a dot product = cosine similarity.
            word = (self.word_matrix @ self.word_vectorizer.transform([query]).T).toarray().ravel()
            char = (self.char_matrix @ self.char_vectorizer.transform([query]).T).toarray().ravel()
        return 0.6 * word + 0.4 * char

    def dense_scores(self, query: str, llm) -> np.ndarray:
        """Embedding cosine similarity (needs an LLM provider with an embeddings API)."""
        chunk_vectors = llm.embed(self.corpus)          # cached after the first time
        query_vector = llm.embed([query])[0]
        return chunk_vectors @ query_vector

    def search(self, query: str, k: int = config.RAG_TOP_K, method: str = "tfidf", alpha: float = 0.5,
               threshold: float = 0.02, llm=None) -> list[dict]:
        """Return the k most similar clauses.

        method: "tfidf"  - keyword match (exact words / letter groups)
                "dense"  - meaning match with embeddings ("cab" ~ "taxi")
                "hybrid" - alpha * dense + (1 - alpha) * keyword (both scaled to 0..1)
        """
        keyword = self.keyword_scores(query)
        dense = self.dense_scores(query, llm) if method in ("dense", "hybrid") else None
        if method == "tfidf":
            scores = keyword
        elif method == "dense":
            scores = dense
        else:
            scale = lambda v: v / v.max() if v.max() > 0 else v  # noqa: E731
            scores = alpha * scale(np.clip(dense, 0, None)) + (1 - alpha) * scale(keyword)
        best = np.argsort(-scores)[:k]
        hits = []
        for i in best:
            if scores[i] < threshold:
                continue
            hit = {**self.chunks[i].to_dict(), "score": round(float(scores[i]), 3),
                   "keyword_score": round(float(keyword[i]), 3)}
            if dense is not None:
                hit["dense_score"] = round(float(dense[i]), 3)
            hits.append(hit)
        return hits

    def explain(self, query: str) -> dict:
        """Show how text becomes a vector: tokens -> stop words removed -> TF-IDF weights."""
        tokens = re.findall(r"(?u)\b\w\w+\b", query.lower())
        kept = [t for t in tokens if t not in ENGLISH_STOP_WORDS]
        with self._lock:
            vec = self.word_vectorizer.transform([query])
            names = self.word_vectorizer.get_feature_names_out()
        weights = sorted(((names[j], round(float(vec[0, j]), 3)) for j in vec.nonzero()[1]),
                         key=lambda t: -t[1])
        return {
            "tokens": tokens,
            "removed_stop_words": [t for t in tokens if t in ENGLISH_STOP_WORDS],
            "kept": kept,
            "bigrams": [f"{a} {b}" for a, b in zip(kept, kept[1:])],
            "vector": [{"term": t, "weight": w} for t, w in weights[:15]],
            "vocabulary_size": len(names),
            "unknown_words": [t for t in kept if t not in set(names)],
        }

    def get(self, clause_id: str) -> dict | None:
        for chunk in self.chunks:
            if chunk.clause_id == clause_id:
                return chunk.to_dict()
        return None


store = PolicyVectorStore()
