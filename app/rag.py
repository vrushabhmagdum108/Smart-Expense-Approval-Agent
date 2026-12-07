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
from sklearn.feature_extraction.text import TfidfVectorizer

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
            self.word_vectorizer, self.word_matrix = word_vec, word_matrix
            self.char_vectorizer, self.char_matrix = char_vec, char_matrix
        return len(chunks)

    def search(self, query: str, k: int = config.RAG_TOP_K) -> list[dict]:
        """Return the k most similar clauses with their similarity score (0-1)."""
        with self._lock:
            if self.word_vectorizer is None:
                raise RuntimeError("Vector store not built yet")
            # TF-IDF vectors are L2-normalised, so a dot product = cosine similarity.
            word = (self.word_matrix @ self.word_vectorizer.transform([query]).T).toarray().ravel()
            char = (self.char_matrix @ self.char_vectorizer.transform([query]).T).toarray().ravel()
            scores = 0.6 * word + 0.4 * char
            best = np.argsort(-scores)[:k]
            return [
                {**self.chunks[i].to_dict(), "score": round(float(scores[i]), 3)}
                for i in best
                if scores[i] > 0.02
            ]

    def get(self, clause_id: str) -> dict | None:
        for chunk in self.chunks:
            if chunk.clause_id == clause_id:
                return chunk.to_dict()
        return None


store = PolicyVectorStore()
