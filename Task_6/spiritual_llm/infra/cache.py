import os
import pickle
import time
import logging
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple

import faiss
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

CACHE_DIR = "cache_store"
INDEX_PATH = os.path.join(CACHE_DIR, "semantic_cache.index")
META_PATH = os.path.join(CACHE_DIR, "semantic_cache_meta.pkl")

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384


@dataclass
class CacheEntry:
    query: str
    response: str
    strategy_used: str
    shlokas_retrieved: list
    emotion: str
    timestamp: float = field(default_factory=time.time)

#  FAISS inner-product index (cosine similarity via L2-normalised vectors).Thread-safe for single-process use. For multi-worker, use a shared cache service .
class SemanticCache:
    

    def __init__(self):
        self.model: Optional[SentenceTransformer] = None
        self.index: Optional[faiss.IndexFlatIP] = None
        self.entries: list[CacheEntry] = []


# Lifecycle methods which  load on startup, persist on shutdown

    def load(self):
        """Load embedding model, then restore index + metadata from disk if available."""
        logger.info("Loading embedding model: %s", EMBED_MODEL_NAME)
        self.model = SentenceTransformer(EMBED_MODEL_NAME)

        if os.path.exists(INDEX_PATH) and os.path.exists(META_PATH):
            logger.info("Restoring semantic cache from disk …")
            self.index = faiss.read_index(INDEX_PATH)
            with open(META_PATH, "rb") as f:
                self.entries = pickle.load(f)
            logger.info("Cache restored: %d entries", len(self.entries))
        else:
            logger.info("No existing cache found — starting fresh.")
            self.index = faiss.IndexFlatIP(EMBED_DIM)
            self.entries = []

    def persist(self):
        """Save FAISS index and metadata to disk (called on server shutdown)."""
        os.makedirs(CACHE_DIR, exist_ok=True)
        faiss.write_index(self.index, INDEX_PATH)
        with open(META_PATH, "wb") as f:
            pickle.dump(self.entries, f)
        logger.info("Semantic cache persisted: %d entries", len(self.entries))

# Embedding helper method  

    def _embed(self, text: str) -> np.ndarray:
        """Return a unit-normalised 384-dim float32 vector."""
        vec = self.model.encode([text], convert_to_numpy=True).astype("float32")
        faiss.normalize_L2(vec)
        return vec  # shape: (1, 384)

# Public API methods for lookup and store

    def lookup(
        self, query: str, threshold: float = 0.92
    ) -> Tuple[Optional[CacheEntry], float]:
        """
        Return (CacheEntry, similarity) if best match >= threshold, else (None, 0.0).
        Used for normal cache hits on the /chat endpoint.
        """
        if self.index.ntotal == 0:
            return None, 0.0

        vec = self._embed(query)
        scores, indices = self.index.search(vec, 1)
        sim = float(scores[0][0])
        idx = int(indices[0][0])

        if sim >= threshold:
            logger.info("Cache HIT (sim=%.4f, threshold=%.2f)", sim, threshold)
            return self.entries[idx], sim

        logger.debug("Cache MISS (best sim=%.4f)", sim)
        return None, sim

    def lookup_best(self, query: str) -> Tuple[Optional[CacheEntry], float]:
        """
        Return the best available match regardless of threshold.
        Used by the circuit breaker when the LLM is OPEN — serve whatever we have.
        """
        if self.index.ntotal == 0:
            return None, 0.0

        vec = self._embed(query)
        scores, indices = self.index.search(vec, 1)
        sim = float(scores[0][0])
        idx = int(indices[0][0])
        return self.entries[idx], sim

    def store(self, entry: CacheEntry):
        """Embed the query and add the entry to the index + metadata list."""
        vec = self._embed(entry.query)
        self.index.add(vec)
        self.entries.append(entry)
        logger.debug("Cache STORE — total entries: %d", len(self.entries))

    @property
    def size(self) -> int:
        return len(self.entries)


# Singleton instance so one single global instance of SemanticCache used by main.py and circuit_breaker.py
semantic_cache = SemanticCache()