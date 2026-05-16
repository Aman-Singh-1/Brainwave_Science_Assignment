"""
rag/shloka_rag.py
=================
HyDE + Cross-Encoder Re-Ranked Shloka RAG with Conflict Resolution.

Pipeline:
  Stage 1 — HyDE:          Generate hypothetical shloka via LLM → embed → FAISS top-6
  Stage 2 — Cross-Encoder: Re-rank top-6 → return top-3 with both scores
  Stage 3 — Conflict:      Detect tension between top-2 → resolve via secondary LLM call

All LLM calls are async. API key loaded exclusively from .env.
Token counting uses tiktoken (cl100k_base), never whitespace approximation.
LLM structured outputs are parsed into validated Pydantic models, never raw strings.

================================================================================
KNOWLEDGE CHECK ANSWERS
================================================================================

(a) WHY DOES HyDE OUTPERFORM DIRECT QUERY EMBEDDING FOR SPIRITUAL/EMOTIONAL QUERIES?

User queries like "I feel lost and overwhelmed" occupy a COLLOQUIAL, PRESENT-TENSE
region of the embedding space. Bhagavad Gita shloka translations occupy a FORMAL,
ARCHAIC, THIRD-PERSON, PHILOSOPHICAL region. These regions are geometrically distant
in the 384-dimensional space of all-MiniLM-L6-v2.

When you embed a raw colloquial query, its nearest neighbors are other colloquial
phrases — NOT shlokas. The cosine similarity between "I feel lost" and a Gita
translation is low simply due to vocabulary and register mismatch, not semantic
distance.

HyDE exploits the DOMAIN-STYLE ALIGNMENT property of dense embedding spaces:
text written in the same domain, vocabulary, and syntactic style as the target
corpus will land in the same embedding neighbourhood as that corpus. By prompting
the LLM to generate a SHORT hypothetical passage IN THE STYLE AND VOCABULARY OF
THE GITA (references to dharma, karma, detachment, steady-mind, the self, the
Lord), the HyDE vector lands in the same region as real shlokas. Retrieval becomes
a SAME-DOMAIN similarity search instead of a CROSS-DOMAIN one — recall improves
substantially.

The property exploited: embedding models encode DISTRIBUTIONAL SIMILARITY
(what words co-occur in what contexts), not just semantic meaning. HyDE manufactures
a query that shares the distributional fingerprint of the target corpus.

--------------------------------------------------------------------------------

(b) LATENCY IMPLICATIONS: 10,000 SHLOKAS, 100 REQ/S

BI-ENCODER — O(1) at query time (after offline indexing):
  • All 10,000 shloka embeddings are computed ONCE offline and stored in the
    FAISS IndexFlatIP.
  • At query time: 1 forward pass through the bi-encoder for the HyDE text
    (~5-8ms on CPU for 384-dim MiniLM) + FAISS brute-force dot products
    across 10,000 vectors (~1-2ms on CPU) = ~10ms total for Stage 1.
  • 100 req/s is trivially manageable.

CROSS-ENCODER — O(k) per request (k = 6 candidates):
  • The cross-encoder jointly encodes (query, passage) pairs — no precomputation
    possible. Each forward pass is ~10-30ms on CPU.
  • 6 pairs × ~20ms = ~120ms per request on CPU.
  • 100 req/s × 120ms = the system needs to process 12 requests simultaneously
    at any moment — well beyond single-threaded capacity on CPU.
  • This is the CRITICAL BOTTLENECK.

PRODUCTION MITIGATIONS:
  1. GPU inference: cross-encoder on a single T4 GPU reduces per-pair to ~1-3ms
     → 6 pairs = ~15ms total. 100 req/s becomes feasible.
  2. Async micro-batching: collect all candidate pairs from requests arriving in
     a 50ms window → run one large batch through the cross-encoder → return results.
     Amortizes GPU launch overhead across requests.
  3. Score caching: hash(normalize(query_text), shloka_id) → cross_encoder_score
     with a 1-hour TTL in Redis. Repeated or near-duplicate queries hit cache O(1).
  4. Reduce k: drop from 6 to 3-4 candidates. Each reduction saves 1-2 cross-encoder
     forward passes per request with minimal recall loss (the bi-encoder already
     filters well).
  5. ONNX export: export cross-encoder to ONNX with INT8 quantization → 3-5x CPU
     speedup at the cost of ~1-2% accuracy drop. Viable for high-traffic CPU deployments.
  6. Approximate FAISS index (IVF + PQ): for 10,000 shlokas the flat index is fine;
     at 1M+ shlokas, switch to IndexIVFPQ to keep Stage 1 under 5ms.

--------------------------------------------------------------------------------

(c) FAILURE MODE: SYNTACTICALLY VALID BUT PHILOSOPHICALLY WRONG LLM JUSTIFICATION

FAILURE MODE — "Confident Contextual Inversion":
  The LLM correctly identifies the philosophical tension between two shlokas,
  selects the WRONG shloka for the user's actual emotional need, and generates
  a grammatically perfect, philosophically-flavored justification for that wrong
  choice.

  Concrete example:
    User: "I just lost my job and need guidance on what to do next."
    Shloka A (rank 1): BG 2.47 — "Do your duty without attachment to results"
                        → action-oriented, appropriate here
    Shloka B (rank 2): BG 18.66 — "Surrender all duties to Me, I will free you
                        from all sins" → surrender-oriented

    LLM (wrong) output:
      recommended_shloka_id = "Ch 18 - Text 66"
      justification = "In a moment of professional loss, the practitioner must
                       first surrender the ego's attachment to outcomes and trust
                       divine providence — the fruit of action is not theirs to
                       claim."

    This justification is syntactically valid and philosophically coherent within
    the Gita's framework — but it is CONTEXTUALLY WRONG. The user needs action
    guidance (what to do next), not surrender guidance. The LLM has exploited the
    Gita's multi-interpretability to produce a convincing but harmful recommendation.

PROGRAMMATIC DETECTION:
  1. Build an EMOTION_ACTION_COMPATIBILITY_MAP:
       {
         "needs_action":    ["duty", "perseverance", "karma_yoga", "courage"],
         "anger":           ["detachment", "equanimity", "steady_mind"],
         "grief":           ["impermanence", "steady_mind", "self_knowledge"],
         "confusion":       ["discrimination", "duty", "self_knowledge"],
         "surrender":       ["devotion", "surrender", "divine_will"]
       }
  2. Classify the user query's emotional valence using a lightweight classifier
     (e.g., zero-shot classification via the same LLM with a structured prompt,
     or a fine-tuned small model on the emotion tags already present in the dataset).
  3. After receiving ConflictResolution, extract the recommended shloka's emotion
     tag from shloka_store.
  4. Check: is the emotion tag COMPATIBLE with the detected valence category?
     If the recommended shloka's tag is NOT in the compatible set for the detected
     valence → flag as "potential inversion", log for human review, and fall back
     to the shloka with the higher raw cross-encoder score (Stage 2 winner).
  5. Additionally: if the cross-encoder score of the recommended shloka is LOWER
     than the non-recommended one, the LLM has explicitly overridden the re-ranker.
     This is a strong signal of justification-driven reversal and should always
     be flagged.

================================================================================
"""

from __future__ import annotations

import os
import json
import asyncio
import logging
import numpy as np
import faiss
import tiktoken

from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
from functools import lru_cache

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator
from sentence_transformers import SentenceTransformer, CrossEncoder
from groq import AsyncGroq

# ── Load environment variables from .env ──────────────────────────────────────
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── Config — loaded from environment, never hardcoded ─────────────────────────
GROQ_API_KEY: str        = os.environ["GROQ_API_KEY"]        # raises KeyError if missing
GROQ_MODEL: str          = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
EMBEDDING_MODEL: str     = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CROSS_ENCODER_MODEL: str = os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
DATASET_PATH: str        = os.getenv("DATASET_PATH", "/home/guestid/Laab_saas/module_2/Task_2/data/top25_shlokas.json")

TOP_K_HYDE: int          = int(os.getenv("TOP_K_HYDE", "6"))
TOP_K_FINAL: int         = int(os.getenv("TOP_K_FINAL", "3"))
CONFLICT_SCORE_DIFF: float = float(os.getenv("CONFLICT_SCORE_DIFF", "0.05"))
CONFLICT_COSINE_MAX: float = float(os.getenv("CONFLICT_COSINE_MAX", "0.45"))
MAX_TOKENS_HYDE: int     = int(os.getenv("MAX_TOKENS_HYDE", "200"))
MAX_TOKENS_CONFLICT: int = int(os.getenv("MAX_TOKENS_CONFLICT", "350"))

# ── Tokenizer (tiktoken — not whitespace approximation) ───────────────────────
TOKENIZER = tiktoken.get_encoding("cl100k_base")


# ══════════════════════════════════════════════════════════════════════════════
# PYDANTIC MODELS
# ══════════════════════════════════════════════════════════════════════════════

class Shloka(BaseModel):
    """Represents a single Bhagavad Gita shloka entry."""
    id             : int
    chapter_verse  : str
    translation    : str
    purport        : str
    emotion        : str
    full_text      : str    # translation + purport, used for embedding
    faiss_index    : int    # position in FAISS index
    hyde_score     : Optional[float] = None
    cross_encoder_score: Optional[float] = None

    @field_validator("translation", "purport", "full_text", mode="before")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        return v.strip() if isinstance(v, str) else v


class ConflictResolution(BaseModel):
    """
    Typed output from the secondary LLM conflict-resolution call.
    Never constructed from a raw string — always model_validate(json.loads(...)).
    """
    philosophical_tension  : str   = Field(..., description="The core philosophical disagreement between the two shlokas")
    recommended_shloka_id  : str   = Field(..., description="chapter_verse of the more contextually appropriate shloka")
    justification          : str   = Field(..., description="One sentence explaining why that shloka fits the user's situation")
    recommended_rank       : int   = Field(..., ge=1, le=2, description="1 if Shloka A recommended, 2 if Shloka B")

    @field_validator("recommended_rank", mode="before")
    @classmethod
    def coerce_rank(cls, v: Any) -> int:
        try:
            return int(v)
        except (TypeError, ValueError):
            raise ValueError(f"recommended_rank must be 1 or 2, got: {v!r}")


class RetrievalResult(BaseModel):
    """Full output of the retrieve_shlokas() pipeline."""
    query                : str
    hyde_text            : str
    top_shlokas          : List[Shloka]
    conflict_detected    : bool
    conflict_resolution  : Optional[ConflictResolution] = None
    query_token_count    : int
    hyde_token_count     : int


# ══════════════════════════════════════════════════════════════════════════════
# MODULE-LEVEL SINGLETONS  (loaded once at import time)
# ══════════════════════════════════════════════════════════════════════════════

logger.info("Loading bi-encoder: %s", EMBEDDING_MODEL)
_bi_encoder = SentenceTransformer(EMBEDDING_MODEL)
EMBEDDING_DIM: int = _bi_encoder.get_sentence_embedding_dimension()

logger.info("Loading cross-encoder: %s", CROSS_ENCODER_MODEL)
_cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)

logger.info("Initialising Groq async client")
_groq_client = AsyncGroq(api_key=GROQ_API_KEY)


# ══════════════════════════════════════════════════════════════════════════════
# DATASET LOADING & FAISS INDEX CONSTRUCTION
# ══════════════════════════════════════════════════════════════════════════════

def _load_dataset(path: str) -> Tuple[List[Shloka], np.ndarray, faiss.IndexFlatIP]:
    """
    Load shlokas from JSON, embed all full_texts, L2-normalise,
    and build a FAISS IndexFlatIP (inner product = cosine after L2-norm).

    Returns:
        shloka_store      — list of Shloka objects
        shloka_embeddings — (N, 384) float32 array, L2-normalised
        faiss_index       — IndexFlatIP with all embeddings added
    """
    resolved = Path(path)
    if not resolved.exists():
        # Try relative to this file's directory
        resolved = Path(__file__).parent.parent / path
    if not resolved.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}' or '{resolved}'. "
            "Set DATASET_PATH in .env to the correct location."
        )

    with open(resolved, "r", encoding="utf-8") as f:
        raw: List[Dict[str, Any]] = json.load(f)

    logger.info("Loaded %d shlokas from %s", len(raw), resolved)

    shloka_store: List[Shloka] = []
    corpus_texts: List[str] = []

    for idx, item in enumerate(raw):
        translation = str(item.get("Translation", "")).strip()
        purport     = str(item.get("Purport", "")).strip()
        full_text   = f"{translation} {purport}"

        shloka_store.append(Shloka(
            id            = idx,
            chapter_verse = str(item.get("Shloak No", f"shloka_{idx}")),
            translation   = translation,
            purport       = purport,
            emotion       = str(item.get("emotion", "unknown")),
            full_text     = full_text,
            faiss_index   = idx,
        ))
        corpus_texts.append(full_text)

    logger.info("Embedding %d shlokas (batch)...", len(corpus_texts))
    embeddings = _bi_encoder.encode(
        corpus_texts,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=False,
    ).astype(np.float32)

    # L2-normalise IN-PLACE so that FAISS inner product == cosine similarity
    faiss.normalize_L2(embeddings)
    logger.info("Embeddings shape: %s, dtype: %s", embeddings.shape, embeddings.dtype)

    index = faiss.IndexFlatIP(EMBEDDING_DIM)
    index.add(embeddings)
    logger.info("FAISS index built: %d vectors", index.ntotal)

    return shloka_store, embeddings, index


# Build at import time so every request reuses the same index
SHLOKA_STORE, SHLOKA_EMBEDDINGS, FAISS_INDEX = _load_dataset(DATASET_PATH)


# ══════════════════════════════════════════════════════════════════════════════
# HELPER UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def count_tokens(text: str) -> int:
    """Count tokens using tiktoken cl100k_base — never whitespace approximation."""
    return len(TOKENIZER.encode(text))


def _build_context_string(conversation_context: List[Dict[str, str]], turns: int = 2) -> str:
    """Format the last `turns` conversation turns as a readable string."""
    if not conversation_context:
        return ""
    recent = conversation_context[-turns:]
    return "\n".join(
        f"{turn.get('role', 'user').upper()}: {turn.get('content', '')}"
        for turn in recent
    )


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 1 — HyDE GENERATION
# ══════════════════════════════════════════════════════════════════════════════

async def generate_hypothetical_shloka(
    query: str,
    conversation_context: List[Dict[str, str]],
) -> str:
    """
    HyDE (Hypothetical Document Embedding) — Stage 1.

    Instead of embedding the raw user query (which lives in a colloquial
    embedding region far from Gita text), we ask the LLM to generate a
    hypothetical shloka-style passage written in the vocabulary and style
    of the Bhagavad Gita. Embedding THIS text yields a vector that lives
    in the same region as real shlokas — vastly improving retrieval recall.

    Args:
        query:                Raw user query / emotional situation.
        conversation_context: Recent conversation turns for grounding.

    Returns:
        A short hypothetical Gita-style passage as plain text.
    """
    context_str = _build_context_string(conversation_context)

    system_prompt = (
        "You are a Bhagavad Gita scholar with deep knowledge of Vedic philosophy. "
        "When given a user's emotional situation or spiritual query, generate a SHORT "
        "hypothetical passage (3-5 sentences) written in the translation style of the "
        "Bhagavad Gita — as if it were a shloka translation and brief purport that "
        "would be the PERFECT spiritual answer to this situation. "
        "Use Gita vocabulary: dharma, karma, detachment, steady mind, action without "
        "desire for fruits, the eternal Self, the Lord, sense gratification, etc. "
        "Do NOT include chapter numbers, verse labels, or Sanskrit. "
        "Output plain text only — no markdown, no bullet points."
    )

    user_parts = [f"User's situation: {query}"]
    if context_str:
        user_parts.append(f"\nRecent conversation:\n{context_str}")
    user_parts.append("\nGenerate the hypothetical Gita passage:")
    user_prompt = "\n".join(user_parts)

    prompt_tokens = count_tokens(system_prompt) + count_tokens(user_prompt)
    logger.info("[HyDE] Prompt tokens: %d", prompt_tokens)

    response = await _groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        max_tokens=MAX_TOKENS_HYDE,
        temperature=0.7,
    )

    hyde_text = response.choices[0].message.content.strip()
    logger.info("[HyDE] Output tokens: %d | text[:80]: %s", count_tokens(hyde_text), hyde_text[:80])
    return hyde_text


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 2 — BI-ENCODER RETRIEVAL + CROSS-ENCODER RE-RANKING
# ══════════════════════════════════════════════════════════════════════════════

async def _hyde_faiss_search(hyde_text: str) -> List[Shloka]:
    """
    Embed the HyDE text and search FAISS for top-K candidates.
    Returns a list of Shloka objects with hyde_score set.
    This is CPU-bound but kept async-compatible via run_in_executor
    for use inside FastAPI's event loop.
    """
    loop = asyncio.get_event_loop()

    def _embed_and_search() -> Tuple[np.ndarray, np.ndarray]:
        vec = _bi_encoder.encode(
            [hyde_text],
            convert_to_numpy=True,
            normalize_embeddings=False,
        ).astype(np.float32)
        faiss.normalize_L2(vec)
        return FAISS_INDEX.search(vec, TOP_K_HYDE)

    scores_arr, indices_arr = await loop.run_in_executor(None, _embed_and_search)

    candidates: List[Shloka] = []
    for score, idx in zip(scores_arr[0].tolist(), indices_arr[0].tolist()):
        if idx == -1:
            continue
        shloka = SHLOKA_STORE[idx].model_copy(deep=True)
        shloka.hyde_score = round(float(score), 6)
        candidates.append(shloka)

    logger.info("[FAISS] Retrieved %d candidates", len(candidates))
    return candidates


async def _cross_encoder_rerank(
    query: str,
    candidates: List[Shloka],
) -> List[Shloka]:
    """
    Score all candidate (query, shloka_text) pairs through the cross-encoder
    and return the top-3 sorted by cross-encoder score descending.

    The cross-encoder sees the ORIGINAL user query (not the HyDE text) —
    this ensures the final ranking is anchored to what the user actually asked.
    """
    loop = asyncio.get_event_loop()
    pairs = [(query, c.full_text) for c in candidates]

    def _predict() -> List[float]:
        return _cross_encoder.predict(pairs).tolist()

    ce_scores: List[float] = await loop.run_in_executor(None, _predict)

    for shloka, score in zip(candidates, ce_scores):
        shloka.cross_encoder_score = round(float(score), 6)

    ranked = sorted(
        candidates,
        key=lambda s: s.cross_encoder_score or -999,
        reverse=True,
    )
    top_k = ranked[:TOP_K_FINAL]

    logger.info("[CrossEncoder] Top-%d after re-ranking:", TOP_K_FINAL)
    for i, s in enumerate(top_k):
        logger.info(
            "  Rank %d: %s | HyDE=%.4f | CE=%.4f",
            i + 1, s.chapter_verse, s.hyde_score or 0, s.cross_encoder_score or 0,
        )
    return top_k


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 3 — CONFLICT DETECTION
# ══════════════════════════════════════════════════════════════════════════════

def detect_conflict(top_shlokas: List[Shloka]) -> bool:
    """
    A conflict is flagged when BOTH conditions hold for rank-1 and rank-2:

    1. Cross-encoder scores within CONFLICT_SCORE_DIFF (0.05):
       The re-ranker is nearly equally confident about both — no clear winner.
    2. Cosine similarity between their bi-encoder embeddings < CONFLICT_COSINE_MAX (0.45):
       They are semantically DIFFERENT despite having similar relevance scores.

    Both conditions together signal a genuine philosophical tension, not just
    numerical noise. A small score difference with HIGH cosine similarity would
    just mean the shlokas are redundant (not a real conflict).
    """
    if len(top_shlokas) < 2:
        return False

    r1, r2 = top_shlokas[0], top_shlokas[1]

    # Condition 1: score proximity
    score_diff = abs((r1.cross_encoder_score or 0) - (r2.cross_encoder_score or 0))
    scores_close = score_diff < CONFLICT_SCORE_DIFF

    # Condition 2: semantic distance (dot product of L2-normalised = cosine)
    vec1 = SHLOKA_EMBEDDINGS[r1.faiss_index]
    vec2 = SHLOKA_EMBEDDINGS[r2.faiss_index]
    cosine_sim = float(np.dot(vec1, vec2))
    semantically_different = cosine_sim < CONFLICT_COSINE_MAX

    logger.info(
        "[Conflict] score_diff=%.4f (<%s)=%s | cosine=%.4f (<%.2f)=%s → conflict=%s",
        score_diff, CONFLICT_SCORE_DIFF, scores_close,
        cosine_sim, CONFLICT_COSINE_MAX, semantically_different,
        scores_close and semantically_different,
    )

    return scores_close and semantically_different


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 4 — CONFLICT RESOLUTION (secondary LLM call)
# ══════════════════════════════════════════════════════════════════════════════

async def resolve_conflict(
    shloka_a: Shloka,
    shloka_b: Shloka,
    user_query: str,
    conversation_context: List[Dict[str, str]],
) -> Optional[ConflictResolution]:
    """
    Secondary LLM call to resolve philosophical tension between two shlokas.

    The LLM is asked to:
      1. Identify the philosophical tension between the two shlokas.
      2. State which is more contextually appropriate for the user's situation.
      3. Output a one-sentence justification.

    Returns a validated ConflictResolution Pydantic model.
    Returns None if the LLM output cannot be JSON-parsed or model-validated.
    NEVER returns a raw string.
    """
    context_str = _build_context_string(conversation_context)

    system_prompt = (
        "You are a Bhagavad Gita philosopher and spiritual counselor. "
        "You will receive two shlokas that appear to be philosophically in tension, "
        "a user's query, and recent conversation context. "
        "Your task: determine which shloka is more contextually appropriate for "
        "this specific user's situation.\n\n"
        "CRITICAL: Respond with ONLY a valid JSON object — no markdown backticks, "
        "no preamble, no explanation outside the JSON.\n"
        "The JSON must contain exactly these four keys:\n"
        "  \"philosophical_tension\"  : string — what these two shlokas disagree on\n"
        "  \"recommended_shloka_id\"  : string — chapter_verse of the better-fit shloka\n"
        "  \"justification\"          : string — ONE sentence why that shloka fits better\n"
        "  \"recommended_rank\"       : integer — 1 if Shloka A, 2 if Shloka B"
    )

    purport_a = shloka_a.purport[:350] + "..." if len(shloka_a.purport) > 350 else shloka_a.purport
    purport_b = shloka_b.purport[:350] + "..." if len(shloka_b.purport) > 350 else shloka_b.purport

    user_prompt = (
        f"USER QUERY: {user_query}\n"
        + (f"\nRECENT CONVERSATION:\n{context_str}\n" if context_str else "")
        + f"\nSHLOKA A ({shloka_a.chapter_verse}):\n"
        f"  Translation: {shloka_a.translation}\n"
        f"  Purport: {purport_a}\n"
        f"\nSHLOKA B ({shloka_b.chapter_verse}):\n"
        f"  Translation: {shloka_b.translation}\n"
        f"  Purport: {purport_b}\n"
        f"\nRespond with only the JSON object:"
    )

    prompt_tokens = count_tokens(system_prompt) + count_tokens(user_prompt)
    logger.info("[ConflictLLM] Prompt tokens: %d", prompt_tokens)

    try:
        response = await _groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            max_tokens=MAX_TOKENS_CONFLICT,
            temperature=0.2,  # low temperature for structured / deterministic output
        )

        raw_text = response.choices[0].message.content.strip()
        logger.info("[ConflictLLM] Raw response: %s", raw_text[:250])

        # Strip markdown code fences the LLM may add despite instructions
        if raw_text.startswith("```"):
            lines = raw_text.split("\n")
            raw_text = "\n".join(
                line for line in lines
                if not line.strip().startswith("```")
            ).strip()

        parsed: Dict[str, Any] = json.loads(raw_text)
        resolution = ConflictResolution.model_validate(parsed)
        logger.info(
            "[ConflictLLM] Resolved → recommended: %s (rank %d)",
            resolution.recommended_shloka_id,
            resolution.recommended_rank,
        )
        return resolution

    except json.JSONDecodeError as exc:
        logger.error("[ConflictLLM] JSON parse failed: %s | raw=%s", exc, raw_text[:200])
        return None
    except Exception as exc:
        logger.error("[ConflictLLM] Pydantic validation failed: %s", exc)
        return None


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PUBLIC API — retrieve_shlokas()
# ══════════════════════════════════════════════════════════════════════════════

async def retrieve_shlokas(
    query: str,
    conversation_context: Optional[List[Dict[str, str]]] = None,
) -> RetrievalResult:
    """
    Full end-to-end pipeline:

      Stage 1 — HyDE:          LLM generates hypothetical shloka → embed → FAISS top-6
      Stage 2 — Re-ranking:    Cross-encoder scores all 6 → top-3 returned
      Stage 3 — Conflict:      Detect tension between rank-1 and rank-2
      Stage 4 — Resolution:    If conflict → secondary LLM call → ConflictResolution

    Args:
        query:                User's emotional/spiritual query (plain text).
        conversation_context: List of {role, content} dicts (recent turns).

    Returns:
        RetrievalResult Pydantic model (fully typed, never raw dict/string).
    """
    if conversation_context is None:
        conversation_context = []

    query_tokens = count_tokens(query)
    logger.info("[Pipeline] Query (%d tokens): %s", query_tokens, query[:80])

    # ── Stage 1: HyDE ──────────────────────────────────────────────────────
    hyde_text  = await generate_hypothetical_shloka(query, conversation_context)
    candidates = await _hyde_faiss_search(hyde_text)

    # ── Stage 2: Cross-encoder re-ranking ──────────────────────────────────
    top_shlokas = await _cross_encoder_rerank(query, candidates)

    # ── Stage 3: Conflict detection ─────────────────────────────────────────
    conflict_detected = detect_conflict(top_shlokas)

    # ── Stage 4: Conflict resolution ────────────────────────────────────────
    conflict_resolution: Optional[ConflictResolution] = None
    if conflict_detected:
        logger.info("[Pipeline] Conflict detected — calling resolve_conflict()")
        conflict_resolution = await resolve_conflict(
            shloka_a=top_shlokas[0],
            shloka_b=top_shlokas[1],
            user_query=query,
            conversation_context=conversation_context,
        )

    return RetrievalResult(
        query               = query,
        hyde_text           = hyde_text,
        top_shlokas         = top_shlokas,
        conflict_detected   = conflict_detected,
        conflict_resolution = conflict_resolution,
        query_token_count   = query_tokens,
        hyde_token_count    = count_tokens(hyde_text),
    )


# ══════════════════════════════════════════════════════════════════════════════
# QUICK SMOKE-TEST  (python -m rag.shloka_rag)
# ══════════════════════════════════════════════════════════════════════════════

async def _smoke_test() -> None:
    query = "I am filled with anger and cannot think clearly about my duty"
    print(f"\n{'='*60}")
    print(f"SMOKE TEST QUERY: {query}")
    print("="*60)

    result = await retrieve_shlokas(query, [])

    print(f"\nHyDE text ({result.hyde_token_count} tokens):")
    print(f"  {result.hyde_text[:200]}...")

    print(f"\nTop-{len(result.top_shlokas)} shlokas:")
    for i, s in enumerate(result.top_shlokas):
        print(f"  [{i+1}] {s.chapter_verse} | emotion={s.emotion} | HyDE={s.hyde_score:.4f} | CE={s.cross_encoder_score:.4f}")
        print(f"       {s.translation[:100]}...")

    print(f"\nConflict detected : {result.conflict_detected}")
    if result.conflict_resolution:
        cr = result.conflict_resolution
        print(f"  Tension      : {cr.philosophical_tension}")
        print(f"  Recommended  : {cr.recommended_shloka_id} (rank {cr.recommended_rank})")
        print(f"  Justification: {cr.justification}")


if __name__ == "__main__":
    asyncio.run(_smoke_test())