"""
main.py — Async FastAPI: /chat (POST) and /chat/stream (GET SSE)

Uses Groq API (llama3-8b-8192) as the LLM backend.
Full pipeline per request:
  1. Safety check
  2. Semantic cache lookup
  3. Circuit breaker gate
  4. Conversation history
  5. RAG (shloka retrieval)
  6. Bandit strategy selection
  7. LLM call (Groq)
  8. Judge evaluation (fire-and-forget)
  9. Cache store
 10. DB persist

Knowledge Check 6 Answers:
---------------------------------------------------------------------------
(a) CACHE KEY RISK IN MENTAL HEALTH DOMAIN
    Two queries can be lexically near-identical but emotionally opposite.
    "I'm tired of everything" from a grief context (suicidal ideation risk)
    vs. the same phrase from a work-burnout context need very different
    responses. A cosine similarity of 0.92 on the raw query embedding will
    collapse these into the same cache hit, potentially serving an
    inappropriate — even harmful — response.

    Fix: Make the cache key context-aware by concatenating (or averaging)
    the embedding of the query WITH the embedding of the detected emotion
    label and/or a short summary of recent turns before computing similarity.
    Alternatively, store (user_id, emotion) as a hard shard key so cache
    lookups only match within the same emotional context bucket.

(b) MULTI-WORKER CONCURRENCY WITH SQLITE
    SQLite uses file-level locking. With uvicorn --workers 4, each worker
    process has its OWN in-memory copy of the circuit_breaker_state table
    after startup. Worker A can trip the circuit to OPEN while Workers B,
    C, D still see CLOSED — they keep calling the failing LLM.
    Similarly, the in-process FAISS cache is not shared; each worker builds
    its own independent index, so cache hits are inconsistent.

    Correct solution: Replace SQLite + in-memory FAISS with:
      - Redis (or Postgres) for the circuit breaker state — single source
        of truth, atomic compare-and-swap for state transitions.
      - A shared cache service (Redis with vector extension, or a dedicated
        cache microservice) for semantic cache lookups, OR run the cache
        in a single dedicated worker and route cache checks through an
        internal HTTP call / message queue.

(c) ASYNC DEF vs. BLOCKING sqlite3
    FastAPI runs on an asyncio event loop (single OS thread per worker).
    When you `await` an I/O call (aiosqlite, httpx, etc.), Python suspends
    the current coroutine and hands control back to the event loop, which
    can then service other requests. No thread is blocked.

    A synchronous sqlite3 call, however, does NOT yield to the event loop.
    The OS thread blocks inside the C extension until the disk I/O
    completes — which can take tens of milliseconds. During that time the
    event loop is frozen: zero other requests can be processed.
    At 100 req/s this causes cascading latency spikes and timeouts.

    Fix: always use aiosqlite (or run_in_executor for other blocking libs)
    inside async def handlers.
---------------------------------------------------------------------------
"""

import os
import json
import time
import logging
import asyncio
from typing import AsyncGenerator, Optional

import aiosqlite
import tiktoken
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv

# Groq SDK
from groq import AsyncGroq

# Internal infra
from infra.cache import semantic_cache, CacheEntry
from infra.circuit_breaker import circuit_breaker, CircuitOpenError

load_dotenv()

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DB_PATH = os.getenv("DB_PATH", "spiritual_llm.db")
GROQ_API_KEY = os.getenv("LLM_API_KEY", "")
GROQ_MODEL = os.getenv("LLM_MODEL", "llama3-8b-8192")
SAFETY_KEYWORDS_PATH = os.getenv("SAFETY_KEYWORDS_PATH", "config/safety_keywords.json")

SAFETY_MESSAGE = (
    "It sounds like you may be going through something very difficult. "
    "Please reach out to a mental health professional or a crisis helpline. "
    "In India you can call iCall: 9152987821. You are not alone."
)

# tiktoken for token counting
_enc = tiktoken.get_encoding("cl100k_base")

# Groq async client
groq_client = AsyncGroq(api_key=GROQ_API_KEY)

# ---------------------------------------------------------------------------
# Graceful stubs for tasks 1–5 modules
# ---------------------------------------------------------------------------
try:
    from generation.safety import check_safety
except ImportError:
    async def check_safety(message: str) -> bool:
        """Return True if message contains a safety keyword."""
        try:
            with open(SAFETY_KEYWORDS_PATH) as f:
                keywords = json.load(f).get("keywords", [])
        except Exception:
            keywords = ["suicide", "kill myself", "end my life", "want to die"]
        return any(kw.lower() in message.lower() for kw in keywords)

try:
    from history.graph import get_relevant_context
except ImportError:
    async def get_relevant_context(user_id: str, query: str, token_budget: int = 1200) -> str:
        return ""

try:
    from rag.shloka_rag import retrieve_shlokas
except ImportError:
    async def retrieve_shlokas(query: str, context: str) -> dict:
        return {"shlokas": [], "emotion": "neutral", "conflict_resolved": False}

try:
    from generation.bandit import select_strategy
except ImportError:
    async def select_strategy(emotion: str) -> str:
        return "Providing Suggestions"

try:
    from eval.judge import evaluate_response
except ImportError:
    async def evaluate_response(*args, **kwargs) -> float:
        return 3.0

try:
    from generation.bandit import update_q_value
except ImportError:
    async def update_q_value(emotion: str, strategy: str, reward: float):
        pass

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(title="Spiritual LLM — Task 6", version="1.0.0")


# ---------------------------------------------------------------------------
# Startup / Shutdown
# ---------------------------------------------------------------------------
@app.on_event("startup")
async def startup():
    logger.info("Startup: initialising DB, cache, circuit breaker …")
    await _init_db()
    await circuit_breaker.init_db()
    semantic_cache.load()
    logger.info("Startup complete.")


@app.on_event("shutdown")
async def shutdown():
    logger.info("Shutdown: persisting cache …")
    semantic_cache.persist()


# ---------------------------------------------------------------------------
# DB init
# ---------------------------------------------------------------------------
async def _init_db():
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("""
            CREATE TABLE IF NOT EXISTS chat_turns (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id     TEXT    NOT NULL,
                conv_id     TEXT,
                role        TEXT    NOT NULL,
                content     TEXT    NOT NULL,
                strategy    TEXT,
                emotion     TEXT,
                tokens      INTEGER,
                created_at  REAL    NOT NULL
            )
        """)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS judge_scores (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                turn_id     INTEGER,
                mean_score  REAL,
                created_at  REAL    NOT NULL
            )
        """)
        await db.commit()


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    user_id: str
    message: str
    conversation_id: Optional[str] = "default"
    temperature: Optional[float] = 0.7


class ChatResponse(BaseModel):
    response: str
    strategy_used: str
    shlokas_retrieved: list
    conflict_resolved: bool
    history_summarised: bool
    cache_hit: bool
    circuit_open: bool
    latency_ms: float
    token_count: int


# ---------------------------------------------------------------------------
# Shared pipeline
# ---------------------------------------------------------------------------
async def _run_pipeline(
    user_id: str,
    message: str,
    conversation_id: str,
    temperature: float,
) -> ChatResponse:
    t0 = time.time()

    # 1. Safety check
    if await check_safety(message):
        return ChatResponse(
            response=SAFETY_MESSAGE,
            strategy_used="Safety",
            shlokas_retrieved=[],
            conflict_resolved=False,
            history_summarised=False,
            cache_hit=False,
            circuit_open=False,
            latency_ms=(time.time() - t0) * 1000,
            token_count=len(_enc.encode(SAFETY_MESSAGE)),
        )

    # 2. Semantic cache lookup
    cached_entry, sim = semantic_cache.lookup(message, threshold=0.92)
    if cached_entry:
        return ChatResponse(
            response=cached_entry.response,
            strategy_used=cached_entry.strategy_used,
            shlokas_retrieved=cached_entry.shlokas_retrieved,
            conflict_resolved=False,
            history_summarised=False,
            cache_hit=True,
            circuit_open=False,
            latency_ms=(time.time() - t0) * 1000,
            token_count=len(_enc.encode(cached_entry.response)),
        )

    # 3. Circuit breaker gate
    cb_state = await circuit_breaker.get_current_state()
    if cb_state == "OPEN":
        best_entry, _ = semantic_cache.lookup_best(message)
        if best_entry:
            return ChatResponse(
                response=best_entry.response,
                strategy_used=best_entry.strategy_used,
                shlokas_retrieved=best_entry.shlokas_retrieved,
                conflict_resolved=False,
                history_summarised=False,
                cache_hit=True,
                circuit_open=True,
                latency_ms=(time.time() - t0) * 1000,
                token_count=len(_enc.encode(best_entry.response)),
            )
        raise HTTPException(status_code=503, detail="LLM unavailable and no cache available.")

    # 4. Conversation history
    history_text = await get_relevant_context(user_id, message)
    history_summarised = bool(history_text)

    # 5. RAG — shloka retrieval
    rag_result = await retrieve_shlokas(message, history_text)
    shlokas = rag_result.get("shlokas", [])
    emotion = rag_result.get("emotion", "neutral")
    conflict_resolved = rag_result.get("conflict_resolved", False)
    conflict_justification = rag_result.get("conflict_justification", "")

    # 6. Bandit strategy selection
    strategy = await select_strategy(emotion)

    # 7. Build prompt
    shloka_text = "\n".join(
        f"[{s.get('chapter','?')}.{s.get('verse','?')}] {s.get('text','')}"
        for s in shlokas
    ) if shlokas else "No specific shlokas retrieved."

    conflict_note = (
        f"\nConflict resolved: {conflict_justification}" if conflict_resolved else ""
    )

    system_prompt = (
        "You are a compassionate spiritual guide trained in the Bhagavad Gita. "
        "Respond with warmth, wisdom, and practical guidance. "
        f"Apply the strategy: {strategy}."
    )

    user_prompt = (
        f"User emotional state: {emotion}\n"
        f"Relevant Bhagavad Gita shlokas:\n{shloka_text}{conflict_note}\n\n"
        f"Conversation history:\n{history_text}\n\n"
        f"User message: {message}\n\n"
        "Provide a thoughtful, empathetic response integrating the shloka wisdom. "
        "Keep the response under 200 words."
    )

    # 8. LLM call (Groq) — wrapped in circuit breaker
    final_text = ""
    try:
        async with circuit_breaker.guard():
            completion = await groq_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=400,
            )
            final_text = completion.choices[0].message.content.strip()
    except CircuitOpenError:
        best_entry, _ = semantic_cache.lookup_best(message)
        if best_entry:
            return ChatResponse(
                response=best_entry.response,
                strategy_used=best_entry.strategy_used,
                shlokas_retrieved=best_entry.shlokas_retrieved,
                conflict_resolved=False,
                history_summarised=False,
                cache_hit=True,
                circuit_open=True,
                latency_ms=(time.time() - t0) * 1000,
                token_count=len(_enc.encode(best_entry.response)),
            )
        raise HTTPException(status_code=503, detail="LLM unavailable.")

    token_count = len(_enc.encode(final_text))

    # 9. Judge evaluation — fire and forget
    async def _judge_and_update():
        try:
            score = await evaluate_response(message, final_text, shlokas)
            await update_q_value(emotion, strategy, score)
            async with aiosqlite.connect(DB_PATH) as db:
                await db.execute(
                    "INSERT INTO judge_scores (mean_score, created_at) VALUES (?, ?)",
                    (score, time.time()),
                )
                await db.commit()
        except Exception as e:
            logger.warning("Judge evaluation failed: %s", e)

    asyncio.create_task(_judge_and_update())

    # 10. Store in cache + DB
    entry = CacheEntry(
        query=message,
        response=final_text,
        strategy_used=strategy,
        shlokas_retrieved=shlokas,
        emotion=emotion,
    )
    semantic_cache.store(entry)

    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "INSERT INTO chat_turns (user_id, conv_id, role, content, strategy, emotion, tokens, created_at) "
            "VALUES (?, ?, 'user', ?, NULL, NULL, ?, ?)",
            (user_id, conversation_id, message, len(_enc.encode(message)), time.time()),
        )
        await db.execute(
            "INSERT INTO chat_turns (user_id, conv_id, role, content, strategy, emotion, tokens, created_at) "
            "VALUES (?, ?, 'assistant', ?, ?, ?, ?, ?)",
            (user_id, conversation_id, final_text, strategy, emotion, token_count, time.time()),
        )
        await db.commit()

    return ChatResponse(
        response=final_text,
        strategy_used=strategy,
        shlokas_retrieved=shlokas,
        conflict_resolved=conflict_resolved,
        history_summarised=history_summarised,
        cache_hit=False,
        circuit_open=False,
        latency_ms=(time.time() - t0) * 1000,
        token_count=token_count,
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    state = await circuit_breaker.get_current_state()
    return {
        "status": "ok",
        "cache_entries": semantic_cache.size,
        "circuit_state": state,
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    return await _run_pipeline(
        user_id=req.user_id,
        message=req.message,
        conversation_id=req.conversation_id or "default",
        temperature=req.temperature or 0.7,
    )


@app.get("/chat/stream")
async def chat_stream(
    user_id: str = Query(...),
    message: str = Query(...),
    conversation_id: str = Query("default"),
    temperature: float = Query(0.7),
):
    """
    SSE streaming endpoint.
    Emits:  data: {"token": "..."}   — one per chunk
            data: {"done": true, "metadata": {...}}  — at end
    Circuit breaker: if OPEN, streams a single chunk with the cache hit.
    """

    async def event_generator() -> AsyncGenerator[str, None]:
        t0 = time.time()

        # Safety check
        if await check_safety(message):
            yield f"data: {json.dumps({'token': SAFETY_MESSAGE})}\n\n"
            yield f"data: {json.dumps({'done': True, 'metadata': {'strategy_used': 'Safety', 'cache_hit': False, 'circuit_open': False, 'latency_ms': (time.time()-t0)*1000}})}\n\n"
            return

        # Cache check
        cached_entry, _ = semantic_cache.lookup(message, threshold=0.92)
        if cached_entry:
            yield f"data: {json.dumps({'token': cached_entry.response})}\n\n"
            yield f"data: {json.dumps({'done': True, 'metadata': {'strategy_used': cached_entry.strategy_used, 'shlokas_retrieved': cached_entry.shlokas_retrieved, 'cache_hit': True, 'circuit_open': False, 'latency_ms': (time.time()-t0)*1000}})}\n\n"
            return

        # Circuit breaker check
        cb_state = await circuit_breaker.get_current_state()
        if cb_state == "OPEN":
            best_entry, _ = semantic_cache.lookup_best(message)
            if best_entry:
                yield f"data: {json.dumps({'token': best_entry.response})}\n\n"
                yield f"data: {json.dumps({'done': True, 'metadata': {'strategy_used': best_entry.strategy_used, 'cache_hit': True, 'circuit_open': True, 'latency_ms': (time.time()-t0)*1000}})}\n\n"
            else:
                yield f"data: {json.dumps({'error': 'LLM unavailable and no cache exists.', 'code': 503})}\n\n"
            return

        # Build prompt (same as pipeline)
        history_text = await get_relevant_context(user_id, message)
        rag_result = await retrieve_shlokas(message, history_text)
        shlokas = rag_result.get("shlokas", [])
        emotion = rag_result.get("emotion", "neutral")
        conflict_resolved = rag_result.get("conflict_resolved", False)
        strategy = await select_strategy(emotion)

        shloka_text = "\n".join(
            f"[{s.get('chapter','?')}.{s.get('verse','?')}] {s.get('text','')}"
            for s in shlokas
        ) if shlokas else "No specific shlokas retrieved."

        system_prompt = (
            "You are a compassionate spiritual guide trained in the Bhagavad Gita. "
            f"Apply the strategy: {strategy}."
        )
        user_prompt = (
            f"User emotional state: {emotion}\n"
            f"Relevant shlokas:\n{shloka_text}\n\n"
            f"History:\n{history_text}\n\n"
            f"User: {message}\n\n"
            "Respond with warmth and wisdom. Keep under 200 words."
        )

        # Stream from Groq
        full_response = []
        try:
            async with circuit_breaker.guard():
                stream = await groq_client.chat.completions.create(
                    model=GROQ_MODEL,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    max_tokens=400,
                    stream=True,
                )
                async for chunk in stream:
                    delta = chunk.choices[0].delta.content
                    if delta:
                        full_response.append(delta)
                        yield f"data: {json.dumps({'token': delta})}\n\n"

        except CircuitOpenError:
            best_entry, _ = semantic_cache.lookup_best(message)
            if best_entry:
                yield f"data: {json.dumps({'token': best_entry.response})}\n\n"
                yield f"data: {json.dumps({'done': True, 'metadata': {'cache_hit': True, 'circuit_open': True, 'latency_ms': (time.time()-t0)*1000}})}\n\n"
            else:
                yield f"data: {json.dumps({'error': 'LLM unavailable.', 'code': 503})}\n\n"
            return
        except Exception as e:
            logger.error("Stream error: %s", e)
            yield f"data: {json.dumps({'error': str(e), 'code': 500})}\n\n"
            return

        final_text = "".join(full_response)
        latency_ms = (time.time() - t0) * 1000

        # Persist to cache + DB after stream closes
        entry = CacheEntry(
            query=message,
            response=final_text,
            strategy_used=strategy,
            shlokas_retrieved=shlokas,
            emotion=emotion,
        )
        semantic_cache.store(entry)

        async with aiosqlite.connect(DB_PATH) as db:
            await db.execute(
                "INSERT INTO chat_turns (user_id, conv_id, role, content, strategy, emotion, tokens, created_at) "
                "VALUES (?, ?, 'assistant', ?, ?, ?, ?, ?)",
                (user_id, conversation_id, final_text, strategy, emotion,
                 len(_enc.encode(final_text)), time.time()),
            )
            await db.commit()

        yield f"data: {json.dumps({'done': True, 'metadata': {'strategy_used': strategy, 'shlokas_retrieved': shlokas, 'conflict_resolved': conflict_resolved, 'history_summarised': bool(history_text), 'cache_hit': False, 'circuit_open': False, 'latency_ms': latency_ms}})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")