"""
Conversation graph — stores turns as nodes, edges track continuity + topic shifts.

--- KNOWLEDGE CHECK 3 (read this before touching the retrieval logic) ---

(a) Two scenarios where graph + emotion-priority beats a flat rolling window
    for a SPIRITUAL SUPPORT chatbot:

    Scenario 1 — Grief spike buried in casual chat
    A user starts with small talk ("how was your day"), chats for 20 turns,
    then briefly mentions losing a parent two months ago (high intensity,
    anger/sadness), then goes back to lighter topics for another 15 turns.
    A flat window of N=10 would completely miss that grief node — it's
    scrolled off. The graph traversal, because it scores by emotional_intensity,
    will pull that high-intensity node back into context even if it's 30 turns
    ago. The assistant can then acknowledge the loss instead of responding
    as if everything is fine.

    Scenario 2 — Topic pivot mid-session (faith crisis → practical coping)
    The user starts discussing a faith crisis (high emotion, fear/confusion),
    then abruptly shifts to asking about breathing exercises (topic_shift=True
    edge). A flat window sees only the last N turns, which are all breathing
    stuff, and loses the *why* — the faith crisis driving the anxiety. The
    graph keeps the topic_shift edge flagged, so retrieval resurfaces the
    crisis context and the assistant knows to frame the breathing exercise
    as spiritual grounding, not just generic stress relief.

(b) tiktoken cl100k_base vs LLaMA-3 tokenizer mismatch

    The practical risk: cl100k_base (GPT-4 tokenizer) and LLaMA-3's tokenizer
    split text differently — same sentence can produce a different number of
    tokens. cl100k_base tends to produce *fewer* tokens for English text than
    LLaMA-3's BPE. So if we budget 1200 tokens via tiktoken but LLaMA-3 sees
    the same text as 1500 tokens, we'll silently overflow the model's context
    window — or in practice, the last few turns get cut off by the model
    itself without any warning. We think we're under budget but we're not.

    How to fix in production:
    Option 1 (best): Use the actual LLaMA-3 tokenizer from HuggingFace
    (meta-llama/Meta-Llama-3-8B) via AutoTokenizer.from_pretrained(), call
    tokenizer.encode() for exact counts. Keep tiktoken only if you switch
    back to an OpenAI model.
    Option 2 (pragmatic shortcut): Apply a fudge factor — multiply tiktoken
    count by ~1.15 to approximate LLaMA-3 tokenization. Set a "soft ceiling"
    at ~1040 tokens (1200 / 1.15) so the actual payload stays under 1200
    LLaMA-3 tokens with high probability. Less accurate but zero added
    dependency.
    Option 3: Abstract token counting behind a TokenCounter interface, inject
    the right impl at startup based on which backend is configured.

(c) Calibrating the cosine similarity threshold empirically

    Don't just pick 0.5 because it sounds like the middle. Here's how to
    actually find a good number:

    Step 1 — Collect labeled pairs. Take ~200 real conversation turn pairs
    from your chatbot logs. Have humans annotate each pair: "same topic" or
    "topic shifted". 50/50 balance if possible.

    Step 2 — Compute cosine similarity for every pair using the same
    embedding model (all-MiniLM-L6-v2 or whatever you use here).

    Step 3 — Sweep thresholds from 0.3 to 0.8 in steps of 0.05. For each
    threshold, compute precision and recall of topic-shift detection against
    the human labels. Plot the PR curve.

    Step 4 — Pick the threshold that maximises F1, or, if false positives are
    more harmful (splitting a continuous conversation), optimise for precision.
    For a spiritual chatbot, missing a real topic shift is probably worse than
    a false alarm, so lean toward higher recall (lower threshold).

    Step 5 — Re-run every few months as conversation style drifts. If users
    start writing shorter messages, embeddings get noisier and you might need
    to lower the threshold.

    Quick sanity check: also look at the distribution of similarities across
    your dataset — if 90% of pairs score >0.7, your embedding model might
    not be a good fit for topic-shift detection and you need a different model.
"""

import uuid
import sqlite3
import numpy as np
from datetime import datetime
from typing import Optional
import pickle

# lazy-load these so startup doesn't take forever if they aren't needed yet
_emotion_pipeline = None
_embedding_model = None
_tokenizer = None  # tiktoken


def _get_emotion_pipeline():
    global _emotion_pipeline
    if _emotion_pipeline is None:
        from transformers import pipeline
        print("Loading emotion model... (first time, takes a sec)")
        _emotion_pipeline = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=None,  # get all scores, not just top 1
            device=-1  # CPU only, no GPU assumed
        )
    return _emotion_pipeline


def _get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer
        print("Loading embedding model...")
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedding_model


def _get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        import tiktoken
        # NOTE: see knowledge check (b) — this is cl100k_base, not LLaMA-3
        _tokenizer = tiktoken.get_encoding("cl100k_base")
    return _tokenizer


# ---- emotion helpers ----

def classify_emotion(text: str) -> tuple[str, int]:
    """Returns (emotion_label, intensity_1_to_5)."""
    pipe = _get_emotion_pipeline()
    results = pipe(text[:512])[0]  # truncate so it doesn't hang on huge inputs

    # results is a list of {label, score} dicts sorted by score desc
    top = max(results, key=lambda x: x["score"])
    label = top["label"]
    confidence = top["score"]

    # map confidence to 1-5 scale — rough but good enough
    # 0.0-0.2 -> 1, 0.2-0.4 -> 2, ..., 0.8-1.0 -> 5
    intensity = min(5, max(1, int(confidence * 5) + 1))
    return label, intensity


# ---- embedding helpers ----

def embed_text(text: str) -> np.ndarray:
    model = _get_embedding_model()
    vec = model.encode(text, normalize_embeddings=True)
    return vec.astype(np.float32)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    # both already normalized so dot product == cosine sim
    return float(np.dot(a, b))


def serialize_embedding(vec: np.ndarray) -> bytes:
    return pickle.dumps(vec)


def deserialize_embedding(blob: bytes) -> np.ndarray:
    return pickle.loads(blob)


# ---- topic shift ----

def detect_topic_shift(turn_a_embedding: np.ndarray, turn_b_embedding: np.ndarray) -> bool:
    """Returns True if the two turns are probably about different things."""
    sim = cosine_sim(turn_a_embedding, turn_b_embedding)
    return sim < 0.5  # see knowledge check (c) for how to calibrate this


# ---- token counting ----

def count_tokens(text: str) -> int:
    enc = _get_tokenizer()
    return len(enc.encode(text))


# ---- core graph operations ----

def add_turn(
    conn: sqlite3.Connection,
    user_id: str,
    conversation_id: str,
    speaker: str,
    content: str,
    parent_turn_id: Optional[str] = None,
    strategy_used: Optional[str] = None,
) -> str:
    """
    Adds a new turn node. Runs emotion classification and embeds the text.
    Returns the new turn_id.
    """
    turn_id = str(uuid.uuid4())
    emotion, intensity = classify_emotion(content)
    embedding = embed_text(content)
    emb_blob = serialize_embedding(embedding)

    conn.execute("""
        INSERT INTO turns
            (turn_id, user_id, conversation_id, parent_turn_id,
             speaker, content, detected_emotion, emotional_intensity,
             strategy_used, embedding, timestamp)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        turn_id, user_id, conversation_id, parent_turn_id,
        speaker, content, emotion, intensity,
        strategy_used, emb_blob, datetime.utcnow().isoformat()
    ))

    # if there's a parent, create the edge and check for topic shift
    if parent_turn_id:
        parent_row = conn.execute(
            "SELECT embedding FROM turns WHERE turn_id = ?",
            (parent_turn_id,)
        ).fetchone()

        topic_shift = 0
        if parent_row and parent_row["embedding"]:
            parent_emb = deserialize_embedding(parent_row["embedding"])
            topic_shift = 1 if detect_topic_shift(parent_emb, embedding) else 0

        conn.execute("""
            INSERT OR IGNORE INTO turn_edges (parent_turn_id, child_turn_id, topic_shift)
            VALUES (?, ?, ?)
        """, (parent_turn_id, turn_id, topic_shift))

    conn.commit()
    return turn_id


def get_latest_turn_id(conn: sqlite3.Connection, conversation_id: str) -> Optional[str]:
    """Get the most recent turn in a conversation."""
    row = conn.execute("""
        SELECT turn_id FROM turns
        WHERE conversation_id = ?
        ORDER BY timestamp DESC
        LIMIT 1
    """, (conversation_id,)).fetchone()
    return row["turn_id"] if row else None


def get_relevant_context(
    conn: sqlite3.Connection,
    user_id: str,
    conversation_id: str,
    current_query: str,
    token_budget: int = 1200,
    llm_caller=None,  # pass in a function(prompt) -> str if you want summarisation
) -> str:
    """
    Walks the conversation graph backwards from the latest turn.
    Prioritises high emotional intensity and topic-shift edges.
    Stops when we'd exceed token_budget.
    If high-intensity turns got cut off, calls llm_caller to compress them.
    Returns a single string ready to prepend to a prompt.
    """
    latest_id = get_latest_turn_id(conn, conversation_id)
    if not latest_id:
        return ""  # nothing in this conversation yet

    # --- 1. gather all turns for this conversation with edge info ---
    rows = conn.execute("""
        SELECT
            t.turn_id,
            t.parent_turn_id,
            t.speaker,
            t.content,
            t.detected_emotion,
            t.emotional_intensity,
            t.timestamp,
            COALESCE(e.topic_shift, 0) as topic_shift
        FROM turns t
        LEFT JOIN turn_edges e ON e.child_turn_id = t.turn_id
        WHERE t.conversation_id = ?
        ORDER BY t.timestamp DESC
    """, (conversation_id,)).fetchall()

    if not rows:
        return ""

    # --- 2. score each turn so we know priority ---
    # topic_shift=True bumps score because those are pivots in the conversation
    # high emotional intensity also bumps score
    def priority_score(row):
        score = row["emotional_intensity"]  # 1-5
        if row["topic_shift"]:
            score += 2  # topic pivots are important context
        return score

    # sort by priority descending — we'll add highest priority first
    sorted_rows = sorted(rows, key=priority_score, reverse=True)

    included = []
    dropped_high_intensity = []
    used_tokens = 0

    for row in sorted_rows:
        text = f"{row['speaker'].upper()}: {row['content']}"
        tokens = count_tokens(text)

        if used_tokens + tokens <= token_budget:
            included.append((row["timestamp"], row["speaker"], row["content"]))
            used_tokens += tokens
        else:
            # didn't fit — track if it was high intensity so we can summarise
            if row["emotional_intensity"] >= 4:
                dropped_high_intensity.append(row)

    # sort included turns chronologically so they read in order
    included.sort(key=lambda x: x[0])

    # --- 3. summarise dropped high-intensity turns if we have a way to do that ---
    summary_prefix = ""
    if dropped_high_intensity and llm_caller is not None:
        dropped_texts = "\n".join(
            f"{r['speaker']}: {r['content']}" for r in dropped_high_intensity
        )
        prompt = (
            "Summarise the following conversation excerpts in 2-3 sentences. "
            "Focus on emotional themes and key topics. Keep it brief.\n\n"
            f"{dropped_texts}"
        )
        try:
            summary = llm_caller(prompt)
            summary_prefix = f"[Earlier context summary: {summary}]\n\n"
        except Exception as e:
            # if the LLM call fails, just skip the summary — don't crash
            print(f"Warning: summarisation failed: {e}")

    # --- 4. build the final context string ---
    context_lines = [
        f"{speaker.upper()}: {content}"
        for _, speaker, content in included
    ]
    context = "\n".join(context_lines)

    return summary_prefix + context
