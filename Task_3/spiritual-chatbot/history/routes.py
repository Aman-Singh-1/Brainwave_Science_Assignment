"""
Routes for managing conversation history and turns.
Nothing fancy here — just CRUD + the context retrieval endpoint.
"""

from fastapi import APIRouter, Header, HTTPException, Depends
from pydantic import BaseModel
from typing import Optional
import sqlite3

from db import get_conn, ensure_user, init_db
from graph import add_turn, get_relevant_context, get_latest_turn_id
from middleware import record_safety_trigger

router = APIRouter(prefix="/history", tags=["history"])


# run db init once when the module loads
# in prod you'd do this in app startup event, but this works too
init_db()


# ---- request/response models ----

class AddTurnRequest(BaseModel):
    conversation_id: str
    speaker: str          # 'user' or 'assistant'
    content: str
    strategy_used: Optional[str] = None


class AddTurnResponse(BaseModel):
    turn_id: str
    detected_emotion: str
    emotional_intensity: int


class ContextRequest(BaseModel):
    conversation_id: str
    current_query: str
    token_budget: int = 1200


class ContextResponse(BaseModel):
    context: str
    conversation_id: str


class SafetyTriggerRequest(BaseModel):
    conversation_id: str
    reason: Optional[str] = None


# ---- dependency: get user_id from header ----

def get_user_id(x_user_id: str = Header(...)) -> str:
    # Header(...) means it's required — FastAPI will 422 if missing
    return x_user_id


# ---- routes ----

@router.post("/turn", response_model=AddTurnResponse)
def post_turn(body: AddTurnRequest, user_id: str = Depends(get_user_id)):
    """
    Add a new turn to the conversation graph.
    Handles emotion detection, embedding, and edge creation automatically.
    """
    conn = get_conn()
    try:
        ensure_user(conn, user_id)

        # figure out the parent — it's the current latest turn in this convo
        parent_id = get_latest_turn_id(conn, body.conversation_id)

        turn_id = add_turn(
            conn=conn,
            user_id=user_id,
            conversation_id=body.conversation_id,
            speaker=body.speaker,
            content=body.content,
            parent_turn_id=parent_id,
            strategy_used=body.strategy_used,
        )

        # read back what we just stored so we can return it
        row = conn.execute(
            "SELECT detected_emotion, emotional_intensity FROM turns WHERE turn_id = ?",
            (turn_id,)
        ).fetchone()

        return AddTurnResponse(
            turn_id=turn_id,
            detected_emotion=row["detected_emotion"],
            emotional_intensity=row["emotional_intensity"],
        )
    finally:
        conn.close()


@router.post("/context", response_model=ContextResponse)
def get_context(body: ContextRequest, user_id: str = Depends(get_user_id)):
    """
    Retrieve relevant conversation context within the token budget.
    This is what you feed into the LLM before asking it to respond.
    """
    conn = get_conn()
    try:
        context = get_relevant_context(
            conn=conn,
            user_id=user_id,
            conversation_id=body.conversation_id,
            current_query=body.current_query,
            token_budget=body.token_budget,
            llm_caller=None,  # wire up your LLM here if you want summarisation
        )

        return ContextResponse(
            context=context,
            conversation_id=body.conversation_id,
        )
    finally:
        conn.close()


@router.get("/turns/{conversation_id}")
def list_turns(conversation_id: str, user_id: str = Depends(get_user_id)):
    """
    Just list all turns in a conversation in order.
    Useful for debugging or building a chat UI.
    """
    conn = get_conn()
    try:
        rows = conn.execute("""
            SELECT
                t.turn_id,
                t.speaker,
                t.content,
                t.detected_emotion,
                t.emotional_intensity,
                t.strategy_used,
                t.timestamp,
                COALESCE(e.topic_shift, 0) as topic_shift
            FROM turns t
            LEFT JOIN turn_edges e ON e.child_turn_id = t.turn_id
            WHERE t.conversation_id = ?
              AND t.user_id = ?
            ORDER BY t.timestamp ASC
        """, (conversation_id, user_id)).fetchall()

        return {"turns": [dict(r) for r in rows]}
    finally:
        conn.close()


@router.post("/safety-trigger")
async def post_safety_trigger(
    body: SafetyTriggerRequest,
    user_id: str = Depends(get_user_id)
):
    """
    Call this when a message trips a safety filter.
    Gets logged and counted toward the 3-in-10-min flagging threshold.
    """
    await record_safety_trigger(user_id)
    return {"status": "logged", "reason": body.reason}


@router.get("/user-status")
def get_user_status(user_id: str = Depends(get_user_id)):
    """Check if a user is flagged. Handy for the frontend to show a warning."""
    conn = get_conn()
    try:
        row = conn.execute(
            "SELECT is_flagged, created_at FROM users WHERE user_id = ?",
            (user_id,)
        ).fetchone()

        if not row:
            return {"user_id": user_id, "is_flagged": False, "exists": False}

        return {
            "user_id": user_id,
            "is_flagged": bool(row["is_flagged"]),
            "created_at": row["created_at"],
            "exists": True,
        }
    finally:
        conn.close()
