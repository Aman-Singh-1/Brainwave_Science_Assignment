"""
main.py — wire everything up here.
Run with: uvicorn main:app --reload
"""

from fastapi import FastAPI
from routes import router
from middleware import AbuseDetectionMiddleware
# from history import router, AbuseDetectionMiddleware
from db import init_db

app = FastAPI(title="Spiritual Support Chatbot API")

# abuse detection runs on every request before routes see it
app.add_middleware(AbuseDetectionMiddleware)

# all the history/conversation routes
app.include_router(router)

# set up db tables on startup
@app.on_event("startup")
def startup():
    init_db()


@app.get("/health")
def health():
    return {"status": "ok"}


# --- quick usage example (not an actual route, just docs) ---
#
# 1. Add a user turn:
#    POST /history/turn
#    Headers: X-User-Id: user123
#    Body: {"conversation_id": "conv-abc", "speaker": "user", "content": "I feel lost today"}
#
# 2. Add the assistant reply:
#    POST /history/turn
#    Headers: X-User-Id: user123
#    Body: {"conversation_id": "conv-abc", "speaker": "assistant",
#            "content": "I hear you. Want to tell me more?",
#            "strategy_used": "reflective_listening"}
#
# 3. Get context before generating next response:
#    POST /history/context
#    Headers: X-User-Id: user123
#    Body: {"conversation_id": "conv-abc",
#            "current_query": "I don't know what to believe anymore",
#            "token_budget": 1200}
#
# 4. If your safety filter fires:
#    POST /history/safety-trigger
#    Headers: X-User-Id: user123
#    Body: {"conversation_id": "conv-abc", "reason": "harmful content detected"}
