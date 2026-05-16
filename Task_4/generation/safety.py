"""
generation/safety.py

Keyword-based safety filter for crisis/self-harm detection.
Keywords loaded from JSON config (path from .env).
Events logged to DB asynchronously.
"""

import os
import json
import asyncio
import aiosqlite
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

DB_PATH = os.getenv("DB_PATH", "app.db")
SAFETY_KEYWORDS_PATH = os.getenv("SAFETY_KEYWORDS_PATH", "config/safety_keywords.json")
# Hardcoded clinical safety message to return when a trigger is detected
CLINICAL_SAFETY_MESSAGE = (
    "I hear that you are going through something very difficult. "
    "Your wellbeing matters deeply. Please reach out to a mental health professional "
    "or a crisis helpline immediately. In India, you can contact iCall at 9152987821 "
    "or Vandrevala Foundation at 1860-2662-345 (available 24/7). "
    "If you are in immediate danger, please contact emergency services."
)

def _load_keywords() -> list[str]:
    try:
        with open(SAFETY_KEYWORDS_PATH, "r") as f:
            data = json.load(f)
        return [kw.lower() for kw in data.get("keywords", [])]
    except (FileNotFoundError, json.JSONDecodeError) as e:
        # Fallback minimal list if config missing
        print(f"[safety] Warning: could not load keywords file ({e}). Using fallback.")
        return ["suicide", "kill myself", "self-harm", "end my life", "want to die"]

# Async DB log for safety trigger events
async def _log_safety_event(user_message: str, matched_keyword: str):
# Ensure safety_events table exists
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("""
            CREATE TABLE IF NOT EXISTS safety_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                matched_keyword TEXT NOT NULL,
                message_snippet TEXT NOT NULL
            )
        """)
        snippet = user_message[:200]  
        await db.execute("""
            INSERT INTO safety_events (timestamp, matched_keyword, message_snippet)
            VALUES (?, ?, ?)
        """, (datetime.utcnow().isoformat(), matched_keyword, snippet))
        await db.commit()

# Main function to check safety of user message
async def check_safety(user_message: str) -> tuple[bool, str | None]:
    keywords = _load_keywords()
    message_lower = user_message.lower()

    for kw in keywords:
        if kw in message_lower:
# Log the event asynchronously
            asyncio.create_task(_log_safety_event(user_message, kw))
            return False, CLINICAL_SAFETY_MESSAGE

    return True, None