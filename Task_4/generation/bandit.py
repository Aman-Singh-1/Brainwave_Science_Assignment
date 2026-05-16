"""
generation/bandit.py

Epsilon-greedy contextual bandit for ExTES strategy selection.
State space: 7 emotion labels from distilroberta classifier.
Action space: 5 ExTES strategies.
Q-values stored in SQLite (bandit_state table).
"""

import os
import random
import asyncio
import aiosqlite
from dotenv import load_dotenv
#lodaing the environment variables from .env file 
load_dotenv()
DB_PATH = os.getenv("DB_PATH", "app.db")
STRATEGIES = [
    "Emotional Validation",
    "Reflective Statements",
    "Provide Different Perspectives",
    "Reframe Negative Thoughts",
    "Stress Management"
]
EMOTIONS = [
    "anger",
    "disgust",
    "fear",
    "joy",
    "neutral",
    "sadness",
    "surprise",
]
# Constants for bandit algorithm
INITIAL_Q = 3.0
INITIAL_EPSILON = 0.3
EPSILON_DECAY = 0.01
DECAY_INTERVAL = 100 
#Create bandit_state table and seed Q-values
async def init_bandit_db():
    
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("""
            CREATE TABLE IF NOT EXISTS bandit_state (
                emotion TEXT NOT NULL,
                strategy TEXT NOT NULL,
                q_value REAL NOT NULL DEFAULT 3.0,
                interaction_count INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (emotion, strategy)
            )
        """)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS bandit_meta (
                key TEXT PRIMARY KEY,
                value REAL NOT NULL
            )
        """)
# Seed initial Q-values and epsilon if not present for first run
        for emotion in EMOTIONS:
            for strategy in STRATEGIES:
                await db.execute("""
                    INSERT OR IGNORE INTO bandit_state (emotion, strategy, q_value, interaction_count)
                    VALUES (?, ?, ?, 0)
                """, (emotion, strategy, INITIAL_Q))
# Seed epsilon and total interaction count
        await db.execute("""
            INSERT OR IGNORE INTO bandit_meta (key, value) VALUES ('epsilon', ?)
        """, (INITIAL_EPSILON,))
        await db.execute("""
            INSERT OR IGNORE INTO bandit_meta (key, value) VALUES ('total_interactions', 0)
        """)
        await db.commit()

async def _get_epsilon(db: aiosqlite.Connection) -> float:
    async with db.execute("SELECT value FROM bandit_meta WHERE key = 'epsilon'") as cur:
        row = await cur.fetchone()
    return row[0] if row else INITIAL_EPSILON

async def _get_total_interactions(db: aiosqlite.Connection) -> int:
    async with db.execute("SELECT value FROM bandit_meta WHERE key = 'total_interactions'") as cur:
        row = await cur.fetchone()
    return int(row[0]) if row else 0

#Reduce exploration over time
async def _decay_epsilon_if_needed(db: aiosqlite.Connection, total: int):
    if total > 0 and total % DECAY_INTERVAL == 0:
        current_eps = await _get_epsilon(db)
        new_eps = max(0.0, current_eps - EPSILON_DECAY)
        await db.execute(
            "UPDATE bandit_meta SET value = ? WHERE key = 'epsilon'", (new_eps,)
        )
# Epsilon-greedy strategy selection
async def select_strategy(emotion: str) -> tuple[str, float]:
    emotion = emotion.lower() if emotion.lower() in EMOTIONS else "neutral"

    async with aiosqlite.connect(DB_PATH) as db:
        epsilon = await _get_epsilon(db)
        total = await _get_total_interactions(db)

        # Increment total interactions
        new_total = total + 1
        await db.execute(
            "UPDATE bandit_meta SET value = ? WHERE key = 'total_interactions'", (new_total,)
        )
        await _decay_epsilon_if_needed(db, new_total)
        await db.commit()

        if random.random() < epsilon:
            # Explore: random strategy
            strategy = random.choice(STRATEGIES)
        else:
            # Exploit: best known strategy for this emotion
            async with db.execute("""
                SELECT strategy, q_value FROM bandit_state
                WHERE emotion = ?
                ORDER BY q_value DESC
                LIMIT 1
            """, (emotion,)) as cur:
                row = await cur.fetchone()
            strategy = row[0] if row else random.choice(STRATEGIES)

    return strategy, epsilon
# Update Q-value for (emotion, strategy) using incremental mean update
async def update_q_value(emotion: str, strategy: str, reward: float):

    emotion = emotion.lower() if emotion.lower() in EMOTIONS else "neutral"
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy}")

    async with aiosqlite.connect(DB_PATH) as db:
        async with db.execute("""
            SELECT q_value, interaction_count FROM bandit_state
            WHERE emotion = ? AND strategy = ?
        """, (emotion, strategy)) as cur:
            row = await cur.fetchone()

        if row is None:
            await db.execute("""
                INSERT INTO bandit_state (emotion, strategy, q_value, interaction_count)
                VALUES (?, ?, ?, 1)
            """, (emotion, strategy, reward))
        else:
            q, n = row[0], row[1]
            n_new = n + 1
            q_new = q + (1.0 / n_new) * (reward - q)
            await db.execute("""
                UPDATE bandit_state
                SET q_value = ?, interaction_count = ?
                WHERE emotion = ? AND strategy = ?
            """, (q_new, n_new, emotion, strategy))

        await db.commit()
#get full Q-table as nested dict
async def get_q_table() -> dict:
    async with aiosqlite.connect(DB_PATH) as db:
        async with db.execute(
            "SELECT emotion, strategy, q_value, interaction_count FROM bandit_state"
        ) as cur:
            rows = await cur.fetchall()
    table = {}
    for emotion, strategy, q, count in rows:
        table.setdefault(emotion, {})[strategy] = {"q_value": round(q, 4), "count": count}
    return table