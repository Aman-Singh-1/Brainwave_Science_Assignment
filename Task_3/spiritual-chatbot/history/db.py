import sqlite3
import os


DB_PATH = os.path.join(os.path.dirname(__file__), "chat.db")

def get_conn():
    conn = sqlite3.connect(DB_PATH)
     # dict-like rows in db
    conn.row_factory = sqlite3.Row 
    # It Enable WAL(allows simultaneous reads + writes better) mode for better concurrent read/write performance
    #  so we don't get "database is locked" errors. 
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db():
    conn = get_conn()
    c = conn.cursor()

     # create users table
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            user_id   TEXT PRIMARY KEY,
            created_at TEXT DEFAULT (datetime('now')),
            is_flagged INTEGER DEFAULT 0
        )
    """)

    # each turn in a conversation is a node in our graph
    # parent_turn_id is NULL for the first message in a conversation
    c.execute("""
        CREATE TABLE IF NOT EXISTS turns (
            turn_id          TEXT PRIMARY KEY,
            user_id          TEXT NOT NULL,
            conversation_id  TEXT NOT NULL,
            parent_turn_id   TEXT,
            speaker          TEXT NOT NULL,  -- 'user' or 'assistant'
            content          TEXT NOT NULL,
            detected_emotion TEXT,
            emotional_intensity INTEGER DEFAULT 1,  -- 1-5 scale
            strategy_used    TEXT,
            embedding        BLOB,  -- storing as raw bytes (numpy array serialized)
            timestamp        TEXT DEFAULT (datetime('now')),
            FOREIGN KEY (user_id) REFERENCES users(user_id),
            FOREIGN KEY (parent_turn_id) REFERENCES turns(turn_id)
        )
    """)

    # edges between turns — also holds topic_shift flag
    c.execute("""
        CREATE TABLE IF NOT EXISTS turn_edges (
            parent_turn_id TEXT NOT NULL,
            child_turn_id  TEXT NOT NULL,
            topic_shift    INTEGER DEFAULT 0,  -- 1 if cosine sim < 0.5
            PRIMARY KEY (parent_turn_id, child_turn_id),
            FOREIGN KEY (parent_turn_id) REFERENCES turns(turn_id),
            FOREIGN KEY (child_turn_id)  REFERENCES turns(turn_id)
        )
    """)

    # rate limit stuff — written async from middleware
    c.execute("""
        CREATE TABLE IF NOT EXISTS rate_limit_events (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     TEXT NOT NULL,
            event_type  TEXT NOT NULL,  -- 'request' or 'safety_trigger'
            timestamp   TEXT DEFAULT (datetime('now'))
        )
    """)

    conn.commit()
    conn.close()
    print("DB ready at", DB_PATH)


# small helper so we don't forget to call init_db on startup
def ensure_user(conn, user_id: str):
    conn.execute(
        "INSERT OR IGNORE INTO users (user_id) VALUES (?)",
        (user_id,)
    )
    conn.commit()
