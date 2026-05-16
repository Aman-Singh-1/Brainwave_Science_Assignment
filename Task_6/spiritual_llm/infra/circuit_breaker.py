# This file implements a 3-state circuit breaker (CLOSED, OPEN, HALF_OPEN) to control LLM calls based on failures and latency.
# If errors or slow responses exceed limits, it switches to OPEN and blocks LLM calls, later testing recovery in HALF_OPEN state.
# The state is saved in SQLite so even after restart the system remembers its last health status.
import time
import logging
import asyncio
from contextlib import asynccontextmanager
from typing import Optional

import aiosqlite

logger = logging.getLogger(__name__)

DB_PATH = "spiritual_llm.db"

# Thresholds
# consecutive errors before OPEN
ERROR_THRESHOLD = 3 
# consecutive slow calls before OPEN      
SLOW_THRESHOLD = 2  
# seconds — what counts as "slow"      
SLOW_LATENCY_S = 4.0 
# seconds in OPEN before moving to HALF_OPEN     
OPEN_TIMEOUT_S = 30       

STATES = {"CLOSED", "OPEN", "HALF_OPEN"}

# Async circuit breaker. Wraps LLM calls via `async with circuit_breaker.guard()`.All state is read from / written to SQLite so multiple reads are consistent
# across restarts.
class CircuitBreaker:

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path

# DB helpers to get/set state and record successes/failures. Called by the guard context manager.

    async def init_db(self):
        """Create the circuit_breaker_state table if it doesn't exist."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                CREATE TABLE IF NOT EXISTS circuit_breaker_state (
                    id                  INTEGER PRIMARY KEY CHECK (id = 1),
                    state               TEXT    NOT NULL DEFAULT 'CLOSED',
                    consecutive_errors  INTEGER NOT NULL DEFAULT 0,
                    consecutive_slow    INTEGER NOT NULL DEFAULT 0,
                    open_since          REAL,
                    updated_at          REAL    NOT NULL
                )
            """)
# Ensure exactly one row exists to hold our state, using INSERT OR IGN
            await db.execute("""
                INSERT OR IGNORE INTO circuit_breaker_state
                    (id, state, consecutive_errors, consecutive_slow, open_since, updated_at)
                VALUES (1, 'CLOSED', 0, 0, NULL, ?)
            """, (time.time(),))
            await db.commit()

    async def _get_state(self, db: aiosqlite.Connection) -> dict:
        cursor = await db.execute(
            "SELECT state, consecutive_errors, consecutive_slow, open_since "
            "FROM circuit_breaker_state WHERE id = 1"
        )
        row = await cursor.fetchone()
        return {
            "state": row[0],
            "consecutive_errors": row[1],
            "consecutive_slow": row[2],
            "open_since": row[3],
        }

    async def _set_state(self, db: aiosqlite.Connection, **kwargs):
        kwargs["updated_at"] = time.time()
        sets = ", ".join(f"{k} = ?" for k in kwargs)
        values = list(kwargs.values())
        await db.execute(
            f"UPDATE circuit_breaker_state SET {sets} WHERE id = 1", values
        )
        await db.commit()

# State queries which Return the effective current state, applying the OPEN→HALF_OPEN timeout.

    async def get_current_state(self) -> str:
      
        async with aiosqlite.connect(self.db_path) as db:
            data = await self._get_state(db)
            state = data["state"]

            if state == "OPEN" and data["open_since"] is not None:
                elapsed = time.time() - data["open_since"]
                if elapsed >= OPEN_TIMEOUT_S:
                    logger.info(
                        "Circuit OPEN for %.1fs — transitioning to HALF_OPEN", elapsed
                    )
                    await self._set_state(db, state="HALF_OPEN")
                    return "HALF_OPEN"

            return state

# Guard context manager to wrap LLM calls. Checks state before call, records success/failure and latency after call, and transitions state accordingly.

    @asynccontextmanager
    async def guard(self):
       
        state = await self.get_current_state()

        if state == "OPEN":
            raise CircuitOpenError("Circuit breaker is OPEN — failing fast.")

        start = time.time()
        try:
            yield
            latency = time.time() - start
            await self._record_success(latency)
        except CircuitOpenError:
            raise
        except Exception as exc:
            latency = time.time() - start
            await self._record_failure(latency)
            raise
# Success / failure recording methods which update the state in the DB based on thresholds

    async def _record_success(self, latency: float):
        async with aiosqlite.connect(self.db_path) as db:
            data = await self._get_state(db)
            state = data["state"]
            is_slow = latency > SLOW_LATENCY_S

            if state == "HALF_OPEN":
                logger.info("Probe call succeeded — circuit → CLOSED")
                await self._set_state(
                    db,
                    state="CLOSED",
                    consecutive_errors=0,
                    consecutive_slow=0,
                    open_since=None,
                )
            elif is_slow:
                new_slow = data["consecutive_slow"] + 1
                logger.warning("Slow LLM call (%.2fs). Consecutive slow: %d", latency, new_slow)
                if new_slow >= SLOW_THRESHOLD:
                    logger.error("Slow threshold hit — circuit → OPEN")
                    await self._set_state(
                        db,
                        state="OPEN",
                        consecutive_slow=new_slow,
                        consecutive_errors=0,
                        open_since=time.time(),
                    )
                else:
                    await self._set_state(db, consecutive_slow=new_slow, consecutive_errors=0)
            else:
# Fast success — reset counters but stay in the current state
                await self._set_state(db, consecutive_errors=0, consecutive_slow=0)

    async def _record_failure(self, latency: float):
        async with aiosqlite.connect(self.db_path) as db:
            data = await self._get_state(db)
            state = data["state"]
            new_errors = data["consecutive_errors"] + 1
            logger.error("LLM call failed. Consecutive errors: %d", new_errors)

            if state == "HALF_OPEN":
                logger.error("Probe call failed — circuit → OPEN (reset timer)")
                await self._set_state(
                    db,
                    state="OPEN",
                    consecutive_errors=new_errors,
                    consecutive_slow=0,
                    open_since=time.time(),
                )
            elif new_errors >= ERROR_THRESHOLD:
                logger.error("Error threshold hit — circuit → OPEN")
                await self._set_state(
                    db,
                    state="OPEN",
                    consecutive_errors=new_errors,
                    consecutive_slow=0,
                    open_since=time.time(),
                )
            else:
                await self._set_state(db, consecutive_errors=new_errors)

# Raised when a call is attempted while the circuit is OPEN
class CircuitOpenError(Exception):
   
    pass


# Singleton used by main.py so it use globally
circuit_breaker = CircuitBreaker()