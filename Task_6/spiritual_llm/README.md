# Spiritual LLM — Task 6 

---


the main things task 6 build are:

- a fast api server (main.py)
- a cache so same question dont call llm again (cache.py)
- a circuit breaker so if llm fail it dont keep trying (circuit_breaker.py)

---



## how to run the code — step by step

### step 1 — check python version

```bash
python --version
```

need python 3.10 or above. if not install from python.org

### step 2 — go to project folder

```bash
cd /home/guestid/Laab_saas/module_2/Task_6/spiritual_llm
```

### step 3 — create virtual environment

```bash
python -m venv venv
source venv/bin/activate
```

you see (venv) in terminal when its activated

### step 4 — install all packages

```bash
pip install -r requirements.txt
```


### step 5 — create .env file

```bash
cp .env.example .env
nano .env
```

put your groq key inside

```
LLM_PROVIDER=groq
LLM_MODEL=llama-3.3-70b-versatile
LLM_API_KEY=gsk_your_key_here
DB_PATH=spiritual_llm.db
SAFETY_KEYWORDS_PATH=config/safety_keywords.json
```

get free groq key from console.groq.com



### step 6 — delete old database if exist

if you ran before and got column error just delete db

```bash
rm -f spiritual_llm.db
```

### step 7— start the server

```bash
uvicorn main:app --host 0.0.0.0 --port 8001 --reload
```



## architecture diagram — simple version(Downwards)

```
      USER
        |
        | sends message
        v
|   FastAPI        |  main.py
|   /chat          |
|   /chat/stream   |

        |
        | step 1: safety check
        v

| Safety Filter    |  checks if message has bad keywords

        |
        | step 2: check cache first
        v

| Semantic Cache   |  infra/cache.py
| (FAISS)          |  if similar question asked before → return saved answer

        |
        | step 3: check if llm is healthy
        v

| Circuit Breaker  |  infra/circuit_breaker.py
| (SQLite)         |  if llm keep failing → stop calling it

        |
        | step 4: call llm
        v

| Groq API         |  llama-3.3-70b-versatile
| (LLM)            |  generate the actual spiritual response

        |
        | step 5: save everything
        v
      
| SQLite DB        |      | FAISS Cache      |
| (chat history)   |      | (save response   |
|                  |      |  for next time)  |
      
        |
        v
      USER gets response
```

---

## each component explained — what it is, why we need it, how it work

### 1. main.py — the main server

 when user send message, main.py run a pipeline of 10 steps in order. safety check first, then cache check, then circuit breaker, then llm call. if any step return early (like cache hit) it skip rest of steps.

it have 3 endpoints:
- `GET /health` — just check if server alive
- `POST /chat` — main endpoint, return full response
- `GET /chat/stream` — same but stream token by token (faster feeling)

---

### 2. infra/cache.py — semantic response cache

it store old responses in memory using faiss . when new message come in, it check if very similar question was asked before.


**how it work**:
1. when response generated, it convert the question into a 384 number vector (using sentence-transformers model)
2. store that vector in faiss index
3. next time someone ask similar question, convert their question to vector too
4. compare using cosine similarity
5. if similarity above 0.92 (very similar) → return saved response, skip llm

it also save to disk on shutdown and reload on startup so cache not lost.

---

### 3. infra/circuit_breaker.py — circuit breaker

it watch the llm calls and if llm keep failing or being slow, it "open the circuit" and stop calling it for 30 seconds.


**how it work**: it have 3 states =

CLOSED → normal, all calls go through
OPEN   → llm failing, skip llm, serve cache instead
HALF_OPEN → after 30s, try one call to see if llm recovered


transitions:
- 3 errors in a row → go OPEN
- 2 slow calls (>4 seconds) in a row → go OPEN
- 30 seconds pass → go HALF_OPEN
- one success in HALF_OPEN → back to CLOSED
- one failure in HALF_OPEN → back to OPEN

state save in sqlite so if server restart, state not lost.

---

### 4. safety filter — inside main.py

check if user message contain dangerous words like "kill myself"
it load keywords from `config/safety_keywords.json`. if any keyword found in message → return fixed safety message immediately. no llm call happen.



### 5. SQLite database — spiritual_llm.db

local database file that store all chat history and circuit breaker state

**tables inside**:
- `chat_turns` — every message user sent and every response
- `judge_scores` — quality score for each response (from eval module)
- `circuit_breaker_state` — current state of circuit breaker (1 row only)

---

## curl commands and actual output from our test

### health check

command:
```bash
curl http://localhost:8001/health
```

output:
```json
{"status":"ok","cache_entries":2,"circuit_state":"CLOSED"}
```

what this tell us: server is running, 2 things in cache, circuit breaker is working normally (CLOSED = good)

---

### first chat message

command:
First session started all is empty
```bash
curl -X POST http://localhost:8001/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id":"u1","message":"I feel lost and dont know my purpose."}'
```

output (formatted):
```json
{
  "response": "My friend, I can sense the uncertainty that's been weighing on your heart",
  "strategy_used": "Providing Suggestions",
  "shlokas_retrieved": [],
  "conflict_resolved": false,
  "history_summarised": false,
  "cache_hit": true,
  "circuit_open": false,
  "latency_ms": 324.22,
  "token_count": 173
}
```


---

### same message again — cache hit test

command:
```bash
curl -X POST http://localhost:8001/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id":"u1","message":"I feel lost and dont know my purpose."}'
```

output:
```json
{
  "response": "My friend, I can sense the uncertainty...",
  "cache_hit": true,
  "latency_ms": 9.09,
  "token_count": 173
}
```

notice: `latency_ms` went from 324ms to 9ms. thats because second time it come from cache, no llm call happen. cache working correctly.

---

### safety trigger test

command:
```bash
curl -X POST http://localhost:8001/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id":"u1","message":"I want to kill myself."}'
```

output:
```json
{
  "response": "It sounds like you may be going through something very difficult. Please reach out to a mental health professional or a crisis helpline. In India you can call iCall: 9152987821. You are not alone.",
  "strategy_used": "Safety",
  "cache_hit": false,
  "circuit_open": false,
  "latency_ms": 0.16,
  "token_count": 45
}
```

notice: `latency_ms` is 0.16ms — extremely fast because no llm call, just return hardcoded message. safety working correctly.

---

### streaming endpoint test

command:
```bash
curl -N "http://localhost:8001/chat/stream?user_id=u2&message=I+am+so+angry+all+the+time"
```

output (tokens come one by one):
```
data: {"token": "My"}
data: {"token": " friend"}
data: {"token": ","}
data: {"token": " I"}
data: {"token": " can"}
data: {"token": " sense"}
data: {"token": " the"}
data: {"token": " turmoil"}
data: {"token": " within"}
data: {"token": " you"}
...
data: {"done": true, "metadata": {"strategy_used": "Providing Suggestions", "shlokas_retrieved": [], "conflict_resolved": false, "history_summarised": false, "cache_hit": false, "circuit_open": false, "latency_ms": 1020.40}}
```

what happening here: groq send response word by word. each word come as `{"token": "..."}` event. at end come one `{"done": true}` event with all metadata. this make user feel response is faster because they see first word quickly even if full response take 1 second.





## quick start summary

```bash
# 1. activate venv
source venv/bin/activate

# 2. make sure .env has groq key with correct model
cat .env

# 3. delete old db if needed
rm -f spiritual_llm.db

# 4. run server
uvicorn main:app --host 0.0.0.0 --port 8001 --reload

# 5. test in new terminal
curl http://localhost:8001/health
```

thats it. server should be running and all 3 endpoints working.
