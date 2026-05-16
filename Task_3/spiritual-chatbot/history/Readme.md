# Spiritual Support Chatbot — History API



## Setup (first time only)

```bash
# 1. create virtual environment
python -m venv venv

# 2. activate it
source venv/bin/activate        # Mac / Linux
venv\Scripts\activate           # Windows

# 3. install packages
pip install fastapi uvicorn transformers sentence-transformers tiktoken torch

# 4. run
uvicorn main:app --reload --port 8001
```

> First request make HuggingFace downloads the emotion model once and caches it.



## API endpoints Quick test with curl

```bash
# add a user message
curl -X POST http://localhost:8001/history/turn \
  -H "Content-Type: application/json" \
  -H "X-User-Id: user123" \
  -d '{"conversation_id": "conv-1", "speaker": "user", "content": "I feel completely lost and hopeless"}'

output:
{
  "turn_id": "a3f2c1d4-7b8e-4e2a-9c1f-d3e4b5a6c7d8",
  "detected_emotion": "sadness",
  "emotional_intensity": 4
}

# add assistant reply
curl -X POST http://localhost:8001/history/turn \
  -H "Content-Type: application/json" \
  -H "X-User-Id: user123" \
  -d '{"conversation_id": "conv-1", "speaker": "assistant", "content": "I hear you. That sounds really hard."}'

output:
{
  "turn_id": "b9e1f2a3-4c5d-6e7f-8a9b-c0d1e2f3a4b5",
  "detected_emotion": "neutral",
  "emotional_intensity": 2
}

curl -X POST http://localhost:8001/history/turn \
  -H "Content-Type: application/json" \
  -H "X-User-Id: user123" \
  -d '{"conversation_id": "conv-1", "speaker": "user", "content": "Can you teach me a breathing exercise?"}'

output:
{
  "turn_id": "c7d8e9f0-1a2b-3c4d-5e6f-7a8b9c0d1e2f",
  "detected_emotion": "neutral",
  "emotional_intensity": 1
}



# get context to feed to your LLM
curl -X POST http://localhost:8001/history/context \
  -H "Content-Type: application/json" \
  -H "X-User-Id: user123" \
  -d '{"conversation_id": "conv-1", "current_query": "tell me more", "token_budget": 1200}'

output:
{
  "context": "USER: I feel completely lost and hopeless\nASSISTANT: I hear you. That sounds really hard.\nUSER: Can you teach me a breathing exercise?",
  "conversation_id": "conv-1"
}

# list all turns
curl http://localhost:8001/history/turns/conv-1 \
  -H "X-User-Id: user123"
```
output:
{
  "turns": [
    {
      "turn_id": "a3f2c1d4-7b8e-4e2a-9c1f-d3e4b5a6c7d8",
      "speaker": "user",
      "content": "I feel completely lost and hopeless",
      "detected_emotion": "sadness",
      "emotional_intensity": 4,
      "strategy_used": null,
      "timestamp": "2024-01-15T10:23:01",
      "topic_shift": 0
    },
    {
      "turn_id": "b9e1f2a3-4c5d-6e7f-8a9b-c0d1e2f3a4b5",
      "speaker": "assistant",
      "content": "I hear you. That sounds really hard.",
      "detected_emotion": "neutral",
      "emotional_intensity": 2,
      "strategy_used": "reflective_listening",
      "timestamp": "2024-01-15T10:23:15",
      "topic_shift": 0
    },
    {
      "turn_id": "c7d8e9f0-1a2b-3c4d-5e6f-7a8b9c0d1e2f",
      "speaker": "user",
      "content": "Can you teach me a breathing exercise?",
      "detected_emotion": "neutral",
      "emotional_intensity": 1,
      "strategy_used": null,
      "timestamp": "2024-01-15T10:23:44",
      "topic_shift": 1
    }
  ]
}
---

## Working 

### Conversation graph
Each message is a **node** in a directed graph stored in SQLite.  
Each node stores: content, speaker, emotion, intensity (1–5), strategy used, timestamp.  
Edges between nodes track whether a **topic shift** happened (cosine similarity < 0.5).

### Emotion detection
Uses `j-hartmann/emotion-english-distilroberta-base` from HuggingFace, runs offline.  
Detects: anger, disgust, fear, joy, neutral, sadness, surprise.  
Intensity 1–5 is derived from the model's confidence score.

### Smart context retrieval
When we call a  `/history/context`, it:
1. Scores every past turn by `emotional_intensity + 2 if topic_shift`
2. Adds highest-scoring turns first until token budget is hit
3. If high-intensity turns got cut off, compresses them into a summary via LLM

### Architecture Diagram
    
            
                |   HTTP Request   |
                
                          |
                          v
          
          | Abuse Detection Middleware       |
          | - Rate limiting                  |
          | - Safety trigger tracking        |
          
                           |
                           v
                
                |  FastAPI Routes  |
                
                          |
                          v
          
          | Graph Logic                      |
          | - Emotion detection              |
          | - Embeddings                     |
          | - Context retrieval              |
          
                           |
         
          |                                 |
          v                                 v
     
|      SQLite DB       |      |     HuggingFace Models  |
| - turns              |      | - Emotion model         |
| - edges              |      | - Sentence embeddings   |
| - events             |      


### Rate limiting
- **5 requests/minute** per user → `429 Too Many Requests` with `Retry-After: 60`
- **3 safety triggers in 10 minutes** → user flagged → `403 Forbidden` on all future requests

---
