# Shloka RAG — Bhagavad Gita Retrieval System


## How to Run

### 1. Install dependencies

```bash
pip install faiss-cpu sentence-transformers groq tiktoken pydantic python-dotenv numpy
```

### 2. Create a `.env` file in  project root

```env
GROQ_API_KEY=your_groq_api_key_here
DATASET_PATH=/path/to/top25_shlokas.json
```

### 3. Run the smoke test

```bash
python -m rag.shloka_rag
```

### 4. run  code

```python
import asyncio
from rag.shloka_rag import retrieve_shlokas

async def main():
    result = await retrieve_shlokas("I am angry and confused about what to do")
    for shloka in result.top_shlokas:
        print(shloka.chapter_verse, shloka.translation[:100])

asyncio.run(main())
```

---

## Dataset 

A JSON file — list of objects, each with these fields:

```json
[
  {
    "Shloak No": "Ch 2 - Text 47",
    "Translation": "You have a right to perform your prescribed duties...",
    "Purport": "This verse explains the concept of nishkama karma...",
    "emotion": "duty"
  }
]
```

---

## Architecture

```
User Query
    │
    ▼

│  Stage 1 — HyDE                 │
│  LLM rewrites query in          │
│  Gita-style language            │

               │ hypothetical shloka text
               ▼

│  Bi-Encoder + FAISS             │
│  Embed HyDE text → search       │
│  index → top 6 candidates       │

               │ 6 candidates
               ▼

│  Stage 2 — Cross-Encoder        │
│  Score each (query, shloka)     │
│  pair → re-rank → top 3         │

               │ top 3 shlokas
               ▼

│  Stage 3 — Conflict Detection   │
│  Are rank-1 and rank-2          │
│  close in score but             │
│  semantically different?        │

          YES  │  NO
               ▼

│  Stage 4 — Conflict Resolution  │  ← only runs if conflict detected
│  LLM picks the better shloka   │
│  and explains why               │
└─────────────────────────────────┘
               │
               ▼
        RetrievalResult
```

---

## Code Components 

### `Shloka` (Pydantic model)
Represents one Bhagavad Gita shloka. Stores its text, emotion tag, position in the FAISS index, and scores assigned during retrieval.

### `ConflictResolution` (Pydantic model)
The structured output from the conflict-resolution LLM call. Contains what the two shlokas disagree on, which one is recommended, and a one-sentence reason why. Always validated — never a raw string.

### `RetrievalResult` (Pydantic model)
The final return value of the whole pipeline. Bundles together the query, the HyDE text, the top shlokas, whether a conflict was detected, and the resolution (if any).

### `_load_dataset()`
Reads the JSON file, creates `Shloka` objects, embeds all shloka texts using the bi-encoder, L2-normalises them, and loads them into a FAISS index. Runs once at import time — not on every request.

### `generate_hypothetical_shloka()` — Stage 1
Calls the Groq LLM to rewrite the user's query as if it were a Gita translation. This is the HyDE step. The generated text uses words like "dharma", "karma", "detachment" — vocabulary that lives close to real shlokas in embedding space.

### `_hyde_faiss_search()` — Stage 1 continued
Embeds the HyDE text and runs a nearest-neighbour search in the FAISS index to get the top 6 most similar shlokas. Fast — everything is precomputed.

### `_cross_encoder_rerank()` — Stage 2
Takes the original user query (not the HyDE text) and runs it against all 6 candidates through a cross-encoder model. The cross-encoder reads both texts together, giving much more accurate relevance scores. Returns the top 3.

### `detect_conflict()` — Stage 3
Checks two things: are the top-2 shlokas scored almost equally by the cross-encoder? And are they semantically different from each other (low cosine similarity)? Both must be true to flag a conflict. This catches situations where two shlokas are equally relevant but give opposing advice.

### `resolve_conflict()` — Stage 4
When a conflict is flagged, this calls the LLM a second time. The LLM reads both shlokas and the user's query, then outputs a JSON object saying which shloka fits better and why. The JSON is parsed and validated into a `ConflictResolution` model. If parsing fails, returns `None` safely.

### `retrieve_shlokas()` — Main entry point
Orchestrates all four stages in order. Call this with a user query (and optional conversation history) to get a `RetrievalResult`.

### `count_tokens()`
Counts tokens using `tiktoken` (the same tokeniser OpenAI uses). Used for logging how large prompts are. Never does a whitespace split like `len(text.split())`.



## Sample Output

Input query:
```
SMOKE TEST QUERY: I feel confused and overwhelmed — everyone keeps giving me different advice
```

```


HyDE text (74 tokens):
  When the mind is bewildered by conflicting paths and the intelligence cannot
  discriminate, one must surrender to the Supreme Lord and seek decisive
  guidance. The steady mind, freed from false ego and sense gratification,
  alone perceives the one true dharma amid many apparent contradictions...

Top-3 shlokas:

  [1] Ch 3- Text 2 | emotion=Confusion | HyDE=0.8234 | CE=5.1120
       My intelligence is bewildered by Your equivocal instructions. Therefore,
       please tell me decisively what is most beneficial for me...

  [2] Ch 12- Text 13 | emotion=Practicing Forgiveness | HyDE=0.6891 | CE=5.0740
       One who is not envious but who is a kind friend to all living entities,
       who does not think himself a proprietor, who is free from false ego...

  [3] Ch 12- Text 13 | emotion=Dealing with Envy | HyDE=0.6102 | CE=3.2210
       One who is not envious but who is a kind friend to all living entities,
       who does not think himself a proprietor, who is free from false ego...

Conflict detected : True

  Tension      : Shloka A (Ch 3- Text 2) validates the bewildered mind and
                 calls for decisive external clarity, while Shloka B (Ch 12-
                 Text 13) prescribes inner equanimity and self-sufficiency
                 as the path through confusion — these are opposing strategies.

  Recommended  : Ch 3- Text 2 (rank 1)

  Justification: The user is actively seeking direction right now, so Arjuna's
                 verse — which mirrors that exact state of bewilderment and
                 asks for decisive guidance — is the more immediate and
                 contextually honest response.


```

---



## Notes

- The FAISS index and all embeddings are built once when the module loads. Subsequent queries are fast.
- All LLM calls are async — safe to use inside FastAPI or any async framework.
- If the Groq LLM returns malformed JSON during conflict resolution, the pipeline returns `None` for that field instead of crashing.
- Token counts in logs use `tiktoken`, not word counts.
