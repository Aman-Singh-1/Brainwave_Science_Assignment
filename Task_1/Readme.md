# Synthetic Dialogue Generator


## How to Run

**Step 1 — Install dependencies**

```bash
pip install groq python-dotenv
```

**Step 2 — Set your API key**

Create a `.env` file in the same folder as the script and add:

```
GROQ_API_KEY=your_key_here
```

**Step 3 — Run the script**

```bash
python generate.py
```

**Step 4 — Check the output**

Two files will be created inside a `data/` folder:

- `data/synthetic_dialogues.json` — all generated conversations
- `data/corpus_stats.json` — strategy usage stats


---

## Code Walkthrough

### 1. Setup and Config

```python
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
```

Loads the API key from the `.env` file and creates the Groq client used to call the LLM.

---

### 2. STRATEGIES from ExTES dataset 

```python
STRATEGIES = [
    "Emotional Validation",
    "Reflective Statements",
    "Provide Different Perspectives",
    "Reframe Negative Thoughts",
    "Stress Management"
]
```

### 3. QUOTA_LIMIT

```python
QUOTA_LIMIT = 0.35
```

No single strategy can be used more than 35% of the time across all conversations. This keeps the dataset balanced.

---

### 4. SCENARIOS

```python
SCENARIOS = {
    "Grief"
    "Anger",
    "Academic Stress",
    "Relationship Conflict",
    "Existential Uncertainty"
```

5 emotional scenarios, each with 4 seed messages. These are the opening lines the user says to start a conversation.

---

### 5. Strategy Tracking Variables

```python
strategy_counts = {s: 0 for s in STRATEGIES}
total_assistant_turns = 0
quota_violations = []
forced_turns = []
```

These track how many times each strategy has been used globally, and flag any cases where the quota was violated or a strategy had to be forced.

---

### 6. `get_distribution()`

Returns what percentage of total turns each strategy has been used. Returns 0 for all if no turns yet.

---

### 7. `is_over_quota(strategy)`

Returns `True` if a given strategy has been used 35% or more of the time. Used to avoid overusing one strategy.

---

### 8. `get_underrepresented()`

Returns the list of strategies sorted from least used to most used. Used when we need to steer the LLM toward underused strategies.

---

### 9. `build_normal_prompt()`

Builds the standard prompt for the counselor. It includes:
1-The conversation history 
2-Which strategy to use
3-Word count limits (40–80 words)
4-A rule to end with `[STRATEGY: StrategyName]`

---

### 10. `build_counter_prompt()`

A stricter version of the prompt used when strategies are getting imbalanced. It:
1-Shows the LLM the current strategy distribution
2-Flags overused strategies
3-Forces the LLM to pick from the top 3 underused strategies

---

### 11. `call_llm(prompt, temperature=0.7)`

Simple wrapper that sends a prompt to the Groq API and returns the text response. Uses `llama-3.3-70b-versatile` as the model.

---

### 12. `extract_strategy_from_response(text)`

Parses the `[STRATEGY]` tag from the LLM's output. Returns the strategy name and the clean response text. If no valid tag is found, returns `None`.

---

### 13. `passes_quality_filter(content, speaker, conversation_history)`

Basic checks on a generated turn:
1-Rejects responses under 30 words
2-Rejects if the same speaker appears twice in a row

---

### 14. `generate_assistant_turn()`

The main function for generating one counselor response. It:
1. Checks which strategies are still under quota
2. Picks one randomly from the available ones
3. Builds either a normal or counter prompt
4. Calls the LLM and validates the response
5. Retries up to 3 times if something fails
6. Updates global strategy counts on success

---

### 15. `generate_user_followup()`

Generates the user's next message after a counselor response. Uses the last 4 turns as context. The user is still struggling — the prompt makes sure nothing gets resolved too early.

---

### 16. `generate_conversation(scenario, seed_message, conv_id)`

Builds one full conversation:
1. Starts with the seed message as the user's first turn
2. Randomly picks 2 or 3 exchanges
3. Alternates between assistant and user turns
4. Returns the full conversation as a dict

---

### 17. `main()`

The entry point. Loops over every scenario and every seed message, generates a conversation for each, and saves everything to `data/`.

Also logs the strategy distribution after each conversation so you can watch the balance in real time.

---

## Output Format

Each conversation in `synthetic_dialogues.json` looks like this:

```json
{
  "id": 1,
  "scenario": "Grief",
  "turns": [
    { "speaker": "user", "content": "...", "word_count": 18 },
    { "speaker": "assistant", "content": "...", "strategy": "Emotional Validation", "word_count": 55 },
    { "speaker": "user", "content": "...", "word_count": 22 }
  ]
}
```

---

## Architecture Diagram

```
.env file
    |
    v
[load API key]
    |
    v
[main()] ──── loops over SCENARIOS and seed messages
    |
    v
[generate_conversation()]
    |
    ├── [user seed message]
    |                                                     
    ├── [generate_assistant_turn()]                       
    |       |                                             
    |       ├── check strategy quota                      
    |       ├── pick available strategy                   
    |       ├── build_normal_prompt()                     
    |       │       OR                                    
    |       ├── build_counter_prompt()                    
    |       ├── call_llm() ──> Groq API (LLaMA 70B)      
    |       ├── extract_strategy_from_response()          
    |       ├── passes_quality_filter()                   
    |       └── update strategy_counts                    
    |                                                     
    └── [generate_user_followup()]                        
            |                                             
            └── call_llm() ──> Groq API (LLaMA 70B)      
                                                        
    repeat for 2–3 exchanges
    |
    v
[save to data/synthetic_dialogues.json]
[save to data/corpus_stats.json]
```

---

## Known Limitations

**a. No semantic check on strategies**
The script cannot verify whether the counselor response actually follows the tagged strategy. For example, a response tagged as "Reframe Negative Thoughts" might actually just be validating emotions. There is also no filter for repetitive phrases like "You are not alone" or "Take a deep breath."

**b. Strategy balance can affect quality**
When one strategy hits the quota, the script forces the LLM to use a different one even if it does not fit the conversation. For example, if "Emotional Validation" is over quota during a grief conversation, the model may be forced to use "Reframe Negative Thoughts" instead, which can feel unnatural.

**c. Self-conditioning feedback loop**
Showing the LLM its own strategy distribution during generation can cause it to optimize for quota instead of picking strategies that fit the conversation naturally. This can create slightly artificial-feeling responses.

**Possible fixes:**
- Use a separate LLM call just to pick the strategy, then another to write the response
- Add a classifier model to check if the response matches the intended strategy
- Use a different model for strategy selection vs response generation
- Increase temperature and add more seed prompts to improve diversity