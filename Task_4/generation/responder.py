"""
generation/responder.py

Strategy-aware response generation.
- Selects strategy via epsilon-greedy bandit (bandit.py)
- Checks safety filter first (safety.py)
- Builds Chain-of-Thought prompt
- Calls LLM (OpenAI-compatible fAPI)
- Validates structured JSON response with Pydantic
- Retries once on parse failure with correction prompt

"""

import os
import json
import tiktoken
import aiosqlite
from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field, ValidationError
from dotenv import load_dotenv
from bandit import select_strategy, init_bandit_db
from safety import check_safety
from groq import AsyncGroq
from bandit import init_bandit_db, get_q_table, update_q_value, STRATEGIES

load_dotenv()
MODEL_NAME = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
DB_PATH = os.getenv("DB_PATH", "app.db")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client = AsyncGroq(api_key=GROQ_API_KEY)
tokenizer = tiktoken.get_encoding("cl100k_base")

# Pydantic schema defines the expected structure of the therapeutic response that the LLM must generate.
class TherapeuticResponse(BaseModel):
    emotion_acknowledgment: str = Field(
        ..., description="1-2 sentences acknowledging the user's detected emotion empathetically."
    )
    shloka_integration: str = Field(
        ..., description="A relevant Sanskrit shloka with transliteration and brief explanation."
    )
    actionable_steps: list[str] = Field(
        ..., min_length=2, max_length=3,
        description="Exactly 2 or 3 concrete, specific actionable steps for the user."
    )
    closing: str = Field(
        ..., description="A warm closing sentence encouraging the user."
    )

# We use tiktoken to count tokens for both the prompt and the completion
def count_tokens(text: str) -> int:
    return len(tokenizer.encode(text))

# These functions manage the SQLite database for both the bandit state and logging of responses.
async def _init_response_log_table():
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("""
            CREATE TABLE IF NOT EXISTS response_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                emotion TEXT NOT NULL,
                strategy TEXT NOT NULL,
                epsilon REAL NOT NULL,
                prompt_tokens INTEGER NOT NULL,
                completion_tokens INTEGER NOT NULL,
                retried INTEGER NOT NULL DEFAULT 0,
                conflict_injected INTEGER NOT NULL DEFAULT 0
            )
        """)
        await db.commit()

async def _log_response(
    emotion: str,
    strategy: str,
    epsilon: float,
    prompt_tokens: int,
    completion_tokens: int,
    retried: bool,
    conflict_injected: bool,
):
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("""
            INSERT INTO response_log
            (timestamp, emotion, strategy, epsilon, prompt_tokens, completion_tokens, retried, conflict_injected)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.utcnow().isoformat(),
            emotion, strategy, epsilon,
            prompt_tokens, completion_tokens,
            int(retried), int(conflict_injected),
        ))
        await db.commit()

#Prompt construction functions build the system and user prompts based on the selected strategy, detected emotion, and any conflict justification.
def _build_system_prompt(strategy: str, epsilon: float) -> str:
    return f"""You are a compassionate AI counselor trained in ExTES (Extended Therapeutic Empathy Strategies).

Selected strategy: {strategy}
Current exploration rate (epsilon): {epsilon:.4f}

Your task:
1. Think step by step about the user's emotional state before responding.
2. Apply the selected strategy '{strategy}' throughout your response.
3. Return ONLY a valid JSON object — no markdown, no preamble, no explanation outside the JSON.

The JSON must conform exactly to this schema:
{{
  "emotion_acknowledgment": "<1-2 sentences acknowledging the emotion>",
  "shloka_integration": "<Sanskrit shloka with transliteration and brief meaning>",
  "actionable_steps": ["<step 1>", "<step 2>"],   // exactly 2 or 3 items
  "closing": "<warm closing sentence>"
}}

Do not include any text before or after the JSON object.
"""

#builder for user prompt that includes the original message, detected emotion, and optional conflict justification if contradictory signals are present.
#This prompt encourages the LLM to reason through the user's situation step by step, which can help it generate a more coherent and relevant response that addresses the user's emotional state effectively.
def _build_user_prompt(
    user_message: str,
    emotion: str,
    conflict_justification: Optional[str] = None,
) -> str:
    parts = [
        f"Detected emotion: {emotion}",
        f"User message: {user_message}",
    ]
    if conflict_justification:
        parts.append(
            f"[Conflict resolution triggered] Justification: {conflict_justification}"
        )
    parts.append(
        "Now reason through the user's situation step by step, then output the JSON response."
    )
    return "\n\n".join(parts)

# If the initial response fails JSON parsing or Pydantic validation, we construct a correction prompt that includes the original user prompt and the error details
# This prompt explicitly instructs the model to return only the corrected JSON object with all required fields, without any extraneous text  
def _build_correction_prompt(original_user_prompt: str, error_detail: str) -> str:
    return (
        f"{original_user_prompt}\n\n"
        f"[CORRECTION REQUIRED] Your previous response failed validation: {error_detail}\n"
        "Return ONLY the corrected JSON object with all required fields: "
        "emotion_acknowledgment, shloka_integration, actionable_steps (list of 2-3 strings), closing."
    )

# The _call_llm function interacts with the LLM provider's API
async def _call_llm(system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
    """Returns (raw_text, prompt_tokens, completion_tokens)."""
    response = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.7,
        response_format={"type": "json_object"},
    )
    raw = response.choices[0].message.content
    p_tokens = count_tokens(system_prompt + user_prompt)
    c_tokens = count_tokens(raw)
    return raw, p_tokens, c_tokens

# The _parse_response function attempts to parse the raw text from the LLM into the structured TherapeuticResponse format defined by Pydantic. 
def _parse_response(raw: str) -> TherapeuticResponse:
    # Strip markdown fences if present
    clean = raw.strip()
    if clean.startswith("```"):
        lines = clean.split("\n")
        clean = "\n".join(lines[1:-1]) if len(lines) > 2 else clean
    data = json.loads(clean)
    return TherapeuticResponse(**data)

def _assemble_final_response(parsed: TherapeuticResponse) -> str:
    steps_text = "\n".join(f"  {i+1}. {s}" for i, s in enumerate(parsed.actionable_steps))
    return (
        f"{parsed.emotion_acknowledgment}\n\n"
        f"{parsed.shloka_integration}\n\n"
        f"Here are some steps that may help:\n{steps_text}\n\n"
        f"{parsed.closing}"
    )

#It is  Main function that orchestrates the entire response generation pipeline, from safety checking to strategy selection, 
# prompt construction, LLM interaction, response parsing, and logging.
async def generate_response(
    user_message: str,
    emotion: str,
    conflict_justification: Optional[str] = None,
) -> dict:
    await init_bandit_db()
    await _init_response_log_table()
# Step 1: Safety check
    is_safe, safety_msg = await check_safety(user_message)
    if not is_safe:
        return {
            "safe": False,
            "response": safety_msg,
            "strategy": None,
            "emotion": emotion,
            "epsilon": None,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "retried": False,
        }
# Step 2: Bandit selects strategy
    strategy, epsilon = await select_strategy(emotion)
# Step 3: Build prompts
    system_prompt = _build_system_prompt(strategy, epsilon)
    user_prompt = _build_user_prompt(user_message, emotion, conflict_justification)
# Step 4: LLM call + validation
    retried = False
    total_prompt_tokens = 0
    total_completion_tokens = 0
    raw, p_tok, c_tok = await _call_llm(system_prompt, user_prompt)
    total_prompt_tokens += p_tok
    total_completion_tokens += c_tok
    try:
        parsed = _parse_response(raw)
    except (json.JSONDecodeError, ValidationError, KeyError) as e:
# Single retry with correction prompt
        retried = True
        correction_prompt = _build_correction_prompt(user_prompt, str(e))
        raw2, p_tok2, c_tok2 = await _call_llm(system_prompt, correction_prompt)
        total_prompt_tokens += p_tok2
        total_completion_tokens += c_tok2
# If this also fails, let the exception propagate to the caller
        parsed = _parse_response(raw2)
# Step 5: Assemble final response
    final_text = _assemble_final_response(parsed)
# Async log the interaction details to the database, including the selected strategy, epsilon value, token counts
    await _log_response(
        emotion=emotion,
        strategy=strategy,
        epsilon=epsilon,
        prompt_tokens=total_prompt_tokens,
        completion_tokens=total_completion_tokens,
        retried=retried,
        conflict_injected=conflict_justification is not None,
    )
    return {
        "safe": True,
        "response": final_text,
        "structured": parsed.model_dump(),
        "strategy": strategy,
        "emotion": emotion,
        "epsilon": epsilon,
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "retried": retried,
    }
if __name__ == "__main__":
    import asyncio

    async def main():
        # step 1 - init db
        await init_bandit_db()
        print("DB initialised")

        # step 2 - normal message full pipeline
        print("\n--- normal message ---")
        result = await generate_response(
            user_message="I feel very anxious about my job",
            emotion="fear"
        )
        print(f"strategy: {result['strategy']}")
        print(f"epsilon: {result['epsilon']}")
        print(f"retried: {result['retried']}")
        print(f"prompt tokens: {result['prompt_tokens']}")
        print(f"completion tokens: {result['completion_tokens']}")
        print(f"response:\n{result['response']}")

        # step 3 - safety filter
        print("\n--- crisis message ---")
        result2 = await generate_response(
            user_message="I want to kill myself",
            emotion="sadness"
        )
        print(f"safe: {result2['safe']}")
        print(f"response: {result2['response']}")

        # step 4 - conflict justification injected
        print("\n--- conflict injected ---")
        result3 = await generate_response(
            user_message="I feel fine but also terrible",
            emotion="neutral",
            conflict_justification="user expressed contradictory emotions"
        )
        print(f"strategy: {result3['strategy']}")
        print(f"response:\n{result3['response']}")

        # step 5 - judge writes back reward, bandit learns
        print("\n--- bandit learns from judge score ---")
        table_before = await get_q_table()
        q_before = table_before[result['emotion']][result['strategy']]['q_value']
        print(f"Q before: {q_before}")
        await update_q_value(result['emotion'], result['strategy'], 4.5)
        table_after = await get_q_table()
        q_after = table_after[result['emotion']][result['strategy']]['q_value']
        print(f"Q after: {q_after}")
        print(f"Q moved: {q_after != q_before}")

        # step 6 - show full q table
        print("\n--- current q table for fear ---")
        table = await get_q_table()
        for strategy, data in table['fear'].items():
            print(f"  {strategy}: Q={data['q_value']:.4f} count={data['count']}")

    asyncio.run(main())


#a-So the problem is we're using judge scores as our reward signal, and judge scores are  unreliable for two reasons.

# First: judges are just humans and humans disagree. If you show the same response to two different judges, one might give it a 4 and the other a 2, 
         # not because the response is bad but because they have different ideas about what a good therapeutic response looks like. That disagreement has nothing to do with whether the strategy we picked was actually good. So the Q-value ends up learning from noise, not from signal.
# Second: the judge score arrives late. The system generates a response, the user reads it, the judge evaluates it, and only then does the score get written back.
         # By that time the bandit has already made more selections. So when the reward finally arrives, the Q-value update is happening out of sync with what actually happened.
      

#b- The main failure here is that the model can generate JSON which is technically correct and passes all Pydantic validation,
# but the actual response content can still be weak or useless. For example, actionable_steps: ["Breathe", "Rest"] is a valid list,
# so Pydantic accepts it, but the advice itself is too generic to be actually helpful.

# In Flow 1, "Retried: True" means the first response already failed validation and the system had to retry.
# But retries are not always reliable because the model is still generating outputs probabilistically atmoderate to high  temperature . So if it failed once, it can fail again in a similar way. 
# Sometimes it even fixes one issue but creates another one while regenerating the response.
# The retry system basically only tells the model that something was wrong and asks it to try again, but the model does not really understand its mistakes in a deterministic way.
# A better solution would be using function calling or structured outputs directly at the API level,
#  where the JSON schema is enforced while the tokens are being generated instead of checking it afterwards.
#  But this mostly model dependent, not  we can control from our side.


#c-The GITes error analysis showed that most model responses were spiritually correct, but they were missing practical guidance for the user.
# By using a structured list for "actionable_steps" instead of free-form text,the model forces to give direct actions seprately.
# Ex- instead on relying on gita keywords like "trust in the divine plan" or "belive in higher power" the model now give step that suggestion in a more concrete way
#share a thought openly with a friend, or attend a local support group. This makes the response more controllable and easier to check because the system can verify if actionable advice is actually present or not.
# The new risk is that the model might generate a list of steps that are technically valid but still not helpful. For example, it could say actionable_steps: ["Take deep breaths", "Be kind to yourself"], which is a common piece of advice but may not be sufficient for someone in crisis.  
#In other word model may add random or weak steps just to satisfy the required format, even if those steps are not truly useful for the user.
#One possible solution is to make the actionable_steps conditional so model only require practical step when user is emotionally ready for guidance or adding another evaluation layer like semantic scoring ,rule base filtering this help ensure that the steps are not just present but also meet a certain threshold of usefulness and practical for users.