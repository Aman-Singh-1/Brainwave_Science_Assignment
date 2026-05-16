import os
import json
import time
import random
import logging
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
# setup simple console logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# initialize groq client
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# 5 strategies, from ExTES dataset. 
STRATEGIES = [
    "Emotional Validation",
    "Reflective Statements",
    "Provide Different Perspectives",
    "Reframe Negative Thoughts",
    "Stress Management"
]
# max allowed share for one strategy
QUOTA_LIMIT = 0.35  

# seed prompts for each scenario — these  help to start each conversation

SCENARIOS = {

    "Grief": [
        "I lost my mother three weeks ago and I still break down randomly during the day.",
        
        "My best friend passed away suddenly and I keep thinking about the things I never got to say.",
        
        "My dog died yesterday and the house feels strangely empty now.",
        
        "It's been months since my father died, but I still feel stuck while everyone else expects me to move on."
    ],

    "Anger": [
        "My manager took credit for my work in front of the entire team and I can't stop replaying it in my head.",
        
        "My brother still hasn't returned the money I lent him and acts like I'm overreacting whenever I bring it up.",
        
        "I recently found out that one of my closest friends has been talking negatively about me behind my back.",
        
        "I've been passed over for promotion multiple times and now I feel resentful every time I go to work."
    ],

    "Academic Stress": [
        "I failed an important exam and now I keep questioning whether I'm even capable anymore.",
        
        "I have several assignments due at once and I feel completely overwhelmed trying to manage everything.",
        
        "I got rejected from every college I applied to and now I feel embarrassed around my family.",
        
        "I'm close to graduating, but lately I've realized I may not even like the field I'm studying."
    ],

    "Relationship Conflict": [
        "My partner and I keep having the same argument and it feels like neither of us is really listening anymore.",
        
        "My parents strongly disapprove of the person I want to marry and I feel torn between everyone.",
        
        "Even after being together for years, I still feel emotionally distant from my partner sometimes.",
        
        "My relationship ended recently and now I keep wondering whether I ignored problems for too long."
    ],

    "Existential Uncertainty": [
        "I'm 30 years old and I honestly don't know what direction my life is supposed to go in anymore.",
        
        "Sometimes I wonder whether all the pressure and hard work in life actually means anything in the end.",
        
        "I've achieved many of the goals I once dreamed about, but I still feel emotionally empty.",
        
        "I constantly compare myself to others and it makes me feel like I have no real purpose."
    ]
}

# tracks how many times each strategy has been used across all conversations
strategy_counts = {s: 0 for s in STRATEGIES}
total_assistant_turns = 0
quota_violations = []
forced_turns = []


def get_distribution():
    if total_assistant_turns == 0:
        return {s: 0.0 for s in STRATEGIES}
    return {s: strategy_counts[s] / total_assistant_turns for s in STRATEGIES}


def is_over_quota(strategy):
    if total_assistant_turns == 0:
        return False
    pct = strategy_counts[strategy] / total_assistant_turns
    return pct >= QUOTA_LIMIT

# returns strategies sorted from least used to most used to prevent strategy imbalance in generated dataset
def get_underrepresented():
    dist = get_distribution()
    return sorted(STRATEGIES, key=lambda s: dist[s])

# standard prompt for response generation
def build_normal_prompt(scenario, strategy, conversation_history):
    history_text = ""
    # build conversation history string for context
    for turn in conversation_history:
        speaker = "User" if turn["speaker"] == "user" else "Assistant"
        history_text += f"{speaker}: {turn['content']}\n"

    return f"""You are a compassionate spiritual counselor who draws from the Bhagavad Gita.

Conversation so far:
{history_text}

Your task: Respond as the Assistant using the "{strategy}" emotional support strategy.

Rules:
- Write 40 to 80 words only
- Be warm and genuine, not robotic
- Reference spiritual wisdom naturally, don't force it
- End your response with exactly this on a new line: [STRATEGY: {strategy}]
"""

# stricter prompt when strategies become imbalanced
def build_counter_prompt(scenario, conversation_history, current_dist):
    history_text = ""
    for turn in conversation_history:
        speaker = "User" if turn["speaker"] == "user" else "Assistant"
        history_text += f"{speaker}: {turn['content']}\n"

    # show current distribution so LLM can pick wisely
    dist_text = ""
    for s, pct in current_dist.items():
        flag = " OVER QUOTA," if pct >= QUOTA_LIMIT else ""
        # highlight overused strategies inside prompt
        dist_text += f"  - {s}: {pct*100:.1f}%{flag}\n"
    
    underused = get_underrepresented()
    # # get strategies with lowest usage and suggestions just show top 3 underused options
    suggestions = ", ".join(underused[:3])

    return f"""You are a compassionate spiritual counselor who draws from the Bhagavad Gita.

Conversation so far:
{history_text}

IMPORTANT — Strategy distribution so far:
{dist_text}
Some strategies are being overused. You MUST pick one of these underrepresented strategies: {suggestions}

Rules:
- Write 40 to 80 words only  
- Be warm and genuine
- End your response with exactly: [STRATEGY: YourChosenStrategy]
  where YourChosenStrategy is one of: {suggestions}
"""


def call_llm(prompt, temperature=0.7):
    # basic wrapper, nothing fancy
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=300
    )
    return response.choices[0].message.content.strip()


def extract_strategy_from_response(text):
    # extracts strategy label from model output
    import re
    match = re.search(r'\[STRATEGY:\s*(.+?)\]', text)
    if match:
        found = match.group(1).strip()
        # check it's actually one of our strategies
        for s in STRATEGIES:
            if s.lower() == found.lower():
                return s, text.replace(match.group(0), "").strip()
    return None, text.strip()


def passes_quality_filter(content, speaker, conversation_history):
    # basic output validation
    word_count = len(content.split())
    if word_count < 30:
        logger.warning(f"Turn rejected: {word_count} words")
        return False, "short"

    # check for consecutive same-speaker 
    if conversation_history:
        last_turn = conversation_history[-1]
        if last_turn["speaker"] == speaker:
            logger.warning("Turn rejected: consecutive same speaker")
            return False, "consecutive_speaker"

    return True, None

# generates one assistant reply based on the scenario and conversation history
def generate_assistant_turn(scenario, conversation_history, conv_id, turn_num):
    global total_assistant_turns, strategy_counts

    # pick a strategy which # current corpus strategy distribution
    dist = get_distribution()
    
    # prefer strategies still under quota
    available = [s for s in STRATEGIES if not is_over_quota(s)]
    if not available:
        available = STRATEGIES
    
    chosen_strategy = random.choice(available)
    use_counter_prompt = False
    # switch to stricter prompt if needed
    
    # double check if chosen is over quota (handles edge cases)
    if is_over_quota(chosen_strategy):
        logger.warning(
            f"Strategy '{chosen_strategy}' is over quota "
            f"({strategy_counts[chosen_strategy]}/{total_assistant_turns} = "
            f"{dist.get(chosen_strategy, 0)*100:.1f}%). Switching to counter-prompt."
        )
        use_counter_prompt = True
        quota_violations.append({
            "conversation_id": conv_id,
            "turn_num": turn_num,
            "offending_strategy": chosen_strategy,
            "count": strategy_counts[chosen_strategy],
            "percentage": round(dist.get(chosen_strategy, 0) * 100, 2)
        })

    max_retries = 3
    quota_forced = False
    # retry loop for unstable outputs
    for attempt in range(max_retries):
        try:
            if use_counter_prompt:
                prompt = build_counter_prompt(scenario, conversation_history, dist)
            else:
                prompt = build_normal_prompt(scenario, chosen_strategy, conversation_history)

            raw = call_llm(prompt)
            strategy_tag, clean_content = extract_strategy_from_response(raw)

            # validate generated response
            ok, reason = passes_quality_filter(clean_content, "assistant", conversation_history)
            if not ok:
                logger.warning(f"Attempt {attempt+1} failed quality filter: {reason}")
                continue

            # reject outputs without strategy label
            if not strategy_tag:
                logger.warning(f"Attempt {attempt+1} — no strategy tag found in response")
                continue

            # if we used counter-prompt, It make sure the strategy isn't over quota
            if use_counter_prompt and is_over_quota(strategy_tag):
                logger.warning(f"Attempt {attempt+1} — LLM still picked over-quota strategy: {strategy_tag}")
                if attempt == max_retries - 1:
                    quota_forced = True
                    logger.warning(f"Marking turn as quota_forced after {max_retries} retries")
                continue

            # store cleaned assistant response
            turn = {
                "speaker": "assistant",
                "content": clean_content,
                "strategy": strategy_tag,
                "word_count": len(clean_content.split())
            }
            if quota_forced:
                turn["quota_forced"] = True
                forced_turns.append({"conversation_id": conv_id, "turn_num": turn_num, "strategy": strategy_tag})

            # update global counts
            strategy_counts[strategy_tag] += 1
            total_assistant_turns += 1

            return turn

        except Exception as e:
            logger.error(f"LLM call failed on attempt {attempt+1}: {e}")
            time.sleep(2)
            # small delay after api failure

    # if we get here all retries failed, skip this turn
    logger.error(f"All {max_retries} attempts failed for {conv_id} turn {turn_num}")
    return None


def generate_user_followup(scenario, conversation_history):
    # generates realistic user continuation
    history_text = ""
    for turn in conversation_history[-4:]:  # use only last 4 turns for context
        speaker = "User" if turn["speaker"] == "user" else "Counselor"
        history_text += f"{speaker}: {turn['content']}\n"

    prompt = f"""You are playing the role of someone who is dealing with: {scenario}

Recent conversation:
{history_text}

Write a short follow-up message (20-50 words) that this person would naturally say next.
Show genuine emotion. Don't resolve anything — the person is still struggling.
Write only the message, nothing else."""

    try:
        # slightly higher randomness for user replies
        response = call_llm(prompt, temperature=0.8)
        # cleanup extra quotation marks
        response = response.strip().strip('"').strip("'")
        return response
    except Exception as e:
        logger.error(f"Failed to generate user followup: {e}")
        return None


def generate_conversation(scenario, seed_message, conv_id):
    logger.info(f"Starting conversation {conv_id} | Scenario: {scenario}")
    
    conversation = {
        "id": conv_id,
        "scenario": scenario,
        "turns": []
    }

    # first turn is always the user's seed message
    conversation["turns"].append({
        "speaker": "user",
        "content": seed_message,
        "word_count": len(seed_message.split())
    })

    # randomize conversation length slightly
    num_exchanges = random.choice([2, 3])

    for i in range(num_exchanges):
        # assistant responds
        assistant_turn = generate_assistant_turn(scenario, conversation["turns"], conv_id, i)
        if assistant_turn:
            conversation["turns"].append(assistant_turn)
        else:
            logger.warning(f"Skipping assistant turn {i} in conv {conv_id}")
            continue

        # generate next user reply
        if i < num_exchanges - 1:
            user_reply = generate_user_followup(scenario, conversation["turns"])
            if user_reply:
                conversation["turns"].append({
                    "speaker": "user",
                    "content": user_reply,
                    "word_count": len(user_reply.split())
                })
            time.sleep(0.5)  

    logger.info(f"Finished conversation {conv_id} | Turns: {len(conversation['turns'])}")
    return conversation

# main dataset generation loop
def main():
    all_dialogues = []
    conv_id = 0

    for scenario, seeds in SCENARIOS.items():
        logger.info(f"\n{'='*50}")
        logger.info(f"Generating scenario: {scenario}")
        logger.info(f"{'='*50}")
        
        for seed in seeds:
            conv_id += 1
            convo = generate_conversation(scenario, seed, conv_id)
            all_dialogues.append(convo)
            
            # small delay between conversations
            time.sleep(1)

            # log current distribution after each convo
            dist = get_distribution()
            logger.info(f"Distribution after conv {conv_id}: " + 
                       " | ".join([f"{s}: {pct*100:.1f}%" for s, pct in dist.items()]))

    # save dialogues
    os.makedirs("data", exist_ok=True)
    with open("data/synthetic_dialogues.json", "w") as f:
        json.dump(all_dialogues, f, indent=2)
    logger.info(f"\nSaved {len(all_dialogues)} conversations to data/synthetic_dialogues.json")

    # build and save corpus stats
    final_dist = get_distribution()
    corpus_stats = {
        "total_conversations": len(all_dialogues),
        "total_assistant_turns": total_assistant_turns,
        "strategy_distribution": {
            s: {
                "count": strategy_counts[s],
                "percentage": round(final_dist[s] * 100, 2),
                "over_quota": final_dist[s] >= QUOTA_LIMIT
            }
            for s in STRATEGIES
        },
        "quota_violations": quota_violations,
        "forced_turns": forced_turns,
        "total_quota_violations": len(quota_violations),
        "total_forced_turns": len(forced_turns)
    }

    with open("data/corpus_stats.json", "w") as f:
        json.dump(corpus_stats, f, indent=2)
    logger.info("Saved corpus stats to data/corpus_stats.json")



if __name__ == "__main__":
    main()


#

### a-
# Semantic irrelevance :it cannot identify strategy-label mismatch.A response that fails to follow the tagged strategy.

# Ex-  I'm so sorry for your loss. Grief can be overwhelming. Remember, your emotions are valid, and it's okay to feel them. As the Bhagavad Gita reminds us, the soul is eternal. Your mother's love remains with you  
#   This response mainly performs emotional validation rather than reframing negative thoughts.

# and format-filter cannot detectsome repetative patterns in the generated responses.some are as below
# "Take a deep breath”
# “You are not alone”
# Remember, your worth isn't defined by external validation.
# excessive repetition reduces dataset diversity and realism.
#


### b-
# Enforcing strategy balance is crucial  for training becuase a model learn patterns in the training data, if one strategy appears much more as comparision to others, the model become biased towards that strategy 
#and may not learn to use the full range of strategies effectively.This creates a strategy dominance issue.

#Ex- if "Emotional Validation" is 50% of the dataset while "Reframe Negative Thoughts" is only 10%, the model may overuse emotional validation and underuse reframing, even when the reframing strategy would be more appropriate.

#In above generated dataset many grief related conversations begin with highly emotional validation phrases like:
#  I'm so sorry for your loss or
#   I can sense the hurt,etc.
#At inference time ,this lead to repetative output,weaker diversity and controllability issues.

### c-
#  Providing the current strategy distribution to the same LLM during generation create the self conditioning feedback loop.so instead of choosing strategies naturally based on the conversation context,the model begin optimizing responses to fit the quota requirements.
# Ex- In Emotionally  grief scenario, if "Emotional Validation" is over quota, the model is forced to pick from underrepresented strategies like "Reframe Negative Thoughts" or "Provide Different Perspectives", even if those strategies may not fit the conversation context.
# This create the synthetic artifacts in the dataset where the strategy choice feels forced rather than contextually appropriate.
#
#  Mitigation Strategy :
   # 1-seprate strategy selection from response generation by using one LLM call or rule based system to pick strategy based on conversation context  and then another call to generate response based on that strategy.
   # 2-use a seprate classifier model to verify whether the generated response actually follows the intended strategy.
   # 3-Use different model because One model can choose the strategy, while another generates the response.This avoids the model biasing itself based on previous outputs.
   # 4-Increase generation diversity by using higher temperature settings so response do not all sound the same and also by adding more varied seed prompts to encourage a wider range of responses.









