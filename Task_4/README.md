# Task 4 - Strategy-Aware Response Generation

## How to run

1-pip install groq aiosqlite pydantic tiktoken python-dotenv pytest pytest-asyncio



2-cp .env.example .env


3-open .env and put your actual key

```
GROQ_API_KEY=your_key_here
LLM_MODEL=llama-3.3-70b-versatile
DB_PATH=app.db
SAFETY_KEYWORDS_PATH=config/safety_keywords.json
```

```bash
4-python generation/responder.py
```


---

## File structure

```
generation/
    bandit.py       
    safety.py       
    responder.py   
config/
    safety_keywords.json    
tests/
    test_task4.py  
manual_test.py     
.env                
```

---


### 1-bandit.py

this is the strategy picker. we have 5 strategies we can use to respond to someone and 7 possible emotions the classifier can detect. instead of just picking a strategy randomly every time, the bandit learns over time which strategy works best for which emotion.

it works like this - sometimes it tries a random strategy(exploration) and sometimes it picks the one that has worked best so far (exploitation). the exploration rate starts at 0.3 which means 30% of the time it tries something random. this rate goes down over time as it learns more.

all the learning is saved in a sqlite database so it remembers what it learned even if you restart the program. if you only keep it in memory it forgets everything when the program stops.

**select_strategy(emotion)** - you give it an emotion like "sadness" or "fear" and it gives you back which strategy to use. if it doesnt recognise the emotion it just falls back to neutral.

**update_q_value(emotion, strategy, reward)** - after the judge evaluates a response you call this to tell the bandit how good that response was. it uses a simple formula to update its score for that emotion+strategy pair. the score moves towards the reward slowly so one bad score doesnt completely mess things up.

**init_bandit_db()** - sets up the database tables when you first run it. all scores start at 3.0 which is the middle of the 1-5 range.

**get_q_table()** - just returns all the current scores as a dict, useful for debugging to see what the bandit has learned.

---

### 2-safety.py

this runs before anything else. if someone says something that suggests they might hurt themselves we dont want to send that to the LLM and generate a normal response. we just immediately return a message with crisis helpline numbers.

the keywords it checks for are loaded from a json file. the path to that file comes from the .env so you can change it without touching the code. if the file is missing it falls back to a small hardcoded list so it doesnt completely break.

when it detects a crisis keyword it also logs it to the database in the background. it doesnt wait for the log to finish before returning the response, that would make things slow for no reason.

**check_safety(user_message)** - give it the user message, it returns two things. first is True or False for whether its safe. second is either None if its safe or the clinical message if its not. thats all it does.

---

### 3-responder.py

this is the main one that ties everything together. when you call generate_response it do the below steps :

1. runs the safety check first, if it fails it returns immediately
2. asks the bandit which strategy to use
3. builds a prompt that tells the LLM what strategy to use and what emotion was detected
4. calls the groq api
5. tries to parse the response as JSON and validate it with pydantic
6. if that fails it tries once more with a correction message
7. formats everything into the final response text
8. logs the interaction to the database

the reason we ask the LLM to return JSON instead of free text is so we can actually verify the structure. we need exactly 2 or 3 actionable steps, we need an emotion acknowledgment, we need a shloka, we need a closing. if it just writes free text we cant check any of that.

pydantic is basically just a way to check that the JSON has the right fields and the right types. if actionable_steps comes back as a string instead of a list, pydantic catches it.

token counting uses tiktoken instead of just counting spaces. counting spaces is inaccurate, tiktoken is what the actual models use internally.

**generate_response(user_message, emotion, conflict_justification)** - this is the main function you call. conflict_justification is optional, you only pass it if the conflict resolution module from task 2 flagged something. returns a dict with the response text and all the metadata like which strategy was used, token counts, whether it had to retry etc.

---

## Architecture(Moving Downwards)

```
user sends message
        |
safety check (safety.py)
        |
        |-- crisis detected --> return clinical message, stop here
        |
bandit picks strategy (bandit.py)
        |
build prompt with strategy + emotion + conflict justification(if any)
        |
call groq api
        |
parse JSON response + pydantic validation
        |
        |-- validation fails --> retry once with correction prompt
        |
assemble final response from the 4 fields
        |
log to database
        |
return response to caller
        |
(later) judge evaluates response, score gets written back to bandit
```

the last step is async and happens separately. the bandit learns from it over time.

---

## 4-The database tables

**bandit_state** - stores the score for every emotion+strategy combination. starts at 3.0 for all of them.

**bandit_meta** - stores epsilon (the exploration rate) and total interaction count. kept in db so it survives restarts.

**response_log** - logs every response that was generated. stores which strategy was used, token counts, whether it retried, whether conflict justification was injected.

**safety_events** - logs every time the safety filter triggered. stores which keyword matched and a snippet of the message.

---
