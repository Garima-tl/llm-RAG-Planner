# new_test_llm.py
import os
import re
import json
import time
import csv
import datetime
from datetime import timezone
from dotenv import load_dotenv

# LLM client - keep your previous Azure OpenAI usage
from openai import AzureOpenAI

# import the new environment (Option B)
# Make sure kitchen_env.py is in a folder named 'env'

from env.kitchen_env import KitchenEnvironment

# --- Setup ---
load_dotenv()
client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version="2024-02-01",
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT")
)
deployment_name = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")

PLAN_CACHE_FILE = "plan_cache.json"
LOGS_DIR = "logs"
os.makedirs(LOGS_DIR, exist_ok=True)
FEEDBACK_JSONL = os.path.join(LOGS_DIR, "feedback_logs.jsonl")
METRICS_CSV = os.path.join(LOGS_DIR, "metrics_summary.csv")

# --- *** NEW, CORRECTED BASE SYSTEM PROMPT *** ---
# --- *** NEW, STRICTER BASE SYSTEM PROMPT *** ---
# --- NEW, CONSISTENT BASE SYSTEM PROMPT ---
# --- NEW, CONSISTENT, ANTI-HALLUCINATION BASE SYSTEM PROMPT ---
BASE_SYSTEM_PROMPT = """
You are a robotic task planner. Your ONLY goal is to generate a plan using strictly defined actions and object IDs matching the provided ontology.
You MUST define a COMPLETE goal state. Do NOT simplify the goal to avoid errors.

{world_state_ontology}

## Physics Rules (CRITICAL VIOLATIONS CAUSE IMMEDIATE FAILURE)
1. **NO TELEKINESIS (Navigation Mandatory):** You CANNOT interact with an object (pick up, open, toggle, put on, slice) unless you are standing right in front of it. You MUST `Maps_to_obj(target)` first.
   - *Wrong:* `pick_up(mug-1)`, `put_on(mug-1, kitchen.counter-1)`
   - *Right:* `Maps_to_obj(mug-1)`, `pick_up(mug-1)`, `Maps_to_obj(kitchen.counter-1)`, `put_on(mug-1, kitchen.counter-1)`
2. **EMPTYING HANDS (No Magic Actions):** If you are holding an item you don't need, you MUST put it down physically.
   - *ILLEGAL:* DO NOT use `put_down()`. It DOES NOT EXIST.
   - *REQUIRED:* You MUST use `Maps_to_obj(surface_id)` THEN `put_on(held_item_id, surface_id)`.
3. **CONTAINERS FIRST:** To get an item inside a container (e.g., fridge, drawer), you MUST:
   a. `Maps_to_obj(container_id)`
   b. `open_obj(container_id)`
   c. `pick_up(item_id)`
4. **ONE HAND ONLY:** You can hold strictly ONE item. You MUST put down your current item before picking up another.
5. If there is alreay an item present in something like if there is water already present in kettle, you should use that only and not fill it again.

## Syntax Rules (STRICT)
1. **EXACT OBJECT IDS:** You must ONLY use the exact IDs listed in the "World State" above (e.g., use `kitchen.counter-1`, NEVER `counter-1`).
2. **NO GENERIC TERMS:** Do not invent objects (like 'ice' or 'apple') if they are not explicitly listed in the World State.
3. **PROPERTY NAMES:** Use EXACT property names for goals: `isToggledOn`, `isOpen`, `isSliced`.
4. **GOAL DEFINITIONS:**
   - For holding: `item_id: location: robot_hand`
   - For location: `item_id: location: target_id`
   - For state: `item_id: isSliced: true`

## Allowed Actions (ONLY THESE ARE VALID)
- `Maps_to_obj(id)`
- `pick_up(id)`
- `put_on(held_id, target_surface_id)`
- `put_in(held_id, target_container_id)`
- `open_obj(id)`
- `close_obj(id)`
- `toggle_on(id)`
- `toggle_off(id)`
- `slice_obj(id)` (requires holding a tool with 'Sharp' property AND being at victim's location)

## Instructions
1. **Think Step-by-Step:** Check what you are holding. Do you need to empty hands first? Where is the target?
2. **Define Goal State:** Add `## Goal State Definition` section using the exact formats above.
3. **Generate Plan:** Numbered list of actions.

## Example (Correcting Common Mistakes)
Task: "Get the milk."
*Wrong:* `Maps_to_obj(fridge)`, `open(fridge)`, `pick_up(milk)` -> FAILURE (Invalid Action Name, Invalid IDs)
*Right:*
1. navigate_to_obj(fridge-1)
2. open_obj(fridge-1)
3. pick_up(milk-carton-1)
4. navigate_to_obj(kitchen.counter-1)
5. put_on(milk-carton-1, kitchen.counter-1)
6. navigate_to_obj(fridge-1)
7. close_obj(fridge-1)
"""
# -------------------------
# LLM helper (Unchanged)
# -------------------------
def get_llm_response(system_prompt, user_prompt):
    print("\n" + "="*50)
    print("🤖 Calling LLM...")
    print(f"User Prompt (truncated): {user_prompt[:200]}...")
    print("="*50)
    try:
        response = client.chat.completions.create(
            model=deployment_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.0, max_tokens=5000 # Increased max_tokens for complex plans
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"LLM call failed: {e}")
        return None

# -------------------------
# Parsers
# -------------------------
def parse_plan(llm_response: str):
    plan = []
    # --- UPDATED REGEX to include new actions ---
    action_pattern = re.compile(r"^\s*\d+\.\s*(\w+\(.*\))", re.MULTILINE)

    for match in action_pattern.finditer(llm_response):
        # match.group(1) is the "action(args)" part
        plan.append(match.group(1).strip())

    if not plan:
        print("⚠️ Warning: Could not parse any valid plan steps from LLM response.")

    return plan

def parse_goal_state(llm_response: str):
    # This function is unchanged and should work fine
    goal_section_match = re.search(r"^#+\s*Goal State.*?\n(.*?)(?=\n#|$)", llm_response, re.DOTALL | re.IGNORECASE | re.MULTILINE)
    if not goal_section_match:
        print("⚠️ Warning: LLM did not provide a '## Goal State Definition' section.")
        return None
    goal_content = goal_section_match.group(1).strip()
    if "impossible" in goal_content.lower():
        print("ℹ️ LLM reported task as 'Impossible'.")
        return "Impossible"
    goals = {}

    goal_pattern = re.compile(r"^\s*-\s*([\w-]+):\s*([\w]+):\s*(.+?)\s*$", re.MULTILINE)

    for match in goal_pattern.finditer(goal_content):
        obj_id, prop, val = match.groups()
        if obj_id not in goals:
            goals[obj_id] = {}
        if val.lower() == 'true':
            goals[obj_id][prop] = True
        elif val.lower() == 'false':
            goals[obj_id][prop] = False
        else:
            goals[obj_id][prop] = val
    return goals

def check_goal_achieved(goal_state, env_state):
    """
    --- FIXED: This function now correctly checks the nested env_state ---
    """
    if not goal_state or goal_state == "Impossible":
        return False
    print("\n--- Verifying Goal State ---")
    try:
        for obj_id, props in goal_state.items():
            if obj_id not in env_state["objects"]:
                print(f"  ❌ FAILED: Goal object '{obj_id}' not found in state.")
                return False
            
            for prop_key, prop_val in props.items():
                print(f"  Checking: {obj_id} -> {prop_key} should be {prop_val}")

                # Check 1: Is it a state property (e.g., isOpen, isSliced, isOn)?
                if prop_key in env_state["objects"][obj_id].get("state", {}):
                    current_val = env_state["objects"][obj_id]["state"][prop_key]
                    if current_val != prop_val:
                        print(f"  ❌ FAILED: {obj_id} {prop_key} is {current_val}, not {prop_val}.")
                        return False
                
                # Check 2: Is it the location?
                elif prop_key == "location":
                    current_val = env_state["objects"][obj_id].get("location")
                    if current_val != prop_val:
                        print(f"  ❌ FAILED: {obj_id} location is {current_val}, not {prop_val}.")
                        return False
                else:
                    print(f"  ❌ FAILED: Unknown or un-checkable property '{prop_key}' for {obj_id}.")
                    return False
                    
        print("  ✅ Success: All goal conditions met.")
        return True
    except KeyError as e:
        print(f"  ❌ FAILED: Error checking state. Invalid object or property in goal: {e}")
        return False

# -------------------------
# Caching & Logs (Unchanged)
# -------------------------
def load_plan_cache():
    if os.path.exists(PLAN_CACHE_FILE):
        try:
            with open(PLAN_CACHE_FILE, 'r') as f:
                return json.load(f)
        except json.JSONDecodeError:
            print("Warning: Plan cache corrupted. Starting fresh.")
            return {}
    return {}

def save_plan_cache(cache_data):
    try:
        with open(PLAN_CACHE_FILE, 'w') as f:
            json.dump(cache_data, f, indent=2)
    except IOError as e:
        print(f"Error saving plan cache: {e}")

def append_feedback_log(entry: dict):
    with open(FEEDBACK_JSONL, 'a') as f:
        f.write(json.dumps(entry) + "\n")

def write_metrics_csv(summary_rows):
    header = ["timestamp", "task", "method", "iteration", "plan_length", "attempt_time_seconds", "success", "failure_reason"]
    write_header = not os.path.exists(METRICS_CSV)
    with open(METRICS_CSV, 'a', newline='') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(header)
        for r in summary_rows:
            writer.writerow([r.get(h, "") for h in header])

# -------------------------
# Main feedback loop (Unchanged, but now relies on fixed components)
# -------------------------
def run_feedback_loop(ontology_path, user_task, method_label="rag+llm"):
    try: env = KitchenEnvironment(ontology_path)
    except Exception as e: print(f"Fatal Error: {e}"); return
        
    initial_hash = env.get_initial_state_hash()
    plan_cache = load_plan_cache()
    cached = plan_cache.get(user_task, {}).get(initial_hash)

    max_retries = 20
    last_error = None
    current_plan = []
    defined_goal = None
    metrics_rows = []

    if cached:
        # We can keep this print as it's important confirmation
        print(f"⚡️ matched saved state ({initial_hash[:8]}...). Using cached plan.")
        current_plan = cached.get("plan", [])
        defined_goal = cached.get("goal")

    for attempt in range(1, max_retries + 1):
        iter_start = time.time()
        iter_record = {
            "timestamp": datetime.datetime.now(timezone.utc).isoformat(),
            "task": user_task, "method": method_label, "iteration": attempt,
            "success": False, "world_state_hash": env.get_current_state_hash()
        }

        # --- BUFFER FOR LOGGING THIS ATTEMPT ---
        attempt_trace = [] # We will store strings here instead of printing them immediately
        
        if not current_plan:
            # Silent LLM call (unless you want to see it, comment out the prints in get_llm_response)
            system_prompt = BASE_SYSTEM_PROMPT.format(world_state_ontology=env.get_world_state_text())
            if last_error:
                hand = env.state['robot_hand']
                status = f"Robot holds: {hand}" if hand else "Robot holds nothing"
                user_prompt = f"Previous plan failed.\nError: {last_error}\n{status}\nCRITICAL INSTRUCTION: If you need to empty your hands, you MUST first `Maps_to_obj(kitchen.counter-1)` BEFORE issuing `put_on`\nOriginal Task: {user_task}\nThis plan is incorrect,Generate a corrected plan."
            else:
                user_prompt = user_task

            llm_resp = get_llm_response(system_prompt, user_prompt)
            if not llm_resp: break
            
            # Optional: you might still want to see the raw LLM response for debugging, 
            # but you can comment this out to be totally silent.
            # print("\n🧠 LLM Response:\n", llm_resp) 
            
            defined_goal = parse_goal_state(llm_resp)
            if defined_goal == "Impossible":
                print("\n🛑 LLM reported task as IMPOSSIBLE. Stopping.")
                break
            current_plan = parse_plan(llm_resp)

        if not current_plan and defined_goal != "Impossible":
             print(f"⚠️ Attempt {attempt}: No valid plan parsed. Retrying...")
             last_error = "LLM did not generate a valid list of actions."
             continue

        # --- EXECUTION (Silent, logging to buffer) ---
        plan_failed = False
        trace_data = [] # For the JSONL log file
        
        attempt_trace.append(f"\n--- Executing Attempt {attempt} ---")
        
        for action in current_plan:
            time.sleep(0.1) # Faster execution for silent mode
            res = env.execute_action(action)
            trace_data.append({"action": action, "result": res})
            
            if res["status"] == "Error":
                attempt_trace.append(f"❌ FAILED: {res['message']}")
                last_error = res['message']
                plan_failed = True
                current_plan = []
                break
            else:
                attempt_trace.append(f"  ✅ {res['message']}")

        # --- VERIFICATION & FINAL PRINTING ---
        if not plan_failed:
            if check_goal_achieved(defined_goal, env.state):
                # --- SUCCESS! NOW WE PRINT EVERYTHING ---
                print(f"\n🎉🎉🎉 SUCCEEDED ON ATTEMPT {attempt} 🎉🎉🎉")
                
                print("\n📝 Final Plan:")
                for i, step in enumerate(current_plan, 1):
                    print(f"  {i}. {step}")
                    
                print("\n🔍 Execution Trace:")
                for line in attempt_trace:
                    print(line)
                    
                print("\n✅ Goal Verified.")
                # ----------------------------------------
                
                iter_record["success"] = True
                if user_task not in plan_cache: plan_cache[user_task] = {}
                plan_cache[user_task][initial_hash] = {"plan": current_plan, "goal": defined_goal}
                save_plan_cache(plan_cache)
                print("💾 Plan successfully saved to cache.")
                metrics_rows.append(iter_record)
                break
            else:
                print(f"⚠️ Attempt {attempt} finished but GOAL FAILED. Retrying...")
                last_error = "Plan executed but goal verification failed."
                current_plan = []
        else:
            # Plan failed mid-way. Just print the retry message.
            print(f"⚠️ Attempt {attempt} failed ({last_error}). Retrying...")

        # Logging (unchanged)
        iter_record["attempt_time_seconds"] = round(time.time() - iter_start, 2)
        iter_record["failure_reason"] = last_error if not iter_record["success"] else None
        metrics_rows.append(iter_record)
        append_feedback_log({**iter_record, "plan": current_plan, "trace": trace_data})

        if attempt == max_retries and not iter_record["success"]:
            print("\n TASK FAILED after max attempts. :(")
            # Optional: Print the LAST attempt's trace so you know why it finally died
            # print("Last attempt trace:")
            # for line in attempt_trace: print(line)

    write_metrics_csv(metrics_rows)

if __name__ == "__main__":
    
    ONTOLOGY_FILE = "ontology/ontology_kitchen_large.json"
    
    
    user_task_input = "slice an apple" 
    
    # user_task_input = "make something to eat for breakfast"
    run_feedback_loop(ONTOLOGY_FILE, user_task_input, method_label="rag+llm_v2")







# # new_test_llm.py
# import os
# import re
# import json
# import time
# import csv
# import datetime
# from datetime import timezone
# from dotenv import load_dotenv

# # LLM client - using your Azure OpenAI client (keeps your existing setup)
# from openai import AzureOpenAI

# # Import environment (Option B)
# from env.kitchen_env import KitchenEnvironment

# # --- Setup ---
# load_dotenv()
# client = AzureOpenAI(
#     api_key=os.getenv("AZURE_OPENAI_API_KEY"),
#     api_version="2024-02-01",
#     azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT")
# )
# deployment_name = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")

# PLAN_CACHE_FILE = "plan_cache.json"
# LOGS_DIR = "logs"
# os.makedirs(LOGS_DIR, exist_ok=True)
# FEEDBACK_JSONL = os.path.join(LOGS_DIR, "feedback_logs.jsonl")
# METRICS_CSV = os.path.join(LOGS_DIR, "metrics_summary.csv")

# # -------------------------
# # CONSISTENT, STRONG, FEW-SHOT BASE SYSTEM PROMPT
# # -------------------------
# BASE_SYSTEM_PROMPT = """
# You are a robotic task planner. Your ONLY goal is to generate a *complete*, *executable* step-by-step plan that uses only the exact object IDs and the exact action names listed below. Do NOT invent object IDs or action names. Define an explicit goal state.

# {world_state_ontology}

# ## Allowed Actions (ONLY these; exact spelling)
# - Maps_to_obj(id)
# - pick_up(id)
# - put_on(held_id, target_surface_id)
# - put_in(held_id, target_container_id)
# - open_obj(id)
# - close_obj(id)
# - toggle_on(id)
# - toggle_off(id)
# - slice_obj(id)

# ## Strict Physics Rules (must be followed)
# 1. NO TELEKINESIS: You must Maps_to_obj(target) before any interaction with that object (pick_up, open_obj, toggle_on/off, slice_obj, put_on, put_in).
# 2. CONTAINERS FIRST: To pick an item inside a container: Maps_to_obj(container_id) -> open_obj(container_id) -> Maps_to_obj(item_id) -> pick_up(item_id).
# 3. ONE HAND ONLY: Robot can hold at most ONE item. If holding something, you must put it down (put_on or put_in) before picking another.
# 4. OPEN BEFORE PICK: If item is inside a closed container, open_obj(container_id) must appear before pick_up(item_id).

# ## Goal Definition (required)
# Add a section titled either "## Goal State" or "## Goal State Definition". Use the exact formats:
# - For holding: "- item_id: location: robot_hand"
# - For location: "- item_id: location: target_id"
# - For state: "- item_id: isSliced: true" or "- item_id: isOpen: true" etc.

# ## Output format (required)
# 1. A short "## Goal State" block.
# 2. A numbered plan (1., 2., 3., ...). Each step must be one of the Allowed Actions exactly.
# 3. Do NOT include extra prose inside the numbered actions. Keep numbered steps only.

# ## Example (few-shot)
# Task: "Toast bread"
# ## Goal State
# - bread-loaf-1: location: toaster-1
# ## Plan
# 1. Maps_to_obj(toaster-1)
# 2. open_obj(toaster-1)
# 3. Maps_to_obj(bread-loaf-1)
# 4. pick_up(bread-loaf-1)
# 5. Maps_to_obj(toaster-1)
# 6. put_in(bread-loaf-1, toaster-1)
# 7. close_obj(toaster-1)
# 8. toggle_on(toaster-1)
# """

# # -------------------------
# # LLM helper
# # -------------------------
# def get_llm_response(system_prompt, user_prompt, max_tokens=1500):
#     """
#     Call Azure OpenAI Chat Completions using your deployment.
#     """
#     try:
#         response = client.chat.completions.create(
#             model=deployment_name,
#             messages=[
#                 {"role": "system", "content": system_prompt},
#                 {"role": "user", "content": user_prompt}
#             ],
#             temperature=0.0,
#             max_tokens=max_tokens
#         )
#         return response.choices[0].message.content
#     except Exception as e:
#         print(f"LLM call failed: {e}")
#         return None

# # -------------------------
# # Parsers (Robust)
# # -------------------------
# def parse_plan(llm_response: str):
#     """
#     Extract numbered actions like:
#     1. Maps_to_obj(fridge-1)
#     2. open_obj(fridge-1)
#     Returns list of action strings (action(args)).
#     """
#     plan = []
#     action_pattern = re.compile(r"^\s*\d+\.\s*([A-Za-z_]+\s*\([^\)]*\))", re.MULTILINE)
#     for match in action_pattern.finditer(llm_response):
#         plan.append(match.group(1).strip())
#     if not plan:
#         # fallback: lines that look like actions without numbering
#         fallback = re.findall(r"([A-Za-z_]+\s*\([^\)]*\))", llm_response)
#         for a in fallback:
#             plan.append(a.strip())
#     if not plan:
#         print("⚠️ Warning: Could not parse any valid plan steps from LLM response.")
#     return plan

# def parse_goal_state(llm_response: str):
#     """
#     Find the goal section by title variants and parse lines of the form:
#     - obj-id: property: value
#     Returns dict: { obj_id: { property: value, ... }, ... }
#     """
#     # Try to capture the Goal State block (tolerant)
#     goal_section_match = re.search(r"##\s*Goal State(?: Definition)?\s*(.*?)\n(?=\d+\.|##|$)", llm_response, re.DOTALL | re.IGNORECASE | re.MULTILINE)
#     if not goal_section_match:
#         # broader fallback
#         goal_section_match = re.search(r"##\s*Goal State(?: Definition)?\s*(.*?)(?:\n##|\n\d+\.)", llm_response, re.DOTALL | re.IGNORECASE)
#     if not goal_section_match:
#         print("⚠️ LLM did not provide a '## Goal State' section.")
#         return None
#     goal_content = goal_section_match.group(1).strip()
#     if "impossible" in goal_content.lower():
#         return "Impossible"

#     goals = {}
#     goal_pattern = re.compile(r"^\s*-?\s*([\w-]+)\s*:\s*([\w_]+)\s*:\s*(.+?)\s*$", re.MULTILINE)
#     for match in goal_pattern.finditer(goal_content):
#         obj_id, prop, val = match.groups()
#         val = val.strip()
#         if obj_id not in goals:
#             goals[obj_id] = {}
#         if val.lower() == 'true':
#             goals[obj_id][prop] = True
#         elif val.lower() == 'false':
#             goals[obj_id][prop] = False
#         else:
#             goals[obj_id][prop] = val
#     if not goals:
#         print("⚠️ Warning: Goal section parsed but no goal lines found.")
#     return goals

# # -------------------------
# # Validator (Static checks BEFORE execution)
# # -------------------------
# def validate_plan(plan, env):
#     """
#     Static validator that checks:
#       - only allowed actions used
#       - referenced IDs exist in env.state['objects'] or env.state['locations']
#       - Maps_to_obj appears before interactions with that object
#       - one-hand rule: do not pick_up twice without put_on/put_in in between
#       - container rule: if pick_up an object whose location is a container ID, ensure open_obj(container) appeared earlier
#     Returns (valid: bool, message: str)
#     """
#     allowed_actions = {"Maps_to_obj", "pick_up", "put_on", "put_in", "open_obj", "close_obj", "toggle_on", "toggle_off", "slice_obj"}
#     # Build set of known IDs from env.state
#     objs = set()
#     try:
#         # Preferred: object map named 'objects'
#         objs.update(env.state.get("objects", {}).keys())
#     except Exception:
#         pass
#     # Try to merge other potential ID sources (appliances/containers list)
#     try:
#         if isinstance(env.state.get("locations"), dict):
#             # locations keys like 'kitchen.counter-1', etc.
#             locs = set(env.state.get("locations", {}).keys())
#         else:
#             locs = set()
#         objs.update(locs)
#     except Exception:
#         locs = set()

#     # If env provides listing helper, include it
#     try:
#         if hasattr(env, "list_all_object_ids"):
#             all_ids = set(env.list_all_object_ids())
#             objs.update(all_ids)
#     except Exception:
#         pass

#     # Fallback: inspect objects as dict of dicts and include any object 'id' field
#     try:
#         for oid, odata in env.state.get("objects", {}).items():
#             objs.add(oid)
#             if isinstance(odata, dict):
#                 if "location" in odata and isinstance(odata["location"], str):
#                     objs.add(odata["location"])
#     except Exception:
#         pass

#     last_mapped = None
#     holding = None

#     def split_action(a):
#         m = re.match(r"^([A-Za-z_]+)\s*\((.*)\)\s*$", a)
#         if not m:
#             return None, None
#         name = m.group(1)
#         args = [x.strip() for x in m.group(2).split(",")] if m.group(2).strip() else []
#         return name, args

#     # container_of: mapping object -> its container id (if any)
#     container_of = {}
#     try:
#         for oid, odata in env.state.get("objects", {}).items():
#             loc = odata.get("location")
#             if isinstance(loc, str):
#                 container_of[oid] = loc
#     except Exception:
#         pass

#     for idx, step in enumerate(plan):
#         name, args = split_action(step)
#         if not name:
#             return False, f"Invalid action syntax on step {idx+1}: '{step}'"
#         if name not in allowed_actions:
#             return False, f"Disallowed action '{name}' on step {idx+1}"

#         # Validate args reference known IDs (allow robot_hand literal only in goals, not actions)
#         for arg in args:
#             if arg == "robot_hand":
#                 continue
#             if arg not in objs:
#                 return False, f"Unknown object or location '{arg}' referenced on step {idx+1}"

#         # Enforce Maps_to_obj immediately before interacting
#         if name == "Maps_to_obj":
#             if len(args) != 1:
#                 return False, f"Maps_to_obj requires 1 arg on step {idx+1}"
#             last_mapped = args[0]
#         elif name in ("pick_up", "open_obj", "toggle_on", "toggle_off", "slice_obj", "close_obj"):
#             if not last_mapped or (args and args[0] != last_mapped):
#                 return False, f"Action '{name}' on step {idx+1} must be preceded by Maps_to_obj({args[0] if args else '??'})"
#             # If pick_up: container-first rule
#             if name == "pick_up":
#                 target = args[0]
#                 cont = container_of.get(target)
#                 if cont and cont in objs:
#                     # check for prior open_obj(cont)
#                     seen_open = False
#                     for prior in plan[:idx]:
#                         pn, pargs = split_action(prior)
#                         if pn == "open_obj" and pargs and pargs[0] == cont:
#                             seen_open = True
#                     # If container is a top-level kitchen location (kitchen.*) then skip open requirement
#                     if not seen_open and cont in objs and not cont.startswith("kitchen."):
#                         return False, f"Object '{target}' is in container '{cont}': missing prior open_obj({cont})"
#                 # one-hand rule
#                 if holding:
#                     return False, f"Violates one-hand rule: trying to pick_up while holding '{holding}' on step {idx+1}"
#                 holding = target
#             if name == "open_obj":
#                 # opening doesn't change holding
#                 pass
#             if name == "close_obj":
#                 pass
#             if name in ("toggle_on", "toggle_off", "slice_obj"):
#                 # slice_obj requires holding a sharp tool — static check cannot easily verify tool properties here
#                 pass
#         elif name in ("put_on", "put_in"):
#             # args: (held_id, target_surface_id)
#             if len(args) < 2:
#                 return False, f"{name} requires two arguments (held_id, target_id) on step {idx+1}"
#             held, target = args[0], args[1]
#             # must be holding the same thing
#             if not holding:
#                 return False, f"Trying to {name} while not holding anything on step {idx+1}"
#             if holding != held:
#                 return False, f"Trying to {name} with '{held}' but robot is holding '{holding}' on step {idx+1}"
#             # must have mapped to surface before put_on/put_in
#             if not last_mapped or last_mapped != target:
#                 return False, f"{name} on step {idx+1} must be preceded by Maps_to_obj({target})"
#             # perform put (clear holding)
#             holding = None
#         else:
#             # other allowed actions are covered above
#             pass

#     return True, "Plan validated successfully"

# # -------------------------
# # Goal verification (unchanged but robust to nested state)
# # -------------------------
# def check_goal_achieved(goal_state, env_state):
#     """
#     Check the goal_state against env_state dict.
#     Expected env_state format:
#       env_state["objects"][obj_id]["state"] for properties like isOpen, isOn
#       env_state["objects"][obj_id]["location"] for location checks
#     """
#     if not goal_state or goal_state == "Impossible":
#         return False
#     print("\n--- Verifying Goal State ---")
#     try:
#         for obj_id, props in goal_state.items():
#             # some environments store top-level objects in env_state["objects"]
#             if obj_id not in env_state.get("objects", {}):
#                 print(f"  ❌ FAILED: Goal object '{obj_id}' not found in state.")
#                 return False

#             for prop_key, prop_val in props.items():
#                 print(f"  Checking: {obj_id} -> {prop_key} should be {prop_val}")
#                 # Check state map first
#                 if prop_key in env_state["objects"][obj_id].get("state", {}):
#                     current_val = env_state["objects"][obj_id]["state"][prop_key]
#                     if current_val != prop_val:
#                         print(f"  ❌ FAILED: {obj_id} {prop_key} is {current_val}, not {prop_val}.")
#                         return False
#                 elif prop_key == "location":
#                     current_val = env_state["objects"][obj_id].get("location")
#                     if current_val != prop_val:
#                         print(f"  ❌ FAILED: {obj_id} location is {current_val}, not {prop_val}.")
#                         return False
#                 else:
#                     print(f"  ❌ FAILED: Unknown or un-checkable property '{prop_key}' for {obj_id}.")
#                     return False
#         print("  ✅ Success: All goal conditions met.")
#         return True
#     except KeyError as e:
#         print(f"  ❌ FAILED: Error checking state. Invalid object or property in goal: {e}")
#         return False

# # -------------------------
# # Caching & Logging
# # -------------------------
# def load_plan_cache():
#     if os.path.exists(PLAN_CACHE_FILE):
#         try:
#             with open(PLAN_CACHE_FILE, 'r') as f:
#                 return json.load(f)
#         except json.JSONDecodeError:
#             print("Warning: Plan cache corrupted. Starting fresh.")
#             return {}
#     return {}

# def save_plan_cache(cache_data):
#     try:
#         with open(PLAN_CACHE_FILE, 'w') as f:
#             json.dump(cache_data, f, indent=2)
#     except IOError as e:
#         print(f"Error saving plan cache: {e}")

# def append_feedback_log(entry: dict):
#     with open(FEEDBACK_JSONL, 'a') as f:
#         f.write(json.dumps(entry) + "\n")

# def write_metrics_csv(summary_rows):
#     header = ["timestamp", "task", "method", "iteration", "plan_length", "attempt_time_seconds", "success", "failure_reason"]
#     write_header = not os.path.exists(METRICS_CSV)
#     with open(METRICS_CSV, 'a', newline='') as f:
#         writer = csv.writer(f)
#         if write_header:
#             writer.writerow(header)
#         for r in summary_rows:
#             writer.writerow([r.get(h, "") for h in header])

# # -------------------------
# # Main feedback loop (improved)
# # -------------------------
# def run_feedback_loop(ontology_path, user_task, method_label="rag+llm"):
#     try:
#         env = KitchenEnvironment(ontology_path)
#     except Exception as e:
#         print(f"Fatal Error: {e}")
#         return

#     initial_hash = env.get_initial_state_hash()
#     plan_cache = load_plan_cache()
#     cached = plan_cache.get(user_task, {}).get(initial_hash)

#     # --- Cached plan execution ---
#     if cached:
#         print(f"⚡️ matched saved state ({initial_hash[:8]}...). Using cached plan.")
#         cached_plan = cached.get("plan", [])
#         cached_goal = cached.get("goal")
        
#         plan_failed = False
#         for action in cached_plan:
#             res = env.execute_action(action)
#             time.sleep(0.1)
#             if res["status"] == "Error":
#                 print(f"⚠️ Cached plan failed: {res['message']}. Re-planning...")
#                 plan_failed = True
#                 break
        
#         if not plan_failed and check_goal_achieved(cached_goal, env.state):
#             print("\n🎉🎉🎉 SUCCEEDED with cached plan. 🎉🎉🎉")
#             # Log success metric for cached run
#             metrics_rows = [{
#                 "timestamp": datetime.datetime.now(timezone.utc).isoformat(),
#                 "task": user_task,
#                 "method": method_label + "_cached",
#                 "iteration": 1,
#                 "plan_length": len(cached_plan),
#                 "attempt_time_seconds": 0.0, # Cached, time not relevant
#                 "success": True,
#                 "failure_reason": None
#             }]
#             write_metrics_csv(metrics_rows)
#             return # Task complete
#         else:
#             # Cached plan failed, reset env to retry from scratch
#             print("Cached plan failed or goal not met. Resetting environment and starting fresh.")
#             try:
#                 env = KitchenEnvironment(ontology_path)
#             except Exception as e:
#                 print(f"Fatal Error: {e}")
#                 return

#     # --- State for feedback loop ---
#     max_retries = 30
#     metrics_rows = []
    
#     # State that persists across loop attempts
#     last_error = None
#     last_failed_action = None
#     last_plan_text = ""
#     last_trace_text = ""
#     defined_goal = None

#     for attempt in range(1, max_retries + 1):
#         iter_start = time.time()
#         iter_record = {
#             "timestamp": datetime.datetime.now(timezone.utc).isoformat(),
#             "task": user_task,
#             "method": method_label,
#             "iteration": attempt,
#             "success": False,
#             "world_state_hash": env.get_current_state_hash()
#         }

#         print(f"\n--- Starting Attempt {attempt} / {max_retries} ---")

#         # 1️⃣ Generate a plan (ALWAYS)
#         #    This is the *only* place we call the LLM.
        
#         system_prompt = BASE_SYSTEM_PROMPT.format(world_state_ontology=env.get_world_state_text())

#         if last_error:
#             # This is a correction attempt
#             correction_prompt = f"""
# Previous plan failed.
# Failed Action: {last_failed_action}
# Error Message: {last_error}

# Previous Execution Trace:
# {last_trace_text}

# Full Previous Plan:
# {last_plan_text}

# Current World State:
# {json.dumps(env.state, indent=2)[:1200]}

# Generate a **corrected plan** that:
# 1. Fixes the issue and continues the task logically.
# 2. If the robot already holds an object, first put it down before picking another.
# 3. Avoid repeating failed actions.
# 4. Always ensure spatial consistency (move near an object before interacting).

# Original goal: {user_task}
# """
#             user_prompt = correction_prompt
#         else:
#             # This is the first attempt
#             user_prompt = user_task

#         llm_resp = get_llm_response(system_prompt, user_prompt)
#         if not llm_resp:
#             print("❌ LLM call failed (no response), retrying.")
#             last_error = "LLM call failed (no response)."
#             last_failed_action = None
#             last_plan_text = ""
#             last_trace_text = ""
#             continue # Go to next attempt

#         # Parse the new plan and goal.
#         # Only overwrite the goal on the first attempt, or if a new one is provided.
#         # This prevents a bad correction from wiping out the original goal.
#         parsed_goal = parse_goal_state(llm_resp)
#         if attempt == 1 or (parsed_goal and parsed_goal != "Impossible"):
#             defined_goal = parsed_goal
        
#         current_plan = parse_plan(llm_resp)
#         last_plan_text = "\n".join([f"{i+1}. {a}" for i, a in enumerate(current_plan)]) # Save for next loop

#         if defined_goal == "Impossible":
#             print("\n🛑 LLM reported task as IMPOSSIBLE. Stopping.")
#             iter_record["failure_reason"] = "LLM reported impossible"
#             metrics_rows.append(iter_record)
#             break

#         if not current_plan:
#             print("⚠️ LLM did not generate a parseable plan, retrying.")
#             last_error = "LLM did not generate a parseable plan."
#             last_failed_action = None
#             last_trace_text = "" # No trace to show
#             metrics_rows.append(iter_record)
#             append_feedback_log({**iter_record, "plan": [], "trace": []})
#             continue # Go to next attempt

#         # 2️⃣ Execute plan
#         print(f"--- Executing Plan (Attempt {attempt}) ---")
#         plan_failed = False
#         trace_data = []
        
#         # Clear errors from *last* run
#         last_error = None 
#         last_failed_action = None

#         for action in current_plan:
#             res = env.execute_action(action)
#             trace_data.append({"action": action, "result": res})
#             time.sleep(0.1)

#             if res["status"] == "Error":
#                 print(f"  ❌ FAILED: {res['message']}")
#                 last_error = res["message"]
#                 last_failed_action = action
#                 plan_failed = True
#                 break
#             else:
#                 print(f"  ✅ {res['message']}")
        
#         # Store the trace for the *next* loop's prompt
#         last_trace_text = "\n".join(
#             [f"{i+1}. {step['action']} → {step['result']['message']}" for i, step in enumerate(trace_data)]
#         )

#         # 3️⃣ Verify goal
#         if not plan_failed:
#             if check_goal_achieved(defined_goal, env.state):
#                 print(f"\n🎉🎉🎉 SUCCEEDED ON ATTEMPT {attempt} 🎉🎉🎉")
#                 for i, step in enumerate(current_plan, 1):
#                     print(f"  {i}. {step}")
                
#                 iter_record["success"] = True
#                 plan_cache.setdefault(user_task, {})[initial_hash] = {
#                     "plan": current_plan, "goal": defined_goal
#                 }
#                 save_plan_cache(plan_cache)
#                 metrics_rows.append(iter_record)
#                 break # SUCCESS! Exit the loop.
#             else:
#                 print("⚠️ Plan executed but goal verification failed.")
#                 last_error = "Plan executed but goal verification failed."
#                 plan_failed = True

#         # 4️⃣ Handle Failure (if plan_failed is True)
#         if plan_failed:
#             print(f"⚠️ Attempt {attempt} failed ({last_error}).")

#             # 🔧 Recovery: if holding something and failure is “already holding” → put down object
#             #    This is *environment* recovery, not plan generation
#             if "already holds" in (last_error or "").lower():
#                 held_obj = env.state.get("robot", {}).get("holding")
#                 if held_obj:
#                     # NOTE: Your original code used "put_down", which is not an allowed action.
#                     # I am changing this to "put_on(held_obj, 'kitchen.counter-1')" as a default.
#                     # You may need to change 'kitchen.counter-1' to a valid surface ID.
#                     default_surface = "kitchen.counter-1" # <-- ! CHECK THIS ID !
#                     print(f"🪄 Recovery: Robot is holding {held_obj}. Inserting put_on({held_obj}, {default_surface}) before retry.")
#                     # We must first map to the counter
#                     env.execute_action(f"Maps_to_obj({default_surface})") 
#                     # Then put the object down
#                     rec_res = env.execute_action(f"put_on({held_obj}, {default_surface})")
#                     if rec_res["status"] == "Success":
#                         env.state["robot"]["holding"] = None
#                         print("   Recovery successful.")
#                     else:
#                         print(f"   Recovery FAILED: {rec_res['message']}. Retrying anyway.")

#         # 5️⃣ Log metrics and continue to next attempt
#         iter_record["attempt_time_seconds"] = round(time.time() - iter_start, 2)
#         iter_record["failure_reason"] = last_error if not iter_record["success"] else None
#         iter_record["plan_length"] = len(current_plan)
#         metrics_rows.append(iter_record)
#         append_feedback_log({**iter_record, "plan": current_plan, "trace": trace_data})

#         if attempt == max_retries and not iter_record["success"]:
#             print("\n😭 TASK FAILED after max attempts.")
#             for line in last_trace_text.splitlines():
#                 print(line)

#     # Write all metrics at the very end
#     write_metrics_csv(metrics_rows)



# if __name__ == "__main__":
#     # --- IMPORTANT: Make sure this path is correct ---
#     ONTOLOGY_FILE = "ontology/ontology_kitchen_large.json"

#     # Try a simple task
#     user_task_input = "make a sandwich with bread, and apple"
#     run_feedback_loop(ONTOLOGY_FILE, user_task_input, method_label="rag+llm_v2")
