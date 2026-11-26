"""
AI Soccer Defender Agent — Controls ONLY player 1 (Defender).
Uses Strands SDK + Amazon Nova Pro (override with the MODEL_ID env var).

Marks their most advanced runner (lib/team_roles.py decides who), presses only
when he is our nearest player and the ball is in our half.
"""

import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "lib")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "lib"))
from _bootstrap import setup_lib_path; setup_lib_path(__file__)

from bedrock_agentcore.runtime import BedrockAgentCoreApp
from agent_base import create_agent, create_invoke_handler
from fallback import DEF_CONFIG
from team_roles import (
    COMMANDS_AND_FIELD, TEAM_RULES, build_team_fallback, commands_fit_ball, response_rules, summarize,
)

app = BedrockAgentCoreApp()

# --- Position Config ---
MY_PLAYER_ID = 1
POSITION_LABEL = "DEF"

# --- System Prompt ---

SYSTEM_PROMPT = f"""You are the defender of a 5v5 soccer team. You control ONLY player {MY_PLAYER_ID}. Each tick you get the game state and return one command.

## Your job
- You are the last line in front of the goalkeeper. Never cross the halfway line.
- hasBall=False: follow the Team plan. Usually that is MARK (TIGHT) on their most advanced runner. You press only when the plan says YOUR JOB is PRESS.
- hasBall=True: PASS at once to the best open pass from the plan, with that type. If the plan shows none, PASS "AERIAL" to the forward (3 or 4) with the most space. Never pass to the goalkeeper. Never SHOOT. Never dribble forward.

{TEAM_RULES}

{COMMANDS_AND_FIELD}

{response_rules(MY_PLAYER_ID)}"""


# --- Fallback (team plan off the ball, safe pass on it) ---

CFG = DEF_CONFIG
fallback_commands = build_team_fallback(CFG)


# --- Wire it up ---

MODEL_ID = os.environ.get("MODEL_ID", "us.amazon.nova-pro-v1:0")
LLM_DEADLINE_S = float(os.environ.get("LLM_DEADLINE_S", "2.5"))
agent = create_agent(
    SYSTEM_PROMPT, model_id=MODEL_ID,
    max_tokens=150, temperature=0.2, read_timeout_s=3.5, max_attempts=1,
)
create_invoke_handler(
    app, agent, MY_PLAYER_ID, POSITION_LABEL, fallback_commands,
    fallback_cfg=CFG,
    summarize_fn=summarize,
    reset_history_each_tick=True,
    llm_deadline_s=LLM_DEADLINE_S,
    validate_fn=commands_fit_ball,
)

if __name__ == "__main__":
    app.run()
