"""
AI Soccer Midfielder Agent — Controls ONLY player 2 (Midfielder).
Uses Strands SDK + Amazon Nova Pro (override with the MODEL_ID env var).

Links defence and attack. Off the ball he presses only when he is our nearest
player, otherwise marks the runner the DEF isn't covering (lib/team_roles.py).
"""

import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "lib")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "lib"))
from _bootstrap import setup_lib_path; setup_lib_path(__file__)

from dataclasses import replace

from bedrock_agentcore.runtime import BedrockAgentCoreApp
from agent_base import create_agent, create_invoke_handler
from fallback import MID_CONFIG
from team_roles import (
    COMMANDS_AND_FIELD, TEAM_RULES, build_team_fallback, commands_fit_ball, response_rules, summarize,
)

app = BedrockAgentCoreApp()

# --- Position Config ---
MY_PLAYER_ID = 2
POSITION_LABEL = "MID"

# --- System Prompt ---

SYSTEM_PROMPT = f"""You are the midfielder of a 5v5 soccer team. You control ONLY player {MY_PLAYER_ID}. Each tick you get the game state and return one command.

## Your job
- hasBall=False: follow the Team plan. You press only when YOUR JOB is PRESS. Otherwise you usually MARK their runner the defender isn't covering, so their midfielder never gets a free run at our goal.
- hasBall=True:
  1. distOppGoal < 25 and no opponent except their GK (P0) within 4 of you: SHOOT, power 0.9, aim "BL" or "BR".
  2. Else PASS "THROUGH" to the forward (3 or 4) who is nearer the opponent goal than you and has no opponent within 5 of him.
  3. Else, if an opponent is within 4 of you, PASS "GROUND" to the DEF (1).
  4. Else MOVE_TO 10 units towards the opponent goal (sprint true).

{TEAM_RULES}

{COMMANDS_AND_FIELD}

{response_rules(MY_PLAYER_ID)}"""


# --- Fallback (team plan off the ball, shoot-or-pass on it) ---

CFG = replace(MID_CONFIG, shoot_threshold=25.0, shoot_aim="BR", shoot_power=0.9)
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
