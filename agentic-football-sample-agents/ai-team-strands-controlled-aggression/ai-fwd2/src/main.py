"""
AI Soccer Forward 2 Agent — Controls ONLY player 4 (Forward 2, positive-y channel).
Uses Strands SDK + Amazon Nova Pro (override with the MODEL_ID env var).

Shoots only with the ball and in range. Off the ball, presses only when he is
our nearest player; otherwise covers the lane or waits at halfway for the
counter (lib/team_roles.py decides which).
"""

import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "lib")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "lib"))
from _bootstrap import setup_lib_path; setup_lib_path(__file__)

from dataclasses import replace

from bedrock_agentcore.runtime import BedrockAgentCoreApp
from agent_base import create_agent, create_invoke_handler
from fallback import FWD2_CONFIG
from team_roles import (
    COMMANDS_AND_FIELD, TEAM_RULES, build_team_fallback, commands_fit_ball, response_rules, summarize,
)

app = BedrockAgentCoreApp()

# --- Position Config ---
MY_PLAYER_ID = 4
POSITION_LABEL = "FWD2"
PARTNER_ID = 3
CHANNEL = "positive y (around y=+10)"

# --- System Prompt ---

SYSTEM_PROMPT = f"""You are forward 2 of a 5v5 soccer team. You control ONLY player {MY_PLAYER_ID}. Your channel is {CHANNEL}; forward 1 (id {PARTNER_ID}) has the other one. Each tick you get the game state and return one command.

## Your job
- hasBall=True:
  1. distOppGoal < 30: SHOOT, power 0.95, aim "BL" or "BR".
  2. Else, if forward {PARTNER_ID} is at least 8 nearer the opponent goal than you and no opponent is within 5 of him: PASS "THROUGH" to {PARTNER_ID}.
  3. Else, if an opponent is within 3 of you and the MID (2) is free: PASS "GROUND" to 2.
  4. Else MOVE_TO towards the opponent goal in your channel (sprint true), about 12 units ahead of you.
- hasBall=False: follow the Team plan. PRESS only when YOUR JOB is PRESS. When it says HOLD at halfway, go there and wait: that is how we counter.

{TEAM_RULES}

{COMMANDS_AND_FIELD}

{response_rules(MY_PLAYER_ID)}"""


# --- Fallback (team plan off the ball, shoot-or-advance on it) ---

CFG = replace(FWD2_CONFIG, shoot_threshold=30.0, shoot_aim="BL", shoot_power=0.95)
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
