"""
AI Soccer Goalkeeper Agent — Controls ONLY player 0 (Goalkeeper).
Uses Strands SDK + Amazon Nova Pro (override with the MODEL_ID env var).

Off the ball the team plan (lib/team_roles.py) keeps him between the ball and
the goal; on the ball the LLM picks the distribution.
"""

import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "lib")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "lib"))
from _bootstrap import setup_lib_path; setup_lib_path(__file__)

from dataclasses import replace

from bedrock_agentcore.runtime import BedrockAgentCoreApp
from agent_base import create_agent, create_invoke_handler
from fallback import GK_CONFIG
from team_roles import (
    COMMANDS_AND_FIELD, TEAM_RULES, build_team_fallback, commands_fit_ball, response_rules, summarize,
)

app = BedrockAgentCoreApp()

# --- Position Config ---
MY_PLAYER_ID = 0
POSITION_LABEL = "GK"

# --- System Prompt ---

SYSTEM_PROMPT = f"""You are the goalkeeper of a 5v5 soccer team. You control ONLY player {MY_PLAYER_ID}. Each tick you get the game state and return one command.

## Your job
- hasBall=True: GK_DISTRIBUTE at once. THROW to the DEF (1) or MID (2) when no opponent is within 6 of him; otherwise KICK to the forward (3 or 4) with the most space around him.
- hasBall=False: follow the Team plan. Stay between the ball and the centre of your goal, never more than 12 out from your goal line.
- Never sprint unless YOUR JOB is CHASE.

{TEAM_RULES}

{COMMANDS_AND_FIELD}

{response_rules(MY_PLAYER_ID)}"""


# --- Fallback (team plan off the ball, GK distribution on it) ---

CFG = replace(GK_CONFIG, distribute_method="THROW", distribute_target="nearest")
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
