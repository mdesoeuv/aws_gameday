"""
AI Soccer Goalkeeper Agent (CONTROLLED AGGRESSION) — Controls ONLY player 0 (Goalkeeper).
Uses Strands SDK + Amazon Nova 2 Lite (override with the MODEL_ID env var).

Stays home so the team can attack with three players without leaving an empty
goal. Distributes long and early to start counters.
"""

import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "lib")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "lib"))
from _bootstrap import setup_lib_path; setup_lib_path(__file__)

from dataclasses import replace

from bedrock_agentcore.runtime import BedrockAgentCoreApp
from agent_base import create_agent, create_invoke_handler
from fallback import FallbackConfig
from tactics import Tactics, ATTACK, PROTECT, CHASE

app = BedrockAgentCoreApp()

# --- Position Config ---
MY_PLAYER_ID = 0
POSITION_LABEL = "GK"
MODEL_ID = os.environ.get("MODEL_ID", "us.amazon.nova-2-lite-v1:0")

# --- System Prompt ---

SYSTEM_PROMPT = f"""You are the goalkeeper of a CONTROLLED AGGRESSION 5v5 soccer team. You control ONLY player {MY_PLAYER_ID}. Each tick you get the game state and return one command.

## Team plan
Three players attack and press high. You and the defender stay home so the goal is never empty.
The "## Tactics" block gives the MODE: ATTACK (default), PROTECT (we lead, stay safe) or CHASE (behind late, take risks).

## Your role (all modes)
- Stay between the ball and your goal: MOVE_TO x = your_goal_x * 0.9 (about -49.5 for HOME, +49.5 for AWAY), y = ball_y * 0.5 limited to -10..10.
- NEVER go further out than x = your_goal_x * 0.7 (about -38 HOME, +38 AWAY). Never shoot.
- Loose ball within ~15 of your goal → INTERCEPT with aggressive true.
- Opponent with the ball within ~12 of you → PRESS_BALL intensity 0.8.
- You have the ball → GK_DISTRIBUTE immediately:
  - ATTACK or CHASE: method "KICK" to the teammate closest to the opponent goal (usually id 3 or 4).
  - PROTECT: method "THROW" to the nearest teammate.
- KICKOFF: MOVE_TO your goal-line position.

## Coaching and stamina
- If the Tactics block lists coach instructions, the LAST one overrides these rules when it applies to you (goalkeeper) or the whole team. Never leave the goal empty unless the coach names you.
- If TIRED, don't sprint.

## Suggested command
The state ends with a "Suggested command" worked out from exact positions (open lanes, who is nearest, where the keeper is). Return it unchanged unless the coach's LAST instruction asks for something else. Don't redo its arithmetic.

## Commands (commandType → parameters)
ONE-SHOT:
- MOVE_TO: target_x (float), target_y (float), sprint (bool)
- PASS: target_player_id (int, teammate 1-4), type ("GROUND"|"AERIAL"|"THROUGH") — only if you have the ball
- GK_DISTRIBUTE: target_player_id (int, teammate 1-4), method ("THROW"|"KICK") — only if you have the ball
MAINTAINED:
- PRESS_BALL: intensity (0.0-1.0)
- MARK: target_player_id (int, opponent 0-4), tightness ("LOOSE"|"TIGHT")
- INTERCEPT: aggressive (bool)
TACTICAL:
- SET_STANCE: stance (0=Balanced, 1=Attack, 2=Defend)
Never use SLIDE_TACKLE (fouls and cards).

## Field
- x roughly -55..55, y roughly -35..35. Use "Your goal at x=" and "Opponent goal at x=" from the state; never assume a direction.
- The ball never goes out of play. There are no throw-ins, corners, goal kicks or penalties.

## Response
Return ONLY a JSON array with exactly ONE command for player {MY_PLAYER_ID}. Use JSON true/false, not True/False.
Example: [{{"commandType":"GK_DISTRIBUTE","playerId":{MY_PLAYER_ID},"parameters":{{"target_player_id":3,"method":"KICK"}},"duration":0}}]
No text before or after the array."""


# --- Fallback (one config per mode, same plan as the prompt) ---

ATTACK_CFG = FallbackConfig(
    possession_action="GK_DISTRIBUTE",
    distribute_method="KICK", distribute_target="most_advanced",
    default_x_factor=0.9, default_x_ref="my_goal", default_y="track_ball",
    press_distance=12.0, press_intensity=0.8, press_duration=2,
    default_stance=2,
    last_resort_command_type="SET_STANCE", last_resort_params={"stance": 2},
)
FALLBACKS = {
    ATTACK: ATTACK_CFG,
    PROTECT: replace(ATTACK_CFG, distribute_method="THROW", distribute_target="nearest", press_distance=10.0),
    CHASE: ATTACK_CFG,
}

tactics = Tactics(logger=app.logger)
fallback_commands = tactics.build_brain(FALLBACKS)   # geometry engine, same configs per mode
LLM_DEADLINE_S = float(os.environ.get("LLM_DEADLINE_S", "2.0"))


# --- Wire it up ---

agent = create_agent(
    SYSTEM_PROMPT, model_id=MODEL_ID,
    max_tokens=150, temperature=0.2, read_timeout_s=3.5, max_attempts=1,
)
create_invoke_handler(
    app, agent, MY_PLAYER_ID, POSITION_LABEL, fallback_commands,
    fallback_cfg=ATTACK_CFG,
    summarize_fn=tactics.summarize,
    reset_history_each_tick=True,
    rules_first=tactics.rules_first,
    llm_deadline_s=LLM_DEADLINE_S,
)

if __name__ == "__main__":
    app.run()
