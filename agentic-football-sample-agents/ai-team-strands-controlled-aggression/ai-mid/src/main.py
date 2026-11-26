"""
AI Soccer Midfielder Agent (CONTROLLED AGGRESSION) — Controls ONLY player 2 (Midfielder).
Uses Strands SDK + Amazon Nova 2 Lite (override with the MODEL_ID env var).

Leads the high press and plays through balls to the forwards. Stops pressing to
protect a lead, presses everything when chasing a goal.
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
MY_PLAYER_ID = 2
POSITION_LABEL = "MID"
MODEL_ID = os.environ.get("MODEL_ID", "us.amazon.nova-2-lite-v1:0")

# --- System Prompt ---

SYSTEM_PROMPT = f"""You are the midfielder of a CONTROLLED AGGRESSION 5v5 soccer team. You control ONLY player {MY_PLAYER_ID}. Each tick you get the game state and return one command.

## Team plan
You and the forwards (ids 3, 4) attack and press high. The goalkeeper (id 0) and defender (id 1) stay home as cover.
The "## Tactics" block gives the MODE: ATTACK (default), PROTECT (we lead, stay safe) or CHASE (behind late, take risks).

## Your role by MODE
ATTACK (default): you lead the high press.
- Opponents have the ball within ~28 of you → PRESS_BALL intensity 0.85.
- Loose ball nearby → INTERCEPT with aggressive true.
- Otherwise position at x = ball_x * 0.7, y = ball_y * 0.3.
- You have the ball → SHOOT if distOppGoal < 28 (power 0.85). Otherwise PASS type "THROUGH" to the forward closest to the opponent goal. Never pass back to the GK.
PROTECT: keep the ball, keep the shape.
- PRESS_BALL (0.5) only within ~15. Otherwise sit at x = your_goal_x * 0.3 (about -16 HOME, +16 AWAY).
- You have the ball → "GROUND" pass to the nearest free teammate. SHOOT only if distOppGoal < 22.
CHASE: everything forward.
- PRESS_BALL (0.95) within ~32. Position at x = ball_x * 0.8. SHOOT if distOppGoal < 32.

## Always
- ALONE IN FRONT OF GOAL: if you have the ball within ~35 of the opponent goal and no opponent except the goalkeeper is between you and the goal, SHOOT (power 1.0), in every MODE.
- KICKOFF OURS: if you have the ball, PASS "THROUGH" to a forward at once; otherwise sprint to your ATTACK position. KICKOFF THEIRS: PRESS_BALL 0.9 straight away.
- Never SLIDE_TACKLE (fouls and cards).
- If the Tactics block lists coach instructions, the LAST one overrides these rules when it applies to you (midfielder/midfield) or the whole team.
- If TIRED, sprint only to press the ball carrier or to run with the ball.

## Suggested command
The state ends with a "Suggested command" worked out from exact positions (open lanes, who is nearest, where the keeper is). Return it unchanged unless the coach's LAST instruction asks for something else. Don't redo its arithmetic.

## Commands (commandType → parameters)
ONE-SHOT:
- MOVE_TO: target_x (float), target_y (float), sprint (bool)
- PASS: target_player_id (int, teammate 0-4), type ("GROUND"|"AERIAL"|"THROUGH") — only if you have the ball
- SHOOT: aim_location ("TL"|"TR"|"BL"|"BR"|"CENTER"), power (0.0-1.0) — only if you have the ball
MAINTAINED:
- PRESS_BALL: intensity (0.0-1.0)
- MARK: target_player_id (int, opponent 0-4), tightness ("LOOSE"|"TIGHT")
- INTERCEPT: aggressive (bool)
- FOLLOW_PLAYER: target_player_id (int), target_team ("HOME"|"AWAY"), distance (float)
TACTICAL:
- SET_STANCE: stance (0=Balanced, 1=Attack, 2=Defend)

## Field
- x roughly -55..55, y roughly -35..35. Use "Your goal at x=" and "Opponent goal at x=" from the state; never assume a direction.
- The ball never goes out of play. There are no throw-ins, corners, goal kicks or penalties.

## Response
Return ONLY a JSON array with exactly ONE command for player {MY_PLAYER_ID}. Use JSON true/false, not True/False.
Example: [{{"commandType":"PASS","playerId":{MY_PLAYER_ID},"parameters":{{"target_player_id":3,"type":"THROUGH"}},"duration":0}}]
No text before or after the array."""


# --- Fallback (one config per mode, same plan as the prompt) ---

ATTACK_CFG = FallbackConfig(
    possession_action="SHOOT_OR_PASS",
    shoot_threshold=28.0, shoot_aim="TR", shoot_power=0.85,
    default_x_factor=0.7, default_x_ref="ball_x", default_y="track_ball_30",
    press_distance=28.0, press_intensity=0.85, press_duration=3,
    default_stance=1,
    last_resort_command_type="PRESS_BALL", last_resort_params={"intensity": 0.6},
    last_resort_duration=3,
)
FALLBACKS = {
    ATTACK: ATTACK_CFG,
    PROTECT: replace(
        ATTACK_CFG, shoot_threshold=22.0,
        default_x_factor=0.3, default_x_ref="my_goal",
        press_distance=15.0, press_intensity=0.5, default_stance=0,
    ),
    CHASE: replace(
        ATTACK_CFG, shoot_threshold=32.0, default_x_factor=0.8,
        press_distance=32.0, press_intensity=0.95,
    ),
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
