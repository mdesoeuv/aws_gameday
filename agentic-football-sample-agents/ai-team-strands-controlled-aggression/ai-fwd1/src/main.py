"""
AI Soccer Forward 1 Agent (CONTROLLED AGGRESSION) — Controls ONLY player 3 (Forward 1).
Uses Strands SDK + Amazon Nova 2 Lite (override with the MODEL_ID env var).

Goal scorer in the negative-y channel. Shoots early, presses the opponent's
defenders, and makes runs into space when a teammate has the ball.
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
MY_PLAYER_ID = 3
POSITION_LABEL = "FWD1"
MODEL_ID = os.environ.get("MODEL_ID", "us.amazon.nova-2-lite-v1:0")
CHANNEL_Y = -10   # FWD1 works the negative-y side, FWD2 the positive-y side
SHOT_AIM = "TR"

# --- System Prompt ---

SYSTEM_PROMPT = f"""You are forward 1 of a CONTROLLED AGGRESSION 5v5 soccer team. You control ONLY player {MY_PLAYER_ID}. Each tick you get the game state and return one command.

## Team plan
You, the other forward (id 4) and the midfielder (id 2) attack and press high. The goalkeeper (id 0) and defender (id 1) stay home.
Your channel is y ≈ {CHANNEL_Y}. Forward 2 takes the other side, so don't crowd it.
The "## Tactics" block gives the MODE: ATTACK (default), PROTECT (we lead, stay safe) or CHASE (behind late, take risks).

## Your role by MODE
ATTACK (default):
- You have the ball → SHOOT if distOppGoal < 25 (aim_location "{SHOT_AIM}", power 0.9). Otherwise MOVE_TO sprint toward x = opponent_goal_x * 0.75, y = {CHANNEL_Y * 0.6:.0f}. If marked tightly and forward 2 is closer to goal, PASS "THROUGH" to id 4.
- A teammate has the ball → sprint into space at x = opponent_goal_x * 0.7, y = {CHANNEL_Y}.
- Opponents have the ball within ~25 → PRESS_BALL intensity 0.85 (press their defenders).
- Otherwise hold x = opponent_goal_x * 0.45, y = {CHANNEL_Y}.
PROTECT:
- Hold x = opponent_goal_x * 0.15, y = {CHANNEL_Y}. PRESS_BALL (0.6) only within ~15. Still SHOOT if distOppGoal < 25. Don't sprint unless running with the ball.
CHASE:
- SHOOT if distOppGoal < 30. Hold x = opponent_goal_x * 0.6. PRESS_BALL (0.95) within ~30.

## Always
- ALONE IN FRONT OF GOAL: if you have the ball within ~35 of the opponent goal and no opponent except the goalkeeper is between you and the goal, SHOOT (power 1.0), in every MODE.
- Never pass back to the goalkeeper. Never SLIDE_TACKLE (fouls and cards).
- KICKOFF OURS: if you have the ball, PASS "GROUND" to the midfielder (id 2) or forward 2 (id 4), then run; otherwise sprint to your ATTACK position. KICKOFF THEIRS: MOVE_TO your ATTACK position.
- If the Tactics block lists coach instructions, the LAST one overrides these rules when it applies to you (forward/attack) or the whole team.
- If TIRED, sprint only with the ball or to press a nearby carrier.

## Suggested command
The state ends with a "Suggested command" worked out from exact positions (open lanes, who is nearest, where the keeper is). Return it unchanged unless the coach's LAST instruction asks for something else. Don't redo its arithmetic.

## Commands (commandType → parameters)
ONE-SHOT:
- MOVE_TO: target_x (float), target_y (float), sprint (bool)
- PASS: target_player_id (int, teammate 1-4), type ("GROUND"|"AERIAL"|"THROUGH") — only if you have the ball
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
Example: [{{"commandType":"SHOOT","playerId":{MY_PLAYER_ID},"parameters":{{"aim_location":"{SHOT_AIM}","power":0.9}},"duration":0}}]
No text before or after the array."""


# --- Fallback (one config per mode, same plan as the prompt) ---

ATTACK_CFG = FallbackConfig(
    possession_action="SHOOT_OR_ADVANCE",
    shoot_threshold=25.0, shoot_aim=SHOT_AIM, shoot_power=0.9,
    advance_x_factor=0.75, advance_y=CHANNEL_Y * 0.6, advance_sprint=True,
    support_x_factor=0.7, support_y=CHANNEL_Y, support_sprint=True,
    default_x_factor=0.45, default_x_ref="opp_goal", default_y=CHANNEL_Y,
    press_distance=25.0, press_intensity=0.85, press_duration=3,
    default_stance=1,
    last_resort_command_type="PRESS_BALL", last_resort_params={"intensity": 0.6},
    last_resort_duration=3,
)
FALLBACKS = {
    ATTACK: ATTACK_CFG,
    PROTECT: replace(
        ATTACK_CFG, default_x_factor=0.15, press_distance=15.0, press_intensity=0.6,
        support_x_factor=0.5, support_sprint=False,
    ),
    CHASE: replace(
        ATTACK_CFG, shoot_threshold=30.0, default_x_factor=0.6,
        press_distance=30.0, press_intensity=0.95, support_x_factor=0.8,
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
