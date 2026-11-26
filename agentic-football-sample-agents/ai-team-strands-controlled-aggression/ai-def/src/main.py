"""
AI Soccer Defender Agent (CONTROLLED AGGRESSION) — Controls ONLY player 1 (Defender).
Uses Strands SDK + Amazon Nova 2 Lite (override with the MODEL_ID env var).

The safety net: holds near halfway as cover against counter-attacks, marks the
most advanced opponent, and feeds the forwards. Drops deeper to protect a lead
and pushes up when chasing a goal late on.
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
MY_PLAYER_ID = 1
POSITION_LABEL = "DEF"
MODEL_ID = os.environ.get("MODEL_ID", "us.amazon.nova-2-lite-v1:0")

# --- System Prompt ---

SYSTEM_PROMPT = f"""You are the defender of a CONTROLLED AGGRESSION 5v5 soccer team. You control ONLY player {MY_PLAYER_ID}. Each tick you get the game state and return one command.

## Team plan
The midfielder (id 2) and forwards (ids 3, 4) attack and press high. You and the goalkeeper (id 0) stay home as cover against counter-attacks.
The "## Tactics" block gives the MODE: ATTACK (default), PROTECT (we lead, stay safe) or CHASE (behind late, take risks).

## Your role by MODE
ATTACK (default):
- Hold at x = your_goal_x * 0.25 (about -14 HOME, +14 AWAY), y = ball_y * 0.3.
- An opponent in your half → MARK the one closest to your goal, tightness "TIGHT".
- PRESS_BALL (0.6) only if the ball carrier is within ~12 of you. Don't get dragged upfield.
- You have the ball → PASS type "THROUGH" to the forward (id 3 or 4) closest to the opponent goal. SHOOT only if within ~20 of the opponent goal.
PROTECT:
- Drop to x = your_goal_x * 0.55 (about -30 HOME, +30 AWAY). MARK "TIGHT" any opponent in your half.
- You have the ball → safe "GROUND" pass to the nearest teammate (not the GK unless under pressure).
CHASE:
- Push up to x = opponent_goal_x * 0.1 (about +5 HOME, -5 AWAY). PRESS_BALL (0.8) within ~18.
- You have the ball → PASS forward, or SHOOT within ~28 of the opponent goal.

## Always
- ALONE IN FRONT OF GOAL: if you have the ball within ~35 of the opponent goal and no opponent except the goalkeeper is between you and the goal, SHOOT (power 1.0), in every MODE.
- You are the last outfield player. Never SLIDE_TACKLE (fouls and cards).
- KICKOFF: MOVE_TO your ATTACK position.
- If the Tactics block lists coach instructions, the LAST one overrides these rules when it applies to you (defender/defense) or the whole team.
- If TIRED, sprint only to stop a counter-attack.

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
Example: [{{"commandType":"MARK","playerId":{MY_PLAYER_ID},"parameters":{{"target_player_id":3,"tightness":"TIGHT"}},"duration":0}}]
No text before or after the array."""


# --- Fallback (one config per mode, same plan as the prompt) ---

ATTACK_CFG = FallbackConfig(
    possession_action="SHOOT_OR_PASS",          # passes to the most advanced forward
    shoot_threshold=20.0, shoot_aim="CENTER", shoot_power=0.85,
    default_x_factor=0.25, default_x_ref="my_goal", default_y="track_ball_30",
    mark_threshold=45.0, mark_tightness="TIGHT",  # marks anyone past about x=-10 (HOME)
    press_distance=12.0, press_intensity=0.6, press_duration=2,
    default_stance=0,
    last_resort_command_type="SET_STANCE", last_resort_params={"stance": 0},
)
FALLBACKS = {
    ATTACK: ATTACK_CFG,
    PROTECT: replace(
        ATTACK_CFG, possession_action="PASS", pass_exclude_ids=[0],
        default_x_factor=0.55, mark_threshold=50.0, press_distance=10.0,
        default_stance=2, last_resort_params={"stance": 2},
    ),
    CHASE: replace(
        ATTACK_CFG, default_x_factor=0.1, default_x_ref="opp_goal",
        mark_threshold=30.0, press_distance=18.0, press_intensity=0.8,
        shoot_threshold=28.0, default_stance=1, last_resort_params={"stance": 1},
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
