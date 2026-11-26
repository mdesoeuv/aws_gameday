# AI Team (Strands) — Extremely Aggressive

Five AI agents that each control a single player in a 5v5 soccer match with an
**extremely aggressive** play style. Every player prioritizes attacking, the goalkeeper
plays as a bounded sweeper-keeper, and defensive behavior is minimized across all agents.

Built with [Strands Agents SDK](https://github.com/strands-agents/sdk-python) and deployed to
[Amazon Bedrock AgentCore](https://docs.aws.amazon.com/bedrock-agentcore/).

## Strategy

- **GK**: Bounded sweeper-keeper that protects the goal. x as a fraction of its goal x: 0.55 when we have the ball and it is safe, 0.75 neutral, 0.92 (nearly on the line) on danger. Danger = they have the ball in our half, or an opponent outfield player is within 25 units of our goal, or the ball is in our half moving toward our goal; it always beats sweeping. On danger the GK moves to the retreat x with y following the ball (clamped to ±6), or `SET_STANCE 2` once there. It only leaves to claim a loose ball or distribute when no opponent is within 20 units of the ball or our goal, then KICKs to the most advanced teammate. Constants are in `lib/team_roles_aggressive.py`
- **DEF**: Attacking defender — joins every attack but keeps a rest-defence position (halfway line or beyond) while we have the ball
- **MID**: Second striker — shoots first, passes forward only
- **FWD1**: Pure goal scorer on the channel y ≈ -10
- **FWD2**: Pure goal scorer on the channel y ≈ +10

## Architecture

```
agents/
├── lib/            # Shared library (single source of truth)
└── ai-team-strands-extremely-aggressive/
    ├── ai-gk/          # Goalkeeper  (player 0) — Nova 2 Lite
    ├── ai-def/         # Defender    (player 1) — Nova 2 Lite
    ├── ai-mid/         # Midfielder  (player 2) — Nova 2 Lite
    ├── ai-fwd1/        # Forward 1   (player 3) — Nova 2 Lite
    ├── ai-fwd2/        # Forward 2   (player 4) — Nova 2 Lite
    ├── deploy_all.py   # Build + deploy script
    └── README.md
```

## Quick Start

Prerequisites are the same as the balanced team (see ../ai-team-strands-balanced/README.md).

```bash
# Test a single agent
python3 ai-gk/test_local.py

# Deploy all 5 agents
AWS_DEFAULT_REGION=us-east-1 python deploy_all.py
```

## Behaviour

All values are mirrored by `teamId`: team 0 (HOME) attacks +x, team 1 (AWAY) attacks -x. Nothing is hard-coded to one side.

- **Team plan** (`lib/team_roles_aggressive.py`): the 2 closest outfield players press (never the GK), FWDs hold channels y = -10 / +10, MID is a second striker, DEF keeps rest defence, GK is a bounded sweeper. The state summary has a `YOUR JOB this tick` block with a suggested command. With `hasBall=false` the LLM returns it unchanged.
- **Shots**: `Shot hint` gives the corner opposite the keeper. An open goal (keeper more than 15 off his line, clear lane) or a one-on-one means `SHOOT` at power 1.0.
- **Kickoff**: with `playMode == "KICK_OFF"` and the ball, field players `PASS` `GROUND` to the nearest forward.
- **Stamina**: below 0.3 (or 30 if the payload uses 0-100) the player does not sprint unless chasing the ball.
- **Fouls**: `SLIDE_TACKLE` is allowed only for FWD/MID on the ball carrier within 5 units. The fallback never uses it.
- **Coaching**: the 3 latest `gameState.teamChat` messages appear in a `Coach` block, the last one is current.
- **Light memory** (`lib/light_memory.py`): last shot, last 3 orders and last seen keeper position, kept in process memory and cleared when `tick` goes backwards.
- **Distance to goal**: `distOppGoal` is now in the summary for all five roles.
- **Latency guards**: `max_tokens=150`, `temperature=0.2`, `read_timeout_s=3.5`, `max_attempts=1`, `llm_deadline_s=2.5`, history reset every tick. If the model is late, invalid, or returns a ball-only command without the ball (`commands_fit_ball`), the rule-based fallback answers.
- **Fallback** (`ea_team_fallback`): the team plan off the ball, shot rules on the ball, built from `FallbackConfig` values tuned for aggression (GK KICK/most advanced, DEF `mark_threshold=20`, MID shoot at 35 with power 1.0, FWD shoot at 40, press intensity 1.0).

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `MODEL_ID` | `us.amazon.nova-lite-v1:0` | Bedrock model for all five agents. |
| `AIM_SIDE_FLIP` | `0` | Set to `1` if `aim_location` left/right turns out to be mirrored (unverified, see `GAME_RULES.md`). |

`MATCH_DURATION_S` and `DECISION_MODE` are read by `lib/tactics.py`, which this team does not use.

## Tests

```bash
python3 lib/test_state.py
python3 lib/test_parsing.py
python3 lib/test_team_roles_aggressive.py
python3 lib/test_light_memory.py
python3 ai-team-strands-extremely-aggressive/ai-gk/test_local.py   # also def, mid, fwd1, fwd2; add --llm for a model call
```

The `test_local.py` files cover the aggressive `CFG`, ball-holder behaviour, empty goal, kickoff, coach messages, plan block, the AWAY mirror, and the prompt rules.
