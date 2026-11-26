# AI Team (Strands) — Controlled Aggression

Five agents that each control one player in a 5v5 match. Three players (MID, FWD1,
FWD2) attack and press high while the GK and DEF stay home as cover. The team adapts
to the score, the clock and live coaching.

Built with [Strands Agents SDK](https://github.com/strands-agents/sdk-python) and deployed to
[Amazon Bedrock AgentCore](https://docs.aws.amazon.com/bedrock-agentcore/).

## Modes

`lib/tactics.py` picks a mode every tick:

| Mode    | When                                         | Effect |
|---------|----------------------------------------------|--------|
| ATTACK  | Default                                      | High press, three attackers |
| PROTECT | 2+ goals up, or 1 up in the last quarter     | DEF drops deeper, MID stops pressing, GK throws short |
| CHASE   | Behind in the last quarter                   | DEF pushes up and may press, everyone shoots from further out |

A coach message overrides the score rule (see Coaching below).

## How a decision is made

Each player has two layers that play the same plan:

1. **Brain** (`lib/brain.py`): geometry rules, answers in milliseconds.
   - On the ball: shoots when close, or from distance when the keeper is off his line.
     Aims at the corner away from the keeper. Otherwise picks the pass with the most open
     lane and receiver, or dribbles down the clearest lane.
   - Loose ball: only the nearest eligible player chases it.
   - Opponent has the ball: the nearest eligible player presses, the second covers the
     passing lane, and the DEF marks their most advanced runner.
   - All 5 agents see the same state and run the same ranking, so they agree on who
     presses or chases without talking to each other.
2. **LLM** (Nova 2 Lite; Nova Pro for the midfielder): reads the state summary, the tactics block, the coach
   messages and the brain's suggested command, and returns one command.

`DECISION_MODE` picks how they combine:

| Value              | Behaviour |
|--------------------|-----------|
| `hybrid` (default) | Urgent ticks (on the ball, nearest to a loose ball, kickoff) are answered by the brain without waiting for the LLM. Other ticks go to the LLM, and the brain answers if the LLM misses the deadline. |
| `rules`            | Brain only, no LLM calls. |
| `llm`              | LLM on every tick, brain as fallback. |

## Environment variables

All are optional. Set them on the AgentCore runtimes.

| Variable           | Default  | Meaning |
|--------------------|----------|---------|
| `MODEL_ID`         | `us.amazon.nova-2-lite-v1:0` | Bedrock model or inference profile for that agent. Extended thinking stays off (the default), which keeps answers fast. To try Claude, `us.anthropic.claude-haiku-4-5-20251001-v1:0` works through the same Converse API once Anthropic models are enabled for the account. |
| `DECISION_MODE`    | `hybrid` | See above |
| `LLM_DEADLINE_S`   | `2.0`    | Hard wall-clock limit for the LLM call. Ticks arrive about every 2 s and the server gives up at 5 s. |
| `MATCH_DURATION_S` | `300`    | Match length, used for "late game". The real value isn't documented: check the "Previous match ended at gameTime=" log line after a match and set it. |
| `AIM_SIDE_FLIP`    | `0`      | Set to `1` if shots go to the wrong side of the keeper (the L/R meaning of `aim_location` isn't documented). |

## Coaching

Messages in `gameState.teamChat` are read every tick. Deterministic controls:

- `mode: attack`, `mode: protect`, `mode: chase`, `mode: auto` (back to score-based)
- Phrases also work, e.g. "we need a goal" (CHASE), "hold the lead" (PROTECT),
  "press higher" (ATTACK), "back to normal" (AUTO). The LLM also sees the raw text.

Sending the same instruction again later works, as long as something else was sent in
between. If the server shows only one message at a time, vary the text to repeat it
(`mode: attack #2`).

## Layout

```
agentic-football-sample-agents/
├── lib/                       # Shared library (brain.py, tactics.py, state.py, ...)
└── ai-team-strands-controlled-aggression/
    ├── ai-gk/     # Goalkeeper  (player 0) — Nova 2 Lite
    ├── ai-def/    # Defender    (player 1) — Nova 2 Lite
    ├── ai-mid/    # Midfielder  (player 2) — Nova Pro (v1)
    ├── ai-fwd1/   # Forward 1   (player 3) — Nova 2 Lite, negative-y channel
    ├── ai-fwd2/   # Forward 2   (player 4) — Nova 2 Lite, positive-y channel
    ├── agentcore/ # AgentCore project config
    └── deploy_all.py
```

## Test and deploy

Prerequisites are the same as the balanced team (see ../ai-team-strands-balanced/README.md).

```bash
# Shared library tests (brain, tactics, state, parsing)
cd ../lib && python3 test_brain.py && python3 test_tactics.py && python3 test_state.py

# One agent, rule layers only / with a real LLM call
python3 ai-fwd1/test_local.py
python3 ai-fwd1/test_local.py --llm   # needs AWS credentials

# Deploy all 5 agents
AWS_DEFAULT_REGION=us-east-1 python deploy_all.py
```
