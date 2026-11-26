# AI Team (Strands) — Controlled Aggression

Five agents that each control one player in a 5v5 match (Nova Pro by default). The LLM
decides what to do on the ball. A small deterministic role split (`lib/team_roles.py`)
decides who does what off the ball, so five independent agents don't all press at once.

Built with [Strands Agents SDK](https://github.com/strands-agents/sdk-python) and deployed to
[Amazon Bedrock AgentCore](https://docs.aws.amazon.com/bedrock-agentcore/).

`lib/brain.py` and `lib/tactics.py` are no longer used by this team.

## Team plan (`lib/team_roles.py`)

Every agent runs the same ranking on the same state, so they agree without talking:

| Situation       | Who                               | Job |
|-----------------|-----------------------------------|-----|
| They have it    | Our nearest outfield player       | PRESS_BALL (only one player) |
|                 | DEF                               | MARK TIGHT their most advanced runner |
|                 | MID (if not pressing)             | MARK the next runner |
|                 | Second nearest (not DEF)          | INTERCEPT, cover the passing lane |
|                 | Remaining forward                 | Wait at halfway in his channel for the counter |
| Loose ball      | Nearest eligible player           | Go and win it (GK only within 16 of our goal) |
| We have it      | Forwards                          | Run into their channel (FWD1 y≈-10, FWD2 y≈+10) |
|                 | MID / DEF                         | Safe outlet behind the ball / rest defence |
| Always          | GK                                | Between ball and goal, max 12 out |

The DEF never goes to the ball when it is in the opponent's half.

The plan is added to the LLM summary as `YOUR JOB` plus a suggested command. The prompts
tell the model to follow it off the ball, and to play its position's rules on the ball.
Coach messages from `gameState.teamChat` (last 3) are shown to the model too, and the
last one overrides the plan.

## Safety nets

- **Ball guard** (`commands_fit_ball`): if the LLM returns SHOOT/PASS/GK_DISTRIBUTE without
  the ball, or PRESS/MARK/INTERCEPT with it, the fallback answers instead. Logged as
  `LLM command doesn't fit who has the ball`.
- **Fallback** (`build_team_fallback`): the team plan off the ball, the position's
  `lib/fallback.py` rules on it. Used when the LLM is late, fails or is rejected.
- **Latency**: history is cleared every tick, `max_tokens=150`, no retries, and a hard
  `LLM_DEADLINE_S` deadline.

## Environment variables

| Variable         | Default                    | Meaning |
|------------------|----------------------------|---------|
| `MODEL_ID`       | `us.amazon.nova-pro-v1:0`  | Bedrock model or inference profile |
| `LLM_DEADLINE_S` | `2.5`                      | Hard limit for the LLM call; past it the fallback answers |

## Layout

```
agentic-football-sample-agents/
├── lib/                       # Shared library (team_roles.py, agent_base.py, state.py, fallback.py, ...)
└── ai-team-strands-controlled-aggression/
    ├── ai-gk/     # Goalkeeper  (player 0)
    ├── ai-def/    # Defender    (player 1)
    ├── ai-mid/    # Midfielder  (player 2)
    ├── ai-fwd1/   # Forward 1   (player 3), negative-y channel
    ├── ai-fwd2/   # Forward 2   (player 4), positive-y channel
    ├── agentcore/ # AgentCore project config
    └── deploy_all.py
```

## Test and deploy

Prerequisites are the same as the balanced team (see ../ai-team-strands-balanced/README.md).

```bash
# Shared library tests
cd ../lib && python3 test_team_roles.py && python3 test_state.py && python3 test_parsing.py

# One agent, rules only / with a real LLM call
python3 ai-fwd1/test_local.py
python3 ai-fwd1/test_local.py --llm   # needs AWS credentials

# Deploy all 5 agents
AWS_DEFAULT_REGION=us-east-1 python deploy_all.py
```
