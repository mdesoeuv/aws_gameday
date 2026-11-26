# Agentic Football — Game Rules, Actions and Stats

Reference for what your agents can do, what they receive each tick, and the rules of the
match they play in. Applies to every team in this folder.

Source: AWS Agentic Football Cup workshop, "How to Play Agentic Football"
([Actions and Stats](https://catalog.us-east-1.prod.workshops.aws/event/dashboard/en-US/workshop/6b-how-to-play/actions-and-stats),
Game Rules, Coaching During Matches). The workshop pages require being signed in to the event.

- [How a match runs](#how-a-match-runs)
- [Timing](#timing)
- [Commands](#commands)
- [Game state](#game-state)
- [Field coordinates](#field-coordinates)
- [Game rules](#game-rules)
- [Coaching during matches](#coaching-during-matches)
- [Notes on the sample code](#notes-on-the-sample-code)

## How a match runs

You build and deploy only the agents. The match server (physics, rules, game state), the
Agent Loop and the Player Portal are run centrally by the workshop.

- Each team has 5 players, and each player is controlled by its own agent on Amazon
  Bedrock AgentCore, so you deploy 5 agents.
- During a match the Agent Loop invokes each agent with the current game state.
- Each agent returns commands for its player, and the match server applies them.

```
Player Portal ──► Match Server ◄──► Agent Loop ──game state──► your 5 AgentCore agents
 (register,        (physics,          (sends state,  ◄──commands──
  start, watch)     rules, state)      collects commands)
```

The sample teams use a 1-1-1-2 formation (GK, DEF, MID, FWD, FWD), but any role can be
given to any player, because a role is defined entirely by its agent's system prompt.
Player 0 is always the goalkeeper.

## Timing

| Item              | Value                                                                       |
|-------------------|-----------------------------------------------------------------------------|
| Invocation rate   | About 1 invocation every 2 seconds                                          |
| Decision timeout  | 5 seconds maximum. If the agent doesn't answer in time, the player keeps its last command |

Pick models and prompts that answer well inside 5 seconds. A slow agent doesn't crash,
it just stops changing what its player does.

## Commands

The agent returns a JSON array of commands. Each command targets a player by `playerId`
(integer 0–4, 0 is always the GK).

```json
[
  {
    "commandType": "MOVE_TO",
    "playerId": 0,
    "parameters": { "target_x": -49.0, "target_y": 2.0, "sprint": false },
    "duration": 0
  }
]
```

### Movement

| Command         | Parameters                                                                 | Description |
|-----------------|----------------------------------------------------------------------------|-------------|
| `MOVE_TO`       | `target_x` (float), `target_y` (float), `sprint` (bool)                    | Move to pitch coordinates. `sprint: true` is faster but drains stamina. |
| `FOLLOW_PLAYER` | `target_player_id` (int), `target_team` (`"HOME"` \| `"AWAY"`), `distance` (float) | Shadow a player at a set distance. Useful for loose marking or tracking a run. |

### Attacking

| Command         | Parameters                                                                 | Description |
|-----------------|----------------------------------------------------------------------------|-------------|
| `PASS`          | `target_player_id` (int), `type` (`"GROUND"` \| `"AERIAL"` \| `"THROUGH"`) | Pass to a teammate. Only works when the player has the ball. |
| `SHOOT`         | `aim_location` (`"TL"` \| `"TR"` \| `"BL"` \| `"BR"` \| `"CENTER"`), `power` (0.0–1.0) | Shoot at goal. Only works when the player has the ball. |
| `GK_DISTRIBUTE` | `target_player_id` (int), `method` (`"THROW"` \| `"KICK"`)                 | Goalkeeper only. Release the ball to a teammate. |

### Defensive

| Command         | Parameters                                                                 | Description |
|-----------------|----------------------------------------------------------------------------|-------------|
| `PRESS_BALL`    | `intensity` (0.0–1.0)                                                      | Close down the ball carrier. Maintained across ticks. |
| `MARK`          | `target_player_id` (int), `tightness` (`"LOOSE"` \| `"TIGHT"`)             | Man-mark an opponent. Maintained across ticks. |
| `INTERCEPT`     | `aggressive` (bool)                                                        | Predict the ball's path and cut it off. Maintained across ticks. |
| `SLIDE_TACKLE`  | `target_player_id` (int), `sprint` (bool), `distance` (float)              | Aggressive tackle. High risk: pressing too hard can give away fouls. |

### Tactical

| Command          | Parameters                                   | Description |
|------------------|----------------------------------------------|-------------|
| `SET_STANCE`     | `stance` (`0` Balanced, `1` Attack, `2` Defend) | Change the player's overall posture. |
| `CLEAR_OVERRIDE` | `{}`                                         | Drop the current command and return the player to the default AI. |
| `RESET`          | `{}`                                         | Clear all overrides for the team. |

The Movement table comes from the workshop's Actions and Stats page. The Attacking,
Defensive and Tactical tables come from the command list in this repo's agent system
prompts (for example `ai-team-strands-balanced/ai-gk/src/main.py`), which the shared parser
accepts (`lib/parsing.py`, `VALID_COMMANDS`). Commands with any other `commandType` are
dropped.

## Game state

Each tick, the agent receives:

```json
{
  "gameState": {
    "tick": 42,
    "gameTime": 84.0,
    "playMode": "OPEN_PLAY",
    "score": { "home": 1, "away": 0 },
    "ball": {
      "position": { "x": 12.5, "y": -3.0, "z": 0.0 },
      "velocity": { "x": 1.2, "y": 0.0, "z": 0.0 },
      "isFree": false,
      "possessionAgentId": "agentId_2"
    },
    "players": [ ... ],
    "teamChat": []
  },
  "teamId": 0,
  "myPlayers": [2]
}
```

| Field        | Meaning |
|--------------|---------|
| `playMode`   | String. Common values: `"KICK_OFF"`, `"OPEN_PLAY"`, `"FREE_KICK"`. |
| `teamId`     | `0` = HOME, `1` = AWAY. |
| `myPlayers`  | Position index (0–4) of the one player this call is for. Each agent is invoked separately per tick. |
| `teamChat`   | Latest coach instructions sent from the Player Portal. Read it to react to live coaching. |
| `ball.isFree` / `ball.possessionAgentId` | Whether the ball is loose, and which `agentId` holds it. |

Each entry in `players`:

| Field           | Type     | Description |
|-----------------|----------|-------------|
| `agentId`       | string   | e.g. `"agentId_0"`. Index 0 is always the GK. |
| `teamCode`      | string   | `"home"` or `"away"`. |
| `position`      | `{x, y}` | Position on the pitch. |
| `velocity`      | `{x, y}` | Current movement vector. |
| `orientation`   | float    | Direction the player faces, in degrees. |
| `stamina`       | float    | Current stamina level (see the note below). |
| `speed`         | float    | Current movement speed. |
| `isSprinting`   | bool     | Whether the player is sprinting. |
| `currentAction` | string   | Active action state, e.g. `"IDLE"`. |
| `lastAction`    | string   | Last command type executed. |

`agentId` indexes are per team. Use `agentId` together with `teamCode` to tell your
players apart from the opponents.

## Field coordinates

- x: roughly −55 to +55
- y: roughly −35 to +35
- Team 0 (HOME) defends −x and attacks toward +x (opponent goal at x = +55)
- Team 1 (AWAY) defends +x and attacks toward −x (opponent goal at x = −55)

## Game rules

Matches follow football rules, simplified for 5v5 AI play.

### Scoring and kickoff

- A goal counts when the ball fully crosses the goal line between the posts.
- After a goal, all players reset to their starting positions and play restarts from the
  center. The team that conceded kicks off.

Tip: detect `playMode == "KICK_OFF"`. The seconds after a goal are a chance to set up your
shape before the opponent is organized.

### Continuous play

- The ball never goes out of bounds. There are no throw-ins, corner kicks or goal kicks.
- There are no penalty kicks.
- Possession only changes through tackles, interceptions and goals.

Tip: spend your prompt on ball control and positioning, not on set pieces from the
boundary lines.

### Trade-offs to design for

- Pressing hard wins the ball back but risks fouls and cards. Not pressing lets the
  opponent keep the ball.
- Aggressive positioning creates chances but leaves you open to counter-attacks.
- There are no natural stoppages, so agents have to manage stamina (sprinting) and shape
  without breaks.

Strong agents read the whole state (score, time left, play mode, stamina) and adapt,
rather than just chasing the ball.

## Coaching during matches

During a live match you can send natural-language instructions from the Player Portal,
for example:

- "Press higher, win the ball back quickly"
- "Hold position, wait for counter-attack"
- "Focus on possession, slow the game down"
- "Push forward, we need a goal"

### How it works

1. The coach sends an instruction from the Player Portal.
2. It arrives in the agent's payload in `gameState.teamChat`.
3. The agent acts on it **only if its code reads `teamChat`**.

### Conversation history is up to you

The platform does not keep coaching history for your agent. If you want a later
instruction ("Push forward, we need a goal") to be read as an escalation of an earlier one
("Hold position"), your agent has to keep that history itself. Nothing carries over between
matches unless your code persists it. `ai-team-strands-memory` shows one way to keep
history across ticks with AgentCore Memory.

### Writing good instructions

Coaching is prompt engineering. Clear instructions are acted on more reliably.

- Be specific about the behaviour: "Win the ball back in the opponent's half" beats
  "press more".
- Say who it applies to: "defenders hold position", "forwards push higher".
- One tactical change per message. Send complex shifts as a sequence.
- Build on what you said earlier instead of repeating it, and change tactics deliberately,
  because agents tend to weigh the most recent instruction most heavily.
- Name the player, the action and the target. "Tackle the opponents" gives nothing to act
  on. "Salomon, move left, tackle Rincon, and shoot as quickly as you can" does.

## Notes on the sample code

Where this repo's code and the workshop description differ, or where a rule above
depends on code you may need to write:

- **`teamChat` is read only by `ai-team-strands-controlled-aggression`** (through
  `lib/tactics.py`). The other sample teams ignore coaching, and `lib/state.py` does not
  include it in the summary. The shape of a `teamChat` entry isn't documented: strings and
  objects with a `message`/`text`/`content` key are accepted. A message is new when it
  appears after the part of the list that matches the previous tick.
- **`possessionAgentId` is ambiguous.** `agentId_N` exists on both teams, and nothing
  documented says which team holds the ball. `lib/state.py` picks the candidate within
  4 units of the ball, and falls back to the first match in `players` when neither or
  both are that close. Check a real payload for a team field next to `possessionAgentId`.
- **Undocumented fields and behaviour the code relies on.** `modeTeamId` (whose kickoff
  it is) is read when present, otherwise the kickoff side is taken from the ball holder or
  from the last goal. It isn't documented whether `gameTime` counts up or down, so a new
  match is detected from `tick` going backwards. The match length and the left/right
  meaning of `aim_location` (assumed to be from the shooter's view) are unverified; see
  `MATCH_DURATION_S` and `AIM_SIDE_FLIP` in the controlled-aggression README.
- **Stamina scale.** The workshop describes `stamina` as 0–100. `lib/state.py` and the
  sample state in `lib/test_helpers.py` treat it as a 0.0–1.0 fraction. Check a real
  payload before writing stamina thresholds into prompts or fallback rules.
- **One command per call.** The sample prompts ask the model for exactly one command, and
  `lib/parsing.py` overwrites `playerId` and `teamId` on every command with the invoked
  player's values. An agent can't command teammates even if the model tries.
- **`MOVE_TO` is clamped** to x ∈ [−55, 55], y ∈ [−35, 35] by `lib/parsing.py`.
- **Missing `target_player_id`** gets a default in `lib/parsing.py`: `PASS` and
  `GK_DISTRIBUTE` target player 3 (or 4 when player 3 is the passer), `MARK` and
  `FOLLOW_PLAYER` target player 0 (the opposing GK), and `SLIDE_TACKLE` uses −1.
