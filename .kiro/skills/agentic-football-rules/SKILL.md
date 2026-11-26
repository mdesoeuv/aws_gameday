---
name: agentic-football-rules
description: Game rules, command reference and game state format for the Agentic Football agents. Use for any work in agentic-football-sample-agents, including writing or editing agent system prompts, fallback logic, parsing, state summaries, coaching (teamChat) handling, strategy, or answering questions about how the match, commands, players or field work.
metadata:
  source-of-truth: agentic-football-sample-agents/GAME_RULES.md
---

# Agentic Football rules

`agentic-football-sample-agents/GAME_RULES.md` is the source of truth for how the game
works. Read it before you write or change anything that depends on game behaviour, and
re-read the relevant section rather than relying on memory.

## When this applies

Any task touching `agentic-football-sample-agents/`, in particular:

- Agent system prompts (`ai-team-*/ai-*/src/main.py`)
- Rule-based fallbacks (`lib/fallback.py`)
- Command parsing and validation (`lib/parsing.py`)
- Game state summaries for the LLM (`lib/state.py`)
- Test fixtures (`lib/test_helpers.py`, `test_local.py`)
- New teams, strategies or coaching (`teamChat`) support
- Questions about rules, commands, fields or coordinates

## Steps

1. Read `agentic-football-sample-agents/GAME_RULES.md`. At minimum, read the sections the
   task touches:
   - Commands: names, parameters, allowed values
   - Game state: payload shape, player fields
   - Field coordinates: bounds, attack direction per team
   - Timing: 5-second decision timeout
   - Game rules: kickoff, continuous play, no penalties
   - Coaching during matches: `teamChat`, conversation history
   - Notes on the sample code: known gaps between the workshop and this repo
2. Check your change against it before finishing (see the checklist below).
3. If the code and `GAME_RULES.md` disagree, don't silently pick one. Tell the user which
   one you followed and why. If you confirm new game behaviour, update `GAME_RULES.md`
   in the same change.

## Checklist

- [ ] Every `commandType` used appears in `GAME_RULES.md` and in `VALID_COMMANDS` in
      `lib/parsing.py`. Anything else is dropped silently.
- [ ] Parameter names and values match exactly, e.g. `aim_location` is one of
      `TL|TR|BL|BR|CENTER`, `stance` is `0|1|2`, `target_team` is `HOME|AWAY`.
- [ ] Commands target only the invoked player (`myPlayers[0]`). Player 0 is the GK.
      `GK_DISTRIBUTE` is for the GK only.
- [ ] Coordinates stay within x ∈ [−55, 55] and y ∈ [−35, 35]. Direction depends on
      `teamId`: team 0 attacks +x, team 1 attacks −x. Never hard-code one direction.
- [ ] Prompts ask for JSON only (`true`/`false`, not Python `True`/`False`) and one
      command per call.
- [ ] The model and prompt can answer well within the 5-second timeout. Prefer the
      smaller Nova models for latency-sensitive positions.
- [ ] No logic for throw-ins, corners, goal kicks or penalties. They don't exist.
- [ ] Kickoff (`playMode == "KICK_OFF"`) is considered where it matters.
- [ ] Stamina thresholds account for the unresolved scale (0–100 in the workshop,
      0.0–1.0 in `lib/state.py`).
- [ ] If the change is about coaching, remember the sample agents don't read
      `gameState.teamChat` yet, and history across ticks must be kept by the agent.

## Don't

- Invent commands, parameters or game state fields that aren't in `GAME_RULES.md`.
- Copy rules into prompts or code from memory when the file says otherwise.
- Let a change in game behaviour leave `GAME_RULES.md` out of date.
