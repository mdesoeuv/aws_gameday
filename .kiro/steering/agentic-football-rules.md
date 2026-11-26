---
inclusion: always
---

# Agentic Football: always follow the game rules

For any task involving `agentic-football-sample-agents/` (code, prompts, strategy, tests,
docs or questions about the game), you must:

1. Activate the `agentic-football-rules` skill (`.kiro/skills/agentic-football-rules/SKILL.md`).
2. Read `agentic-football-sample-agents/GAME_RULES.md` before making changes or answering,
   and treat it as the source of truth for commands, game state, field coordinates,
   timing, game rules and coaching.
3. Run the skill's checklist before you finish.

If the code and `GAME_RULES.md` disagree, say so to the user instead of guessing.
