"""Score-, time- and coach-aware tactics for single-player agents.

Used by ai-team-strands-controlled-aggression. Other teams don't import it.

Each tick, Tactics.observe() turns the game state into a TacticalSnapshot:

  mode      ATTACK  (default) press high, 3 players attack, GK + DEF stay home
            PROTECT protect a lead: DEF drops deeper, MID stops pressing
            CHASE   behind late on: DEF pushes up, everyone attacks
  source    "coach" if the latest coach instruction set the mode, else "score"
  kickoff   playMode == "KICK_OFF", and whose kickoff it is when known
  coach     recent instructions from gameState.teamChat, oldest first
  stamina   this player's stamina as a 0.0-1.0 fraction

The snapshot drives both layers of the agent:
  - Tactics.summarize() appends it to the state summary the LLM reads
  - Tactics.build_fallback() picks the FallbackConfig for the current mode,
    so the rule-based layer plays the same tactic as the prompt
  - Tactics.build_brain() does the same with the geometry engine in
    lib/brain.py, and enables rules_first() (answer urgent ticks without the
    LLM) and a suggested command in the LLM summary

Kickoff side comes from modeTeamId when sent, else the ball holder, else the
last goal (the team that conceded kicks off).

Coaching history lives in this process. It is reset when a new match starts
(tick or gameTime goes backwards) and is lost if AgentCore starts a new
runtime session. See GAME_RULES.md, "Coaching during matches".
"""

from __future__ import annotations

import os
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import brain
from fallback import FallbackConfig, build_fallback
from state import _ball_is_free, _is_my_team, _player_idx, _resolve_holder, summarize_state

ATTACK, PROTECT, CHASE = "ATTACK", "PROTECT", "CHASE"
MODES = (ATTACK, PROTECT, CHASE)

# Match length isn't documented in GAME_RULES.md. Set MATCH_DURATION_S on the
# runtime once you know it; 0 disables the time-based rules (score only).
DEFAULT_MATCH_DURATION_S = float(os.environ.get("MATCH_DURATION_S", "300"))
LATE_GAME_FRACTION = 0.75

# Below this stamina fraction the fallback stops sprinting and eases the press.
TIRED_BELOW = 0.30

# ---------------------------------------------------------------------------
# Coach instruction → mode
# ---------------------------------------------------------------------------
# Explicit, deterministic control: "mode: attack", "mode: protect",
# "mode: chase", "mode: auto" (back to score-based). Anything else is matched
# against the phrases below, checked in this order. The LLM always sees the
# raw text too, so wording the heuristics miss still reaches the model.

_EXPLICIT_MODE = re.compile(r"\bmode\s*[:=]\s*(attack|protect|chase|auto)\b", re.IGNORECASE)

_AUTO_PHRASES = ("back to normal", "back to plan", "as you were", "default tactics")
_CHASE_PHRASES = ("need a goal", "need goals", "need to score", "all out", "all-out",
                  "everyone forward", "everybody forward", "throw everything")
_PROTECT_PHRASES = ("hold the lead", "protect the lead", "protect our lead", "park the bus",
                    "sit back", "slow the game", "keep it tight", "drop back", "drop deeper",
                    "hold position", "defend")
_ATTACK_PHRASES = ("press higher", "press high", "push forward", "push up", "attack",
                   "be aggressive", "go forward", "win the ball back")


def mode_from_instruction(text: str) -> str | None:
    """Mode an instruction asks for, "AUTO" to return to score-based, or None."""
    explicit = _EXPLICIT_MODE.search(text)
    if explicit:
        return explicit.group(1).upper()
    t = text.lower()
    for phrases, mode in ((_AUTO_PHRASES, "AUTO"), (_CHASE_PHRASES, CHASE),
                          (_PROTECT_PHRASES, PROTECT), (_ATTACK_PHRASES, ATTACK)):
        if any(p in t for p in phrases):
            return mode
    return None


def mode_from_score(goal_diff: int, late: bool) -> str:
    """Score/time rule: protect a 2-goal lead (or any lead late), chase late when behind."""
    if goal_diff >= 2 or (goal_diff == 1 and late):
        return PROTECT
    if goal_diff < 0 and late:
        return CHASE
    return ATTACK


# ---------------------------------------------------------------------------
# teamChat parsing
# ---------------------------------------------------------------------------
# GAME_RULES.md only says teamChat is "an array of the latest coach
# instructions". Entries are accepted as plain strings or as objects with the
# text under a common key; an id/timestamp, when present, is used to tell a
# repeated message apart from the same message still being re-sent each tick.

_TEXT_KEYS = ("message", "text", "content", "instruction", "msg")
_ID_KEYS = ("id", "messageId", "timestamp", "time", "tick", "sentAt")


def _entry_text(entry) -> str | None:
    if isinstance(entry, str):
        return entry.strip() or None
    if isinstance(entry, dict):
        for k in _TEXT_KEYS:
            v = entry.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
    return None


def _entry_key(entry, text: str):
    if isinstance(entry, dict):
        for k in _ID_KEYS:
            if entry.get(k) is not None:
                return (k, str(entry[k]))
    return ("text", text)


def normalize_stamina(value) -> float | None:
    """Stamina as a 0.0-1.0 fraction.

    GAME_RULES.md documents 0-100, lib/state.py and the fixtures use 0.0-1.0.
    Values above 1.0 are read as a percentage. 1.0 itself is read as "full".
    """
    if not isinstance(value, (int, float)):
        return None
    v = float(value)
    if v > 1.0:
        v /= 100.0
    return max(0.0, min(1.0, v))


# ---------------------------------------------------------------------------
# Snapshot + tracker
# ---------------------------------------------------------------------------

@dataclass
class TacticalSnapshot:
    mode: str
    source: str
    my_score: int
    opp_score: int
    game_time: float
    match_duration_s: float
    late: bool
    kickoff: bool
    our_kickoff: bool | None
    coach: list[str] = field(default_factory=list)
    stamina: float | None = None

    @property
    def goal_diff(self) -> int:
        return self.my_score - self.opp_score

    @property
    def tired(self) -> bool:
        return self.stamina is not None and self.stamina < TIRED_BELOW


class Tactics:
    """Per-agent tactical state. Create one per agent process."""

    def __init__(self, match_duration_s: float = DEFAULT_MATCH_DURATION_S, history_size: int = 6,
                 logger=None):
        self.match_duration_s = match_duration_s
        self.log = logger
        self._history: deque[str] = deque(maxlen=history_size)
        self._seen: set = set()
        self._prev_chat_keys: list = []
        self._coach_mode: str | None = None
        self._last_tick = None
        self._last_time = None
        self._max_time = 0.0
        self._last_score: tuple[int, int] | None = None
        self._next_kickoff_team: int | None = None
        self.last_match_length_s: float | None = None
        self._brain_configs: dict[str, FallbackConfig] | None = None

    # -- match lifecycle ----------------------------------------------------

    def _maybe_new_match(self, game_state: dict) -> None:
        tick = game_state.get("tick")
        gt = game_state.get("gameTime")
        # The tick counter is the reliable signal. gameTime is only used when
        # there is no tick: GAME_RULES.md doesn't say whether it counts up or
        # down, and a countdown clock would otherwise look like a restart on
        # every single tick and wipe the coaching history each time.
        if isinstance(tick, (int, float)):
            restarted = isinstance(self._last_tick, (int, float)) and tick < self._last_tick
        else:
            restarted = (isinstance(gt, (int, float)) and isinstance(self._last_time, (int, float))
                         and gt + 5 < self._last_time)
        if restarted:
            self._end_match()
            self.reset()
        if isinstance(tick, (int, float)):
            self._last_tick = tick
        if isinstance(gt, (int, float)):
            self._last_time = gt
            self._max_time = max(self._max_time, float(gt))

    def _end_match(self) -> None:
        """Record how long the previous match ran. The real match length isn't
        documented, so it is logged for you to set MATCH_DURATION_S from."""
        if self._max_time > 0:
            self.last_match_length_s = self._max_time
            if self.log:
                self.log.info(f"Previous match ended at gameTime={self._max_time:.0f}s "
                              f"(MATCH_DURATION_S is {self.match_duration_s:.0f})")
        self._max_time = 0.0

    def reset(self) -> None:
        """Forget coaching history, any coach-set mode and kickoff tracking."""
        self._history.clear()
        self._seen.clear()
        self._prev_chat_keys = []
        self._coach_mode = None
        self._last_score = None
        self._next_kickoff_team = None

    # -- coaching -----------------------------------------------------------

    def _ingest_chat(self, team_chat) -> None:
        """Record instructions that are new this tick.

        teamChat may be re-sent every tick, and may be a sliding window of the
        latest messages. Entries are compared with the previous tick's list:
        whatever comes after the overlap is new. Deduplicating by text alone
        (the old behaviour) ignored a repeated instruction for the rest of the
        match, so "attack" → "protect" → "attack" stayed in PROTECT.

        Entries with an id are additionally checked against every id seen this
        match, in case the server reorders them. Plain strings can't be told
        apart when the list holds a single message that is sent twice in a
        row: add something to the text ("mode: attack #2") in that case.
        """
        if not isinstance(team_chat, list):
            return
        entries = []
        for entry in team_chat:
            text = _entry_text(entry)
            if text:
                entries.append((_entry_key(entry, text), text))
        keys = [k for k, _ in entries]

        prev = self._prev_chat_keys
        overlap = 0
        for k in range(min(len(prev), len(keys)), 0, -1):
            if prev[-k:] == keys[:k]:
                overlap = k
                break
        self._prev_chat_keys = keys

        for key, text in entries[overlap:]:
            if key[0] != "text" and key in self._seen:
                continue
            self._seen.add(key)
            self._history.append(text[:200])  # long messages cost latency on every tick
            wanted = mode_from_instruction(text)
            if wanted == "AUTO":
                self._coach_mode = None
            elif wanted in MODES:
                self._coach_mode = wanted

    # -- kickoff ------------------------------------------------------------

    def _track_score(self, home: int, away: int) -> None:
        """The team that concedes kicks off next (GAME_RULES.md, Scoring and kickoff)."""
        if self._last_score is not None:
            last_home, last_away = self._last_score
            if home > last_home:
                self._next_kickoff_team = 1   # HOME scored, AWAY kicks off
            elif away > last_away:
                self._next_kickoff_team = 0
        self._last_score = (home, away)

    def _kickoff_side(self, game_state: dict, team_id: int) -> bool | None:
        """Whose kickoff it is: modeTeamId if sent, else the ball holder, else who conceded last."""
        mode_team = game_state.get("modeTeamId")
        if isinstance(mode_team, int):
            return mode_team == team_id
        ball = game_state.get("ball") or {}
        players = game_state.get("players") or []
        if _ball_is_free(ball) is not True:
            holder = _resolve_holder(ball, players)
            if holder is not None:
                return _is_my_team(holder, team_id)
        if self._next_kickoff_team is not None:
            return self._next_kickoff_team == team_id
        return None

    # -- main entry ---------------------------------------------------------

    def observe(self, game_state: dict, team_id: int, my_player_id: int | None = None) -> TacticalSnapshot:
        """Update coaching history from this tick and return the current snapshot.

        Safe to call more than once per tick: messages already seen are skipped.
        """
        self._maybe_new_match(game_state)
        self._ingest_chat(game_state.get("teamChat"))

        score = game_state.get("score") or {}
        home, away = int(score.get("home", 0) or 0), int(score.get("away", 0) or 0)
        my_score, opp_score = (home, away) if team_id == 0 else (away, home)
        self._track_score(home, away)

        gt = game_state.get("gameTime", 0)
        gt = float(gt) if isinstance(gt, (int, float)) else 0.0
        late = self.match_duration_s > 0 and gt >= self.match_duration_s * LATE_GAME_FRACTION

        if self._coach_mode:
            mode, source = self._coach_mode, "coach"
        else:
            mode, source = mode_from_score(my_score - opp_score, late), "score"

        kickoff = str(game_state.get("playMode", "")).upper() == "KICK_OFF"
        our_kickoff = self._kickoff_side(game_state, team_id) if kickoff else None

        stamina = None
        if my_player_id is not None:
            me = next((p for p in game_state.get("players", [])
                       if _player_idx(p) == my_player_id and _is_my_team(p, team_id)), None)
            if me:
                stamina = normalize_stamina(me.get("stamina"))

        return TacticalSnapshot(
            mode=mode, source=source, my_score=my_score, opp_score=opp_score,
            game_time=gt, match_duration_s=self.match_duration_s, late=late,
            kickoff=kickoff, our_kickoff=our_kickoff,
            coach=list(self._history), stamina=stamina,
        )

    # -- LLM layer ----------------------------------------------------------

    def summarize(self, game_state: dict, team_id: int, my_player_id: int, position_label: str) -> str:
        """state.summarize_state() plus a short tactical block. Drop-in summarize_fn.

        When build_brain() has been called, the brain's suggested command and
        its reason are appended too, so the model can copy an exact-geometry
        answer instead of doing arithmetic.
        """
        base = summarize_state(game_state, team_id, my_player_id, position_label)
        snap = self.observe(game_state, team_id, my_player_id)
        out = base + "\n\n" + format_snapshot(snap, position_label)
        if self._brain_configs is not None:
            decision = self._brain_decision(game_state, team_id, my_player_id, snap)
            out += "\n\n" + format_suggestion(decision, my_player_id)
        return out

    # -- brain (geometry engine) ---------------------------------------------

    def build_brain(self, configs: dict[str, FallbackConfig]) -> Callable[[dict, int, int], list[dict]]:
        """Like build_fallback(), but decides with lib/brain.py geometry.

        Also enables rules_first() and the suggested command in summarize().
        """
        if ATTACK not in configs:
            raise ValueError("configs must include an ATTACK entry")
        self._brain_configs = {m: configs.get(m, configs[ATTACK]) for m in MODES}

        def brain_commands(game_state: dict, team_id: int, my_player_id: int) -> list[dict]:
            snap = self.observe(game_state, team_id, my_player_id)
            return self._brain_decision(game_state, team_id, my_player_id, snap).commands

        return brain_commands

    def _brain_decision(self, game_state, team_id, my_player_id, snap: TacticalSnapshot) -> brain.Decision:
        cfg = self._brain_configs[snap.mode]
        d = brain.decide(game_state, team_id, my_player_id, cfg, mode=snap.mode,
                         kickoff=snap.kickoff, our_kickoff=snap.our_kickoff)
        if snap.tired:
            d.commands = [_ease_off(c) for c in d.commands]
        return d

    def rules_first(self, game_state: dict, team_id: int, my_player_id: int) -> list[dict] | None:
        """Commands to send without asking the LLM, or None to ask it.

        DECISION_MODE (env): "hybrid" (default) answers from the brain when
        the situation is urgent (on the ball, nearest to a loose ball, kickoff
        with the ball) and leaves the rest to the LLM; "rules" never calls
        the LLM; "llm" always calls it.
        """
        if self._brain_configs is None:
            return None
        decision_mode = os.environ.get("DECISION_MODE", "hybrid").lower()
        if decision_mode == "llm":
            return None
        snap = self.observe(game_state, team_id, my_player_id)
        d = self._brain_decision(game_state, team_id, my_player_id, snap)
        if decision_mode == "rules" or d.urgent:
            return d.commands
        return None

    # -- rule-based layer ---------------------------------------------------

    def build_fallback(self, configs: dict[str, FallbackConfig]) -> Callable[[dict, int, int], list[dict]]:
        """Fallback that plays the FallbackConfig for the current mode.

        configs must contain ATTACK; PROTECT and CHASE fall back to ATTACK if
        missing. When the player is tired, sprints are dropped and the press
        is eased so the player still has legs late in the match.
        """
        if ATTACK not in configs:
            raise ValueError("configs must include an ATTACK entry")
        per_mode = {m: build_fallback(configs.get(m, configs[ATTACK])) for m in MODES}

        def fallback_commands(game_state: dict, team_id: int, my_player_id: int) -> list[dict]:
            snap = self.observe(game_state, team_id, my_player_id)
            cmds = per_mode[snap.mode](game_state, team_id, my_player_id)
            if snap.tired:
                cmds = [_ease_off(c) for c in cmds]
            return cmds

        return fallback_commands


def _ease_off(cmd: dict) -> dict:
    params = cmd.get("parameters") or {}
    if cmd.get("commandType") == "MOVE_TO" and params.get("sprint"):
        cmd = {**cmd, "parameters": {**params, "sprint": False}}
    elif cmd.get("commandType") == "PRESS_BALL" and float(params.get("intensity", 0) or 0) > 0.6:
        cmd = {**cmd, "parameters": {**params, "intensity": 0.6}}
    return cmd


def format_suggestion(decision, my_player_id: int) -> str:
    """One line with the brain's command, in the exact JSON the model must return."""
    import json
    cmds = [{k: v for k, v in c.items() if k != "teamId"} for c in decision.commands]
    return ("## Suggested command (exact geometry)\n"
            f"Why: {decision.reason}\n"
            f"{json.dumps(cmds, separators=(',', ':'))}")


def format_snapshot(snap: TacticalSnapshot, position_label: str) -> str:
    """Compact text block for the LLM. Kept short: every token costs latency."""
    if snap.match_duration_s > 0:
        clock = f"{snap.game_time:.0f}s of ~{snap.match_duration_s:.0f}s" + (" (LATE GAME)" if snap.late else "")
    else:
        clock = f"{snap.game_time:.0f}s"
    lines = [
        "## Tactics",
        f"MODE: {snap.mode} (set by {snap.source}) | Us {snap.my_score} - {snap.opp_score} Them | {clock}",
    ]
    if snap.kickoff:
        whose = {True: "OURS", False: "THEIRS"}.get(snap.our_kickoff, "unknown side")
        lines.append(f"KICKOFF: {whose}")
    if snap.stamina is not None:
        lines.append(f"Your stamina: {snap.stamina:.2f}" + (" (TIRED: don't sprint unless chasing the ball)" if snap.tired else ""))
    if snap.coach:
        lines.append("Coach instructions (oldest first, LAST is current):")
        lines.extend(f'  - "{m}"' for m in snap.coach)
        lines.append(f"Follow the last instruction if it applies to you ({position_label}) or to the whole team.")
    return "\n".join(lines)
