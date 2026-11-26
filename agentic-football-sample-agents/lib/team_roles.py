"""Who does what this tick: a small, deterministic role split for the team.

Used by ai-team-strands-controlled-aggression. It replaces lib/brain.py for
that team with something much narrower: it never decides what to do on the
ball (the LLM or the fallback does that), it only answers the coordination
questions an LLM gets wrong when 5 agents decide independently:

  - who presses the carrier (exactly one player)
  - who covers the passing lane (one player)
  - who the DEF and MID mark (their most advanced runners, never the same one)
  - which forward stays up at halfway for the counter, and which one comes back

Every agent sees the same state and runs the same ranking, so the five
players agree without talking to each other.

Three entry points:
  summarize(game_state, team_id, pid, label)   state summary + "Team plan" block for the LLM
  build_team_fallback(cfg)                     fallback that plays the same plan
  commands_fit_ball(cmds, game_state, team_id, pid)
                                               False when the LLM's command can't work
                                               (SHOOT/PASS without the ball, PRESS with it)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Callable

from fallback import FallbackConfig, build_fallback
from state import (
    _ball_is_free, _is_my_team, _player_idx, _resolve_holder,
    get_goal_positions, holder_is_me, summarize_state,
)

# The GK only goes for a loose ball this close to his own goal.
GK_CLAIM_RADIUS = 16.0
# The GK never steps further out than this from his goal line.
GK_MAX_OUT = 12.0
# A pressed carrier further than this is not worth sprinting to.
PRESS_MAX_DIST = 35.0
# The DEF / MID only mark a runner this close to our goal; further out they hold or cover.
DEF_MARK_RANGE = 40.0
MID_MARK_RANGE = 28.0
# Channels (y) the forwards keep, so they don't run into each other.
FWD_CHANNEL_Y = {3: -10.0, 4: 10.0}

ON_BALL_TYPES = {"SHOOT", "PASS", "GK_DISTRIBUTE"}
OFF_BALL_TYPES = {"PRESS_BALL", "MARK", "INTERCEPT", "SLIDE_TACKLE", "FOLLOW_PLAYER"}

Point = tuple[float, float]


def _xy(p: dict | None) -> Point:
    pos = (p or {}).get("position") or {}
    return float(pos.get("x", 0) or 0), float(pos.get("y", 0) or 0)


def _d(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


@dataclass
class Assignment:
    phase: str                 # ON_BALL, OURS, THEIRS, LOOSE, UNKNOWN
    role: str                  # ON_BALL, PRESS, COVER, MARK, CHASE, SUPPORT, HOLD, GUARD
    reason: str
    command: dict | None       # None only for ON_BALL (the LLM / fallback decides)
    presser: int | None = None
    holder_pid: int | None = None


def _cmd(cmd_type: str, pid: int, team_id: int, params: dict, duration: int = 0) -> dict:
    return {"commandType": cmd_type, "playerId": pid, "teamId": team_id,
            "parameters": params, "duration": duration}


def _move(pid: int, team_id: int, target: Point, sprint: bool) -> dict:
    x = max(-55.0, min(55.0, target[0]))
    y = max(-35.0, min(35.0, target[1]))
    return _cmd("MOVE_TO", pid, team_id, {"target_x": round(x, 1), "target_y": round(y, 1), "sprint": bool(sprint)})


def _seg_dist(p: Point, a: Point, b: Point) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dy * dy
    if l2 == 0:
        return _d(p, a)
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2))
    return _d(p, (a[0] + t * dx, a[1] + t * dy))


def best_pass(pid: int, my_pos: Point, ours: dict[int, Point], theirs: dict[int, Point],
              direction: int) -> tuple[int, str] | None:
    """Teammate with a clear lane (no opponent within 2.5 of it) and space, favouring forward progress."""
    best, best_score = None, -1e9
    for i, p in ours.items():
        if i in (0, pid):
            continue
        length = _d(my_pos, p)
        if length < 4 or length > 45:
            continue
        lane = min((_seg_dist(o, my_pos, p) for o in theirs.values()), default=99.0)
        if lane < 2.5:
            continue
        space = min((_d(o, p) for o in theirs.values()), default=99.0)
        gain = (p[0] - my_pos[0]) * direction
        score = gain + 0.8 * min(space, 12) - (6 if length > 30 else 0)
        if score > best_score:
            kind = "THROUGH" if gain > 6 and space > 5 else "GROUND"
            best, best_score = (i, kind), score
    return best


def _on_ball_facts(pid, my_pos, ours, theirs, opp_goal_x, direction) -> str:
    d_goal = abs(my_pos[0] - opp_goal_x)
    near = min((_d(o, my_pos) for i, o in theirs.items() if i != 0), default=99.0)
    bp = best_pass(pid, my_pos, ours, theirs, direction)
    pass_txt = f"P{bp[0]} ({bp[1]})" if bp else "none open"
    return (f"you have the ball. distOppGoal={d_goal:.0f}, nearest outfield opponent {near:.0f} away, "
            f"best open pass: {pass_txt}")


def assign(game_state: dict, team_id: int, pid: int) -> Assignment | None:
    """This player's job this tick, or None when he isn't in the state."""
    players = game_state.get("players") or []
    me = next((p for p in players if _player_idx(p) == pid and _is_my_team(p, team_id)), None)
    if me is None:
        return None

    ball = game_state.get("ball") or {}
    bpos = ball.get("position") or {}
    ball_xy = (float(bpos.get("x", 0) or 0), float(bpos.get("y", 0) or 0))
    my_goal_x, opp_goal_x = get_goal_positions(team_id)
    my_goal = (my_goal_x, 0.0)
    direction = 1 if team_id == 0 else -1

    ours = {_player_idx(p): _xy(p) for p in players if _is_my_team(p, team_id)}
    theirs = {_player_idx(p): _xy(p) for p in players if not _is_my_team(p, team_id)}
    my_pos = ours[pid]

    def in_our_half(p: Point) -> bool:
        return p[0] * direction < 0

    free = _ball_is_free(ball) is True
    holder = None if free else _resolve_holder(ball, players)
    claimed = isinstance(ball.get("possessionAgentId"), str) or ball.get("possessionPlayerId") is not None
    if holder is None:
        phase = "UNKNOWN" if claimed and not free else "LOOSE"
    elif _is_my_team(holder, team_id):
        phase = "ON_BALL" if _player_idx(holder) == pid else "OURS"
    else:
        phase = "THEIRS"
    holder_pid = _player_idx(holder) if holder is not None else None

    if phase == "ON_BALL":
        return Assignment(phase, "ON_BALL", _on_ball_facts(pid, my_pos, ours, theirs, opp_goal_x, direction),
                          None, holder_pid=holder_pid)

    # Goalkeeper: guard the goal, only claim loose balls close to it.
    gk_guard = (my_goal_x + direction * 3.0, max(-6.0, min(6.0, ball_xy[1] * 0.3)))

    # Who goes to the ball: nearest eligible player. Same ranking on every agent.
    target = ball_xy if phase != "THEIRS" else _xy(holder)
    eligible = []
    for i, p in ours.items():
        if i == 0:
            if phase == "LOOSE" and _d(ball_xy, my_goal) < GK_CLAIM_RADIUS:
                eligible.append(i)
            continue
        if i == 1 and not in_our_half(target):
            continue          # DEF stays home when the ball is in their half
        eligible.append(i)
    order = sorted(eligible, key=lambda i: (_d(ours[i], target), i))
    first = order[0] if order else None
    second = order[1] if len(order) > 1 else None

    # Their most advanced runners (not the GK, not the carrier), nearest our goal first.
    runners = sorted(
        (i for i in theirs if i != 0 and i != (holder_pid if phase == "THEIRS" else -1)),
        key=lambda i: (_d(theirs[i], my_goal), i),
    )

    def mark_target(for_pid: int) -> int | None:
        """DEF takes the most advanced runner, MID the next one (or the first if DEF is busy)."""
        taken = set()
        if for_pid == 2 and first != 1 and runners:
            taken.add(runners[0])              # DEF has the first runner
        free_runners = [r for r in runners if r not in taken]
        return free_runners[0] if free_runners else None

    if pid == 0:
        if phase == "LOOSE" and first == 0:
            return Assignment(phase, "CHASE", "loose ball close to our goal and you are nearest: claim it",
                              _move(0, team_id, ball_xy, True), presser=first, holder_pid=holder_pid)
        limit = my_goal_x + direction * GK_MAX_OUT
        gx = min(gk_guard[0], limit) if direction == 1 else max(gk_guard[0], limit)
        return Assignment(phase, "GUARD", "stay between the ball and the centre of our goal",
                          _move(0, team_id, (gx, gk_guard[1]), False), presser=first, holder_pid=holder_pid)

    if phase in ("THEIRS", "LOOSE") and pid == first:
        if phase == "THEIRS":
            if _d(my_pos, target) <= PRESS_MAX_DIST:
                return Assignment(phase, "PRESS", f"you are our nearest player to their carrier P{holder_pid}",
                                  _cmd("PRESS_BALL", pid, team_id, {"intensity": 0.9}, 3),
                                  presser=first, holder_pid=holder_pid)
        else:
            return Assignment(phase, "CHASE", "you are our nearest player to the loose ball: win it",
                              _move(pid, team_id, ball_xy, True), presser=first, holder_pid=holder_pid)

    if phase == "OURS":
        if pid in FWD_CHANNEL_Y:
            tgt = (opp_goal_x * 0.55, FWD_CHANNEL_Y[pid])
            # Step out of a defender's shadow.
            near = min(theirs.values(), key=lambda o: _d(o, tgt), default=None)
            if near is not None and _d(near, tgt) < 6:
                tgt = (tgt[0], tgt[1] + (6.0 if near[1] <= tgt[1] else -6.0))
            return Assignment(phase, "SUPPORT", "teammate has the ball: run into your channel for a pass",
                              _move(pid, team_id, tgt, _d(my_pos, tgt) > 6), holder_pid=holder_pid)
        if pid == 2:
            tgt = (ball_xy[0] - direction * 8.0, ball_xy[1] * 0.5)
            return Assignment(phase, "SUPPORT", "teammate has the ball: stay 8 behind it as the safe outlet",
                              _move(pid, team_id, tgt, False), holder_pid=holder_pid)
        # DEF: rest defence, never past our own half.
        return Assignment(phase, "HOLD", "rest defence: hold the middle of our half against the counter",
                          _move(pid, team_id, (my_goal_x * 0.55, ball_xy[1] * 0.2), False), holder_pid=holder_pid)

    if phase in ("THEIRS", "LOOSE"):
        if pid == second and pid != 1:
            if phase == "THEIRS" and in_our_half(target) and _d(my_pos, target) <= PRESS_MAX_DIST:
                return Assignment(phase, "PRESS", f"carrier P{holder_pid} is in our half: double up on him",
                                  _cmd("PRESS_BALL", pid, team_id, {"intensity": 0.8}, 3),
                                  presser=first, holder_pid=holder_pid)
            return Assignment(phase, "COVER", "second nearest: step into the passing lane and win the ball",
                              _cmd("INTERCEPT", pid, team_id, {"aggressive": True}, 2),
                              presser=first, holder_pid=holder_pid)
        # Mark only runners close to our goal, and only while they have the ball.
        if phase == "THEIRS" and pid in (1, 2):
            tgt = mark_target(pid)
            limit = DEF_MARK_RANGE if pid == 1 else MID_MARK_RANGE
            if tgt is not None and _d(theirs[tgt], my_goal) < limit:
                return Assignment(phase, "MARK", f"mark P{tgt}, their runner closest to our goal",
                                  _cmd("MARK", pid, team_id, {"target_player_id": tgt,
                                                              "tightness": "TIGHT" if pid == 1 else "LOOSE"}, 3),
                                  presser=first, holder_pid=holder_pid)
        if pid == 2:
            return Assignment(phase, "COVER", "read the next pass and cut it out",
                              _cmd("INTERCEPT", pid, team_id, {"aggressive": phase == "LOOSE"}, 2),
                              presser=first, holder_pid=holder_pid)
        if pid == 1:
            gy = max(-12.0, min(12.0, ball_xy[1] * 0.4))
            return Assignment(phase, "HOLD", "stay between the ball and our goal",
                              _move(pid, team_id, (my_goal_x * 0.6, gy), False),
                              presser=first, holder_pid=holder_pid)
        if pid in FWD_CHANNEL_Y:
            # The forward who is neither pressing nor covering waits at halfway for the counter.
            tgt = (opp_goal_x * 0.05, FWD_CHANNEL_Y[pid])
            return Assignment(phase, "HOLD", "wait at halfway in your channel for the counter-attack",
                              _move(pid, team_id, tgt, False), presser=first, holder_pid=holder_pid)
        return Assignment(phase, "HOLD", "hold your position between the ball and our goal",
                          _move(pid, team_id, (my_goal_x * 0.5, ball_xy[1] * 0.3), False),
                          presser=first, holder_pid=holder_pid)

    # UNKNOWN possession: hold shape.
    home = {1: (my_goal_x * 0.55, 0.0), 2: (ball_xy[0] * 0.5, ball_xy[1] * 0.3)}
    tgt = home.get(pid, (opp_goal_x * 0.3, FWD_CHANNEL_Y.get(pid, 0.0)))
    return Assignment(phase, "HOLD", "possession unclear: hold your position",
                      _move(pid, team_id, tgt, False), holder_pid=holder_pid)


# ---------------------------------------------------------------------------
# LLM summary
# ---------------------------------------------------------------------------

def format_plan(a: Assignment, pid: int) -> str:
    ball = {"ON_BALL": "YOU have it", "OURS": f"OURS (P{a.holder_pid})",
            "THEIRS": f"THEIRS (their P{a.holder_pid})", "LOOSE": "LOOSE",
            "UNKNOWN": "unclear"}[a.phase]
    lines = ["## Team plan this tick (exact positions, all 5 agents see the same plan)", f"Ball: {ball}"]
    if a.presser is not None:
        lines.append(f"Our player going to the ball: P{a.presser}" + (" (YOU)" if a.presser == pid else ""))
    lines.append(f"YOUR JOB: {a.role} - {a.reason}")
    if a.command is not None:
        cmd = {k: v for k, v in a.command.items() if k != "teamId"}
        lines.append("Suggested command: " + json.dumps([cmd], separators=(",", ":")))
    return "\n".join(lines)


_CHAT_KEYS = ("message", "text", "content", "instruction", "msg")


def coach_messages(game_state: dict, limit: int = 3) -> list[str]:
    """Latest coach messages from gameState.teamChat, oldest first."""
    chat = game_state.get("teamChat")
    if not isinstance(chat, list):
        return []
    out = []
    for entry in chat:
        if isinstance(entry, str) and entry.strip():
            out.append(entry.strip()[:200])
        elif isinstance(entry, dict):
            text = next((entry[k] for k in _CHAT_KEYS if isinstance(entry.get(k), str) and entry[k].strip()), None)
            if text:
                out.append(text.strip()[:200])
    return out[-limit:]


def summarize(game_state: dict, team_id: int, pid: int, position_label: str) -> str:
    """Drop-in summarize_fn: the normal state summary, the team plan and coach messages."""
    out = summarize_state(game_state, team_id, pid, position_label)
    a = assign(game_state, team_id, pid)
    if a is not None:
        out += "\n\n" + format_plan(a, pid)
    coach = coach_messages(game_state)
    if coach:
        out += "\n\n## Coach (oldest first, LAST is current)\n" + "\n".join(f'- "{m}"' for m in coach)
    return out


# Shared by the five system prompts of ai-team-strands-controlled-aggression.
TEAM_RULES = """## Team rules (all 5 players)
- hasBall on the YOUR PLAYER line is the truth. SHOOT, PASS and GK_DISTRIBUTE only when hasBall=True. Without the ball they do nothing and you lose the tick.
- When hasBall=True never return PRESS_BALL, MARK or INTERCEPT. The Team plan line "YOUR JOB: ON_BALL" gives distOppGoal, the nearest opponent and the best open pass. Act on the ball every tick: shoot or pass when your rules say so, don't keep dribbling into defenders.
- When hasBall=False, return the "Suggested command" from the Team plan unchanged. Only ONE player is sent to the ball; if YOUR JOB is not PRESS or CHASE, do NOT press.
- If the Coach block is present, its LAST message overrides the plan when it names you, your position or the whole team.
- Never SLIDE_TACKLE (fouls and cards).
- PlayMode KICK_OFF with hasBall=True: PASS "GROUND" to the nearest teammate at once."""


# ---------------------------------------------------------------------------
# Fallback + validation
# ---------------------------------------------------------------------------

def build_team_fallback(cfg: FallbackConfig) -> Callable[[dict, int, int], list[dict]]:
    """Off the ball: the team plan. On it: shoot in range, else release the
    ball to an open teammate when pressed (MID/DEF: whenever one is open),
    else the position's normal fallback (dribble / pass / distribute)."""
    on_ball = build_fallback(cfg)

    def fallback_commands(game_state: dict, team_id: int, pid: int) -> list[dict]:
        a = assign(game_state, team_id, pid)
        if a is None:
            return on_ball(game_state, team_id, pid)
        if a.command is not None:
            return [a.command]
        if pid == 0 or cfg.possession_action == "GK_DISTRIBUTE":
            return on_ball(game_state, team_id, pid)

        players = game_state.get("players") or []
        ours = {_player_idx(p): _xy(p) for p in players if _is_my_team(p, team_id)}
        theirs = {_player_idx(p): _xy(p) for p in players if not _is_my_team(p, team_id)}
        my_pos = ours[pid]
        _, opp_goal_x = get_goal_positions(team_id)
        direction = 1 if team_id == 0 else -1
        if abs(my_pos[0] - opp_goal_x) < cfg.shoot_threshold:
            return on_ball(game_state, team_id, pid)          # position fallback shoots
        pressed = min((_d(o, my_pos) for i, o in theirs.items() if i != 0), default=99.0) < 5
        bp = best_pass(pid, my_pos, ours, theirs, direction)
        if bp and (pressed or cfg.possession_action in ("PASS", "SHOOT_OR_PASS")):
            return [_cmd("PASS", pid, team_id, {"target_player_id": bp[0], "type": bp[1]})]
        return on_ball(game_state, team_id, pid)

    return fallback_commands


def commands_fit_ball(commands: list[dict], game_state: dict, team_id: int, pid: int) -> bool:
    """False when a command can't do anything given who has the ball.

    SHOOT / PASS / GK_DISTRIBUTE without the ball are ignored by the server,
    and the player keeps his previous command: a wasted tick. PRESS / MARK /
    INTERCEPT while carrying the ball stalls the attack.
    """
    has = holder_is_me(game_state.get("ball") or {}, game_state.get("players") or [], team_id, pid)
    for c in commands:
        t = c.get("commandType")
        if t in ON_BALL_TYPES and not has:
            return False
        if t in OFF_BALL_TYPES and has:
            return False
    return True

COMMANDS_AND_FIELD = """## Commands (commandType -> parameters)
- MOVE_TO: target_x (float), target_y (float), sprint (bool)
- PASS: target_player_id (int, teammate 1-4), type ("GROUND"|"AERIAL"|"THROUGH") - only with the ball
- SHOOT: aim_location ("TL"|"TR"|"BL"|"BR"|"CENTER"), power (0.0-1.0) - only with the ball
- GK_DISTRIBUTE: target_player_id (int), method ("THROW"|"KICK") - GK only, only with the ball
- PRESS_BALL: intensity (0.0-1.0)
- MARK: target_player_id (int, opponent), tightness ("LOOSE"|"TIGHT")
- INTERCEPT: aggressive (bool)

## Field
- x roughly -55..55, y roughly -35..35. Use "Your goal at x=" and "Opponent goal at x=" from the state; never assume a direction.
- The ball never goes out of play."""


def response_rules(pid: int) -> str:
    return (f"## Response\nReturn ONLY a JSON array with exactly ONE command for player {pid}. "
            "Use JSON true/false. No text before or after.\n"
            f'Example: [{{"commandType":"MOVE_TO","playerId":{pid},"parameters":{{"target_x":0,"target_y":0,"sprint":false}},"duration":0}}]')
