"""Aggressive team plan for ai-team-strands-extremely-aggressive.

Same idea as lib/team_roles.py (every agent runs the same deterministic ranking
on the same state, so the five players agree without talking), with the
extremely-aggressive identity:

  - 2 pressers: the two outfield players closest to the ball / carrier. Never the GK.
    The DEF only takes part when the ball is in our half.
  - FWD1 / FWD2 keep the channels y=-10 / y=+10 and stay high.
  - MID is the second striker when we have the ball.
  - DEF is the rest defence while we attack: he stays at the halfway line or
    beyond it (progress >= 0, so x >= 0 for HOME, x <= 0 for AWAY) and drops back
    to our half when they have the ball.
  - GK is a bounded sweeper-keeper: 0.55 of the way to our goal when we have the
    ball and it is safe, 0.75 neutral, and 0.92 (nearly on the line) as soon as
    there is danger: they have the ball in our half, an opponent outfield player
    is within GK_DANGER_RADIUS of our goal, or the ball is in our half moving
    toward our goal. Retreat always beats sweep.

Direction always comes from teamId (get_goal_positions); nothing is hard-coded.
assign() returns the same Assignment dataclass as team_roles.assign.
"""

from __future__ import annotations

from state import (
    _ball_is_free, _is_my_team, _player_idx, _resolve_holder, get_goal_positions,
)
from team_roles import (
    FWD_CHANNEL_Y, GK_CLAIM_RADIUS, PRESS_MAX_DIST, Assignment, _cmd, _d, _move,
    _on_ball_facts, _xy,
)

# GK x as a fraction of his own goal x (0.55 = 30.25 from the centre, 0.92 = 50.6, nearly on the line).
GK_SWEEP_FRACTION = 0.55    # we have the ball and there is no danger
GK_NEUTRAL_FRACTION = 0.75  # nobody has the ball / no danger
GK_RETREAT_FRACTION = 0.92  # danger: stay on the line
GK_DANGER_RADIUS = 25.0     # an opponent outfield player this close to our goal triggers the retreat
GK_SAFE_RADIUS = 20.0       # the GK only leaves his line (claim / distribute) if no opponent is this close to the ball or goal
GK_MAX_Y = 6.0
GK_HOLD_TOL = 1.5           # already this close to the retreat spot: issue SET_STANCE 2 instead of MOVE_TO
MAX_PRESSERS = 2
FWD_ATTACK_X = 0.8      # fraction of the opponent goal x the forwards run to
MID_ATTACK_X = 0.6
FWD_WAIT_X = 0.1        # forwards wait just past halfway when they don't have the ball
DEF_HOME_X = 0.3        # DEF depth (fraction of our goal x) when they have the ball


def gk_target_x(my_goal_x: float, our_ball: bool, retreat: bool) -> float:
    """x the GK stands at. Retreat (danger) dominates sweep; sign comes from my_goal_x."""
    if retreat:
        return my_goal_x * GK_RETREAT_FRACTION
    if our_ball:
        return my_goal_x * GK_SWEEP_FRACTION
    return my_goal_x * GK_NEUTRAL_FRACTION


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

    def in_our_half(p) -> bool:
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

    our_ball = phase == "OURS"

    # Pressers: the two closest eligible outfield players. Same ranking on every agent.
    target = ball_xy if phase != "THEIRS" else _xy(holder)
    eligible = [i for i in ours if i != 0 and not (i == 1 and not in_our_half(target))]
    order = sorted(eligible, key=lambda i: (_d(ours[i], target), i))
    pressers = order[:MAX_PRESSERS] if phase in ("THEIRS", "LOOSE") else []
    first = pressers[0] if pressers else None

    def result(role, reason, command):
        return Assignment(phase, role, reason, command, presser=first, holder_pid=holder_pid)

    # --- GK: sweeper-keeper that stays on his line when there is danger ---
    if pid == 0:
        outfield = [p for i, p in theirs.items() if i != 0]
        bvel = ball.get("velocity") or {}
        toward_goal = float(bvel.get("x", 0) or 0) * direction < -0.5
        danger = ((phase == "THEIRS" and in_our_half(_xy(holder)))
                  or any(_d(p, my_goal) <= GK_DANGER_RADIUS for p in outfield)
                  or (in_our_half(ball_xy) and toward_goal))
        safe = not any(_d(p, ball_xy) < GK_SAFE_RADIUS or _d(p, my_goal) < GK_SAFE_RADIUS
                       for p in theirs.values())
        nearest = min(ours, key=lambda i: (_d(ours[i], ball_xy), i))
        if phase == "LOOSE" and _d(ball_xy, my_goal) < GK_CLAIM_RADIUS and nearest == 0 and safe:
            return result("CHASE", "loose ball close to our goal, you are nearest and no opponent within 20: claim it",
                          _move(0, team_id, ball_xy, True))
        gx = gk_target_x(my_goal_x, our_ball, danger)
        gy = max(-GK_MAX_Y, min(GK_MAX_Y, ball_xy[1] * 0.3))
        if danger:
            why = (f"danger (they attack, an opponent within {GK_DANGER_RADIUS:.0f} of our goal, or the ball "
                   f"comes at us): stay on your line at 0.92 of the way to our goal, y follows the ball")
            if _d(my_pos, (gx, gy)) <= GK_HOLD_TOL:
                return result("GUARD", why, _cmd("SET_STANCE", 0, team_id, {"stance": 2}, 0))
            return result("GUARD", why, _move(0, team_id, (gx, gy), _d(my_pos, (gx, gy)) > 6))
        why = ("we have the ball and it is safe: sweep up to 0.55 of the way to our goal" if our_ball
               else "no danger: stand at 0.75 of the way to our goal")
        return result("GUARD", why, _move(0, team_id, (gx, gy), False))

    # --- the two pressers ---
    if pid in pressers:
        rank = pressers.index(pid)
        if phase == "THEIRS" and _d(my_pos, target) <= PRESS_MAX_DIST:
            return result("PRESS", f"you are #{rank + 1} closest to their carrier P{holder_pid}: close him down",
                          _cmd("PRESS_BALL", pid, team_id, {"intensity": 1.0 if rank == 0 else 0.9}, 3))
        if phase == "LOOSE":
            if rank == 0:
                return result("CHASE", "you are the closest to the loose ball: win it",
                              _move(pid, team_id, ball_xy, True))
            return result("COVER", "second closest to the loose ball: cut it off",
                          _cmd("INTERCEPT", pid, team_id, {"aggressive": True}, 2))

    # --- off the ball, not pressing ---
    if phase == "UNKNOWN":
        home = {1: (my_goal_x * DEF_HOME_X, 0.0), 2: (opp_goal_x * 0.2, 0.0)}
        tgt = home.get(pid, (opp_goal_x * 0.3, FWD_CHANNEL_Y.get(pid, 0.0)))
        return result("HOLD", "possession unclear: hold your position", _move(pid, team_id, tgt, False))

    if pid in FWD_CHANNEL_Y:
        cy = FWD_CHANNEL_Y[pid]
        if our_ball:
            tgt = (opp_goal_x * FWD_ATTACK_X, cy)
            near = min(theirs.values(), key=lambda o: _d(o, tgt), default=None)
            if near is not None and _d(near, tgt) < 6:       # step out of a defender's shadow
                tgt = (tgt[0], tgt[1] + (6.0 if near[1] <= tgt[1] else -6.0))
            return result("SUPPORT", f"teammate has the ball: run into your channel y={cy:+.0f} for the pass",
                           _move(pid, team_id, tgt, _d(my_pos, tgt) > 6))
        return result("HOLD", f"stay high in your channel y={cy:+.0f}, ready for the counter",
                      _move(pid, team_id, (opp_goal_x * FWD_WAIT_X, cy), False))

    if pid == 2:
        if our_ball:
            tgt = (opp_goal_x * MID_ATTACK_X, -ball_xy[1] * 0.4)
            return result("SUPPORT", "second striker: arrive at the edge of the box, opposite side of the ball",
                          _move(pid, team_id, tgt, _d(my_pos, tgt) > 6))
        return result("COVER", "third closest: read the next pass and cut it out",
                      _cmd("INTERCEPT", pid, team_id, {"aggressive": True}, 2))

    # DEF: rest defence.
    if our_ball:
        tgt = (direction * 5.0, max(-8.0, min(8.0, ball_xy[1] * 0.2)))
        return result("HOLD", "rest defence: stay in the centre at halfway, never deeper than the halfway line",
                      _move(pid, team_id, tgt, False))
    tgt = (my_goal_x * DEF_HOME_X, max(-10.0, min(10.0, ball_xy[1] * 0.3)))
    return result("HOLD", "they have the ball: drop between the ball and our goal",
                  _move(pid, team_id, tgt, False))


def format_plan(a: Assignment, pid: int) -> str:
    """The 'YOUR JOB this tick' block for the LLM summary."""
    import json
    ball = {"ON_BALL": "YOU have it", "OURS": f"OURS (P{a.holder_pid})",
            "THEIRS": f"THEIRS (their P{a.holder_pid})", "LOOSE": "LOOSE",
            "UNKNOWN": "unclear"}[a.phase]
    lines = ["## YOUR JOB this tick (aggressive team plan, all 5 agents see the same plan)", f"Ball: {ball}"]
    if a.presser is not None:
        lines.append(f"Our player going to the ball: P{a.presser}" + (" (YOU)" if a.presser == pid else ""))
    lines.append(f"YOUR JOB: {a.role} - {a.reason}")
    if a.command is not None:
        cmd = {k: v for k, v in a.command.items() if k != "teamId"}
        lines.append("Suggested command: " + json.dumps([cmd], separators=(",", ":")))
    return "\n".join(lines)
