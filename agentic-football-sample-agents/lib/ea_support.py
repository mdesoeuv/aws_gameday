"""Helpers for ai-team-strands-extremely-aggressive: coach messages, stamina, kickoff.

- ea_summarize: normal state summary plus the latest coach messages (gameState.teamChat).
- ea_fallback:  wraps a rule-based fallback so it follows the same prompt rules
                (no sprint when TIRED unless pressing, KICK_OFF with the ball -> PASS GROUND).
"""

from __future__ import annotations

from typing import Callable

from brain import (
    EMPTY_NET_GK_DIST, EMPTY_NET_RANGE, LANE_OPEN, _d, alone_vs_keeper, build_world,
    lane_clearance, shot_aim,
)
from fallback import FallbackConfig, build_fallback
from light_memory import get_memory
from state import _is_my_team, _player_idx, dist, holder_is_me, summarize_state
from tactics import TIRED_BELOW, normalize_stamina
from team_roles import coach_messages, commands_fit_ball
from team_roles_aggressive import assign, format_plan

KICKOFF_PLAY_MODE = "KICK_OFF"


def ea_summarize(game_state: dict, team_id: int, pid: int, position_label: str) -> str:
    """summarize_fn: state summary + coach block (3 latest messages, last is current)."""
    out = summarize_state(game_state, team_id, pid, position_label)
    coach = coach_messages(game_state, limit=3)
    if coach:
        out += "\n\n## Coach (oldest first, LAST is current)\n" + "\n".join(f'- "{m}"' for m in coach)
    return out


def _me(game_state: dict, team_id: int, pid: int) -> dict | None:
    return next(
        (p for p in game_state.get("players", [])
         if _player_idx(p) == pid and _is_my_team(p, team_id)),
        None,
    )


def is_tired(me: dict | None) -> bool:
    stam = normalize_stamina((me or {}).get("stamina"))
    return stam is not None and stam < TIRED_BELOW


def ea_fallback(base_fn: Callable[[dict, int, int], list[dict]]) -> Callable[[dict, int, int], list[dict]]:
    """Wrap a fallback function with the kickoff and stamina rules of the EA prompts."""

    def fallback(game_state: dict, team_id: int, pid: int) -> list[dict]:
        players = game_state.get("players", [])
        ball = game_state.get("ball", {})
        me = _me(game_state, team_id, pid)

        # KICK_OFF with the ball: PASS GROUND to the nearest forward (field players only).
        if (
            pid != 0
            and me is not None
            and game_state.get("playMode") == KICKOFF_PLAY_MODE
            and holder_is_me(ball, players, team_id, pid)
        ):
            forwards = [
                p for p in players
                if _is_my_team(p, team_id) and _player_idx(p) in (3, 4) and _player_idx(p) != pid
            ]
            if forwards:
                pos = me.get("position", {})
                target = min(forwards, key=lambda p: dist(p.get("position", {}), pos))
                return [{
                    "commandType": "PASS", "playerId": pid, "teamId": team_id,
                    "parameters": {"target_player_id": _player_idx(target), "type": "GROUND"},
                    "duration": 0,
                }]

        cmds = base_fn(game_state, team_id, pid)

        # TIRED: no sprint, except when chasing the ball (PRESS_BALL / INTERCEPT are not MOVE_TO).
        if is_tired(me):
            for c in cmds:
                if c.get("commandType") == "MOVE_TO" and isinstance(c.get("parameters"), dict):
                    c["parameters"]["sprint"] = False
        return cmds

    return fallback


# ---------------------------------------------------------------------------
# Aggressive team plan + shot aim + light memory (phases 5-6)
# ---------------------------------------------------------------------------

def empty_goal(w) -> bool:
    """Their keeper is far off his line (or absent) and no outfield opponent blocks the lane."""
    gk = w.opponents.get(0)
    gk_off = abs(gk[0] - w.opp_goal[0]) if gk else 99.0
    outfield = [p for i, p in w.opponents.items() if i != 0]
    return (gk_off > EMPTY_NET_GK_DIST and _d(w.pos, w.opp_goal) < EMPTY_NET_RANGE
            and lane_clearance(w.pos, w.opp_goal, outfield) > LANE_OPEN)


def pick_aim(w, height: str = "B") -> str:
    """CENTER when the keeper is far off his line, else the corner opposite him (brain.shot_aim)."""
    gk = w.opponents.get(0)
    if gk is not None and abs(gk[0] - w.opp_goal[0]) > 25 and empty_goal(w):
        return "CENTER"
    return shot_aim(w, height)


def shot_hint(game_state: dict, team_id: int, pid: int) -> str:
    """One line for the LLM when this player has the ball: where to aim, or that the goal is open."""
    if pid == 0:
        return ""
    w = build_world(game_state, team_id, pid)
    if w is None or not w.i_have_ball:
        return ""
    aim = pick_aim(w, "B")
    if empty_goal(w):
        return f'Shot hint: EMPTY GOAL (keeper off his line). SHOOT aim_location "{aim}" power 1.0 now.'
    if alone_vs_keeper(w):
        return f'Shot hint: ALONE vs the keeper. SHOOT aim_location "{aim}" power 1.0.'
    return f'Shot hint: when you shoot, aim_location "{aim}" (corner opposite their keeper).'


def ea_plan_summarize(game_state: dict, team_id: int, pid: int, position_label: str) -> str:
    """summarize_fn: state + YOUR JOB this tick + shot hint + coach block + light memory."""
    mem = get_memory(team_id, pid)
    mem.observe(game_state, team_id)
    out = summarize_state(game_state, team_id, pid, position_label)
    a = assign(game_state, team_id, pid)
    if a is not None:
        out += "\n\n" + format_plan(a, pid)
        if a.phase == "ON_BALL":
            hint = shot_hint(game_state, team_id, pid)
            if hint:
                out += "\n" + hint
    coach = coach_messages(game_state, limit=3)
    if coach:
        out += "\n\n## Coach (oldest first, LAST is current)\n" + "\n".join(f'- "{m}"' for m in coach)
    memo = mem.summary(game_state, team_id)
    if memo:
        out += "\n\n" + memo
    return out


def ea_validate(commands: list[dict], game_state: dict, team_id: int, pid: int) -> bool:
    """validate_fn: commands_fit_ball, and remember the LLM's order when it is accepted."""
    ok = commands_fit_ball(commands, game_state, team_id, pid)
    if ok:
        get_memory(team_id, pid).record_orders(commands, game_state, team_id, pid)
    return ok


def _with_shot_rules(base: Callable[[dict, int, int], list[dict]], cfg: FallbackConfig):
    """On the ball (not GK): empty goal / alone vs keeper -> SHOOT; every SHOOT aims away from the keeper."""

    def fn(game_state: dict, team_id: int, pid: int) -> list[dict]:
        w = build_world(game_state, team_id, pid) if pid != 0 else None
        if w is not None and w.i_have_ball:
            height = cfg.shoot_aim[0] if cfg.shoot_aim[:1] in ("T", "B") else "B"
            if empty_goal(w) or alone_vs_keeper(w):
                aim = pick_aim(w, height)
                return [{"commandType": "SHOOT", "playerId": pid, "teamId": team_id,
                         "parameters": {"aim_location": aim, "power": 1.0}, "duration": 0}]
        cmds = base(game_state, team_id, pid)
        if w is not None and w.i_have_ball:
            height = cfg.shoot_aim[0] if cfg.shoot_aim[:1] in ("T", "B") else "B"
            for c in cmds:
                if c.get("commandType") == "SHOOT" and isinstance(c.get("parameters"), dict):
                    c["parameters"]["aim_location"] = shot_aim(w, height)
        return cmds

    return fn


def ea_team_fallback(cfg: FallbackConfig) -> Callable[[dict, int, int], list[dict]]:
    """Fallback for the EA agents: team plan off the ball, shot rules on it, kickoff and
    stamina rules around it, and the result recorded in the light memory."""

    def plan_fallback(game_state: dict, team_id: int, pid: int) -> list[dict]:
        a = assign(game_state, team_id, pid)
        if a is not None and a.command is not None:
            return [a.command]
        return on_ball(game_state, team_id, pid)

    on_ball = _with_shot_rules(build_fallback(cfg), cfg)
    wrapped = ea_fallback(plan_fallback)

    def fallback(game_state: dict, team_id: int, pid: int) -> list[dict]:
        mem = get_memory(team_id, pid)
        mem.observe(game_state, team_id)
        cmds = wrapped(game_state, team_id, pid)
        mem.record_orders(cmds, game_state, team_id, pid)
        return cmds

    return fallback
