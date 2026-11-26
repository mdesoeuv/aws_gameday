"""Geometry-based decision engine for single-player agents ("the brain").

Used by ai-team-strands-controlled-aggression through tactics.Tactics. It reads
the same FallbackConfig per mode as fallback.build_fallback(), but decides with
geometry instead of fixed targets:

  On the ball   shoot when close or when the keeper is off his line (empty net),
                aim at the corner away from the keeper, otherwise pick the best
                pass (open lane, open receiver, forward progress) or dribble
                down the lane furthest from defenders.
  Loose ball    exactly one player chases it: the nearest eligible teammate.
  They have it  the nearest eligible teammate presses, the second covers the
                passing lane with INTERCEPT, the rest hold shape. The defender
                marks the most dangerous opponent.
  We have it    forwards run into space in their channel, shifted away from the
                nearest defender; others hold their positions.

Every agent sees the same state and runs the same ranking, so the five players
agree on who presses and who chases without talking to each other.

decide() returns a Decision with the commands, whether the situation is urgent
(on the ball, chasing a loose ball, kickoff with the ball: answer now, don't
wait for an LLM) and a one-line reason that is shown to the LLM.

Unverified assumptions, see GAME_RULES.md "Notes on the sample code":
  - aim_location L/R is from the shooter's point of view (facing the opponent
    goal, left is +y for HOME and -y for AWAY). Set AIM_SIDE_FLIP=1 to invert.
  - The goal mouth is centred on y=0.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

from fallback import FallbackConfig, _default_pos
from state import (
    _ball_is_free, _is_my_team, _player_idx, _resolve_holder, get_goal_positions,
)

ROLE_BY_ID = {0: "GK", 1: "DEF", 2: "MID", 3: "FWD", 4: "FWD"}

# Keeper further than this from his goal line counts as off his line.
EMPTY_NET_GK_DIST = 15.0
# Longest shot worth taking at an empty net.
EMPTY_NET_RANGE = 55.0
# Alone in front of goal (only the keeper to beat): shoot from up to this far,
# whatever the role's shoot_threshold. Further out, keep running at goal.
ALONE_SHOT_RANGE = 35.0
# ...and no further than this from the centre line (no shots from the corner).
ALONE_MAX_Y = 18.0
# An outfield opponent this close to the line to goal, and not behind us, blocks it.
ALONE_LANE_WIDTH = 4.0
# A lane is open when no opponent is within this distance of it.
LANE_OPEN = 2.5
# Pressure: an opponent within this distance of the ball carrier.
UNDER_PRESSURE = 5.0
# The goalkeeper never moves further out than my_goal_x * GK_MAX_OUT_FACTOR.
GK_MAX_OUT_FACTOR = 0.7
# The GK goes for a loose ball only this close to his own goal.
GK_CLAIM_RADIUS = 16.0

AIM_SIDE_FLIP = os.environ.get("AIM_SIDE_FLIP", "0") == "1"


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

Point = tuple[float, float]


def _xy(p: dict | None) -> Point:
    pos = (p or {}).get("position") or {}
    return float(pos.get("x", 0) or 0), float(pos.get("y", 0) or 0)


def _d(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def seg_dist(p: Point, a: Point, b: Point) -> float:
    """Distance from p to the segment a-b."""
    ax, ay = a
    dx, dy = b[0] - ax, b[1] - ay
    length2 = dx * dx + dy * dy
    if length2 == 0:
        return _d(p, a)
    t = max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / length2))
    return _d(p, (ax + t * dx, ay + t * dy))


def lane_clearance(a: Point, b: Point, opponents: list[Point]) -> float:
    """How close the nearest opponent gets to the straight line a-b."""
    return min((seg_dist(o, a, b) for o in opponents), default=99.0)


def space_at(p: Point, opponents: list[Point]) -> float:
    return min((_d(p, o) for o in opponents), default=99.0)


# ---------------------------------------------------------------------------
# World view
# ---------------------------------------------------------------------------

@dataclass
class World:
    team_id: int
    pid: int
    role: str
    pos: Point
    ball: Point
    ball_vel: Point
    my_goal: Point
    opp_goal: Point
    attack_dir: int                      # +1 HOME, -1 AWAY
    teammates: dict[int, Point]          # excludes me
    opponents: dict[int, Point]
    holder_mine: bool | None             # None = nobody / unknown
    holder_pos: Point | None
    i_have_ball: bool
    ball_free: bool
    me: dict = field(default_factory=dict)

    @property
    def opp_points(self) -> list[Point]:
        return list(self.opponents.values())

    def progress(self, p: Point) -> float:
        """How far up the pitch p is, in the direction we attack."""
        return p[0] * self.attack_dir

    def in_our_half(self, p: Point) -> bool:
        return self.progress(p) < 0

    def ball_ahead(self, seconds: float = 0.6) -> Point:
        return (self.ball[0] + self.ball_vel[0] * seconds, self.ball[1] + self.ball_vel[1] * seconds)


def build_world(game_state: dict, team_id: int, my_pid: int) -> World | None:
    players = game_state.get("players") or []
    me = next((p for p in players if _player_idx(p) == my_pid and _is_my_team(p, team_id)), None)
    if me is None:
        return None
    ball = game_state.get("ball") or {}
    bpos = ball.get("position") or {}
    bvel = ball.get("velocity") or {}
    my_goal_x, opp_goal_x = get_goal_positions(team_id)

    teammates, opponents = {}, {}
    for p in players:
        idx = _player_idx(p)
        if _is_my_team(p, team_id):
            if idx != my_pid:
                teammates[idx] = _xy(p)
        else:
            opponents[idx] = _xy(p)

    free = _ball_is_free(ball) is True
    holder = None if free else _resolve_holder(ball, players)
    holder_mine = _is_my_team(holder, team_id) if holder is not None else None
    i_have = holder is not None and holder_mine and _player_idx(holder) == my_pid
    claimed = isinstance(ball.get("possessionAgentId"), str) or ball.get("possessionPlayerId") is not None

    return World(
        team_id=team_id, pid=my_pid, role=ROLE_BY_ID.get(my_pid, "MID"),
        pos=_xy(me),
        ball=(float(bpos.get("x", 0) or 0), float(bpos.get("y", 0) or 0)),
        ball_vel=(float(bvel.get("x", 0) or 0), float(bvel.get("y", 0) or 0)),
        my_goal=(my_goal_x, 0.0), opp_goal=(opp_goal_x, 0.0),
        attack_dir=1 if team_id == 0 else -1,
        teammates=teammates, opponents=opponents,
        holder_mine=holder_mine,
        holder_pos=_xy(holder) if holder is not None else None,
        i_have_ball=bool(i_have),
        ball_free=free or (holder is None and not claimed),
        me=me,
    )


# ---------------------------------------------------------------------------
# Decisions
# ---------------------------------------------------------------------------

@dataclass
class Decision:
    commands: list[dict]
    urgent: bool
    reason: str


def _cmd(cmd_type: str, w: World, params: dict, duration: int = 0) -> dict:
    return {"commandType": cmd_type, "playerId": w.pid, "teamId": w.team_id,
            "parameters": params, "duration": duration}


def _move(w: World, target: Point, sprint: bool) -> dict:
    x = max(-55.0, min(55.0, target[0]))
    y = max(-35.0, min(35.0, target[1]))
    if w.role == "GK":
        # Keep the GK between his goal line and the max-out line.
        limit = w.my_goal[0] * GK_MAX_OUT_FACTOR
        if w.attack_dir == 1:      # HOME goal at -55: x must stay <= limit (-38.5)
            x = min(x, limit)
        else:                      # AWAY goal at +55: x must stay >= limit (+38.5)
            x = max(x, limit)
    return _cmd("MOVE_TO", w, {"target_x": round(x, 1), "target_y": round(y, 1), "sprint": bool(sprint)})


# -- shooting ---------------------------------------------------------------

def shot_aim(w: World, height: str = "B") -> str:
    """Corner away from the keeper; far post when he is central."""
    gk = w.opponents.get(0)
    gk_y = gk[1] if gk else 0.0
    if gk_y > 0.75:
        side = -1
    elif gk_y < -0.75:
        side = 1
    else:
        side = -1 if w.pos[1] > 0 else 1          # far post
    left_is_pos_y = w.attack_dir == 1
    if AIM_SIDE_FLIP:
        left_is_pos_y = not left_is_pos_y
    letter = "L" if (side > 0) == left_is_pos_y else "R"
    height = height if height in ("T", "B") else "B"
    return height + letter


def alone_vs_keeper(w: World) -> bool:
    """In front of goal with only the keeper to beat.

    In front: within ALONE_SHOT_RANGE of the goal and within ALONE_MAX_Y of the
    centre line. Alone: no opponent outfield player level with or ahead of us
    within ALONE_LANE_WIDTH of the line to goal. Defenders behind us can't
    block the shot, so they don't count.
    """
    if _d(w.pos, w.opp_goal) > ALONE_SHOT_RANGE or abs(w.pos[1]) > ALONE_MAX_Y:
        return False
    me = w.progress(w.pos)
    for i, o in w.opponents.items():
        if i == 0:
            continue
        if w.progress(o) >= me - 1.0 and seg_dist(o, w.pos, w.opp_goal) < ALONE_LANE_WIDTH:
            return False
    return True


def consider_shot(w: World, cfg: FallbackConfig) -> tuple[dict, str] | None:
    d_goal = _d(w.pos, w.opp_goal)
    gk = w.opponents.get(0)
    gk_off = abs(gk[0] - w.opp_goal[0]) if gk else 0.0
    outfield = [p for i, p in w.opponents.items() if i != 0]
    lane = lane_clearance(w.pos, w.opp_goal, outfield)
    height = cfg.shoot_aim[0] if cfg.shoot_aim[:1] in ("T", "B") else "B"

    if gk_off > EMPTY_NET_GK_DIST and d_goal < EMPTY_NET_RANGE and lane > LANE_OPEN:
        return (_cmd("SHOOT", w, {"aim_location": "CENTER" if gk_off > 25 else shot_aim(w, "B"), "power": 1.0}),
                f"keeper is {gk_off:.0f} off his line: shoot at the empty net")
    if alone_vs_keeper(w):
        power = cfg.shoot_power if d_goal < 18 else 1.0
        return (_cmd("SHOOT", w, {"aim_location": shot_aim(w, height), "power": power}),
                f"alone in front of goal ({d_goal:.0f} away, only the keeper to beat): shoot")
    if d_goal < cfg.shoot_threshold:
        power = cfg.shoot_power if d_goal < 18 else max(cfg.shoot_power, 0.95)
        return (_cmd("SHOOT", w, {"aim_location": shot_aim(w, height), "power": power}),
                f"{d_goal:.0f} from goal: shoot away from the keeper")
    return None


# -- passing ----------------------------------------------------------------

@dataclass
class PassOption:
    pid: int
    kind: str
    score: float
    gain: float
    space: float


def pass_options(w: World, exclude: set[int], allow_gk: bool = False) -> list[PassOption]:
    opts = []
    opps = w.opp_points
    for pid, tpos in w.teammates.items():
        if pid in exclude or (pid == 0 and not allow_gk):
            continue
        length = _d(w.pos, tpos)
        if length < 4 or length > 48:
            continue
        lane = lane_clearance(w.pos, tpos, opps)
        space = space_at(tpos, opps)
        gain = w.progress(tpos) - w.progress(w.pos)
        if lane < LANE_OPEN:
            if length > 18 and space > 6:
                kind = "AERIAL"           # over the defender, to a free receiver
            else:
                continue
        elif gain > 6 and space > 5:
            kind = "THROUGH"
        else:
            kind = "GROUND"
        score = gain + 0.8 * min(space, 12) + 0.5 * min(lane, 8) - (6 if length > 32 else 0) \
            - (4 if kind == "AERIAL" else 0)
        opts.append(PassOption(pid, kind, score, gain, space))
    return sorted(opts, key=lambda o: o.score, reverse=True)


def dribble_target(w: World, cfg: FallbackConfig) -> tuple[Point, float]:
    """Point to run with the ball to, and how clear the first stretch is."""
    tx = w.opp_goal[0] * cfg.advance_x_factor
    if w.progress(w.pos) >= w.progress((tx, 0)) - 3:
        tx = w.opp_goal[0] * 0.85                 # already past the advance line: go at goal
    base_y = float(cfg.advance_y)
    best, best_val = (tx, base_y), -1e9
    for y in {base_y, -12.0, -6.0, 0.0, 6.0, 12.0, round(w.pos[1], 1)}:
        target = (tx, y)
        # Clearance over the next ~10 units of the run.
        dx, dy = target[0] - w.pos[0], target[1] - w.pos[1]
        length = math.hypot(dx, dy) or 1.0
        near = (w.pos[0] + dx / length * min(10.0, length), w.pos[1] + dy / length * min(10.0, length))
        clear = lane_clearance(w.pos, near, w.opp_points)
        val = min(clear, 10) - 0.15 * abs(y - base_y)
        if val > best_val:
            best, best_val = target, val
    clear = lane_clearance(w.pos, best, w.opp_points) if w.opponents else 99.0
    return best, clear


def on_ball(w: World, cfg: FallbackConfig, kickoff: bool) -> Decision:
    if w.role == "GK":
        return gk_distribute(w, cfg)

    pressure = space_at(w.pos, w.opp_points)
    exclude = set(cfg.pass_exclude_ids) | {w.pid}
    opts = pass_options(w, exclude)
    best = opts[0] if opts else None

    if kickoff and best:
        return Decision([_cmd("PASS", w, {"target_player_id": best.pid, "type": "GROUND"})], True,
                        f"kickoff: pass to P{best.pid}")

    shot = consider_shot(w, cfg)
    if shot:
        return Decision([shot[0]], True, shot[1])

    target, clear = dribble_target(w, cfg)
    sprint = cfg.advance_sprint

    def pass_to(o: PassOption, why: str) -> Decision:
        return Decision([_cmd("PASS", w, {"target_player_id": o.pid, "type": o.kind})], True,
                        f"{why}: {o.kind} pass to P{o.pid}")

    if cfg.possession_action == "SHOOT_OR_ADVANCE":         # forwards: carry it unless boxed in
        if best and pressure < UNDER_PRESSURE and clear < LANE_OPEN:
            return pass_to(best, f"pressed ({pressure:.0f} away)")
        if best and best.gain > 10 and best.space > 7 and _d(w.teammates[best.pid], w.opp_goal) < _d(w.pos, w.opp_goal) - 8:
            return pass_to(best, "teammate better placed")
        return Decision([_move(w, target, sprint)], True, "run at goal through the open lane")

    if cfg.possession_action == "SHOOT_OR_PASS":            # midfield: move it forward
        if best and (best.gain > 0 or pressure < UNDER_PRESSURE + 1):
            return pass_to(best, "best forward option")
        if clear > LANE_OPEN:
            return Decision([_move(w, target, sprint)], True, "no good pass, carry it forward")
        if best:
            return pass_to(best, "boxed in")
        return Decision([_move(w, target, sprint)], True, "carry it forward")

    # PASS (defenders): safety first.
    if best:
        return pass_to(best, "defender: release it")
    if clear > LANE_OPEN and pressure > UNDER_PRESSURE:
        return Decision([_move(w, target, False)], True, "no pass on, step forward")
    fallback_target = 2 if w.pid != 2 else 3
    return Decision([_cmd("PASS", w, {"target_player_id": fallback_target, "type": "AERIAL"})], True,
                    "no lane: clear it long")


def gk_distribute(w: World, cfg: FallbackConfig) -> Decision:
    opts = pass_options(w, {w.pid, *cfg.pass_exclude_ids})
    if cfg.distribute_target == "most_advanced":
        opts.sort(key=lambda o: o.score + 0.5 * o.gain, reverse=True)
    if opts:
        o = opts[0]
        return Decision([_cmd("GK_DISTRIBUTE", w, {"target_player_id": o.pid, "method": cfg.distribute_method})],
                        True, f"distribute to open P{o.pid}")
    if w.teammates:
        pid = max(w.teammates, key=lambda i: w.progress(w.teammates[i]))
        return Decision([_cmd("GK_DISTRIBUTE", w, {"target_player_id": pid, "method": "KICK"})], True,
                        f"no open lane: kick long to P{pid}")
    return Decision([_cmd("GK_DISTRIBUTE", w, {"target_player_id": 1, "method": cfg.distribute_method})],
                    True, "distribute")


# -- off the ball -----------------------------------------------------------

def _chasers(w: World, point: Point, mode: str) -> list[int]:
    """Our players who may chase a loose ball at point, nearest first. Same on every agent."""
    everyone = dict(w.teammates)
    everyone[w.pid] = w.pos
    eligible = []
    for pid, p in everyone.items():
        if pid == 0 and _d(point, w.my_goal) > GK_CLAIM_RADIUS:
            continue
        if pid == 1 and not w.in_our_half(point) and mode != "CHASE":
            continue
        eligible.append(pid)
    return sorted(eligible, key=lambda i: (_d(everyone[i], point), i))


def _pressers(w: World, carrier: Point, mode: str) -> list[int]:
    """Our outfield players who may press the carrier, nearest first. Same on every agent."""
    everyone = dict(w.teammates)
    everyone[w.pid] = w.pos
    eligible = []
    for pid, p in everyone.items():
        if pid == 0:
            continue
        if pid == 1 and not w.in_our_half(carrier) and mode != "CHASE":
            continue
        eligible.append(pid)
    return sorted(eligible, key=lambda i: (_d(everyone[i], carrier), i))


def loose_ball(w: World, cfg: FallbackConfig, mode: str) -> Decision | None:
    target = w.ball_ahead()
    order = _chasers(w, target, mode)
    if not order or order[0] != w.pid:
        return None
    speed = math.hypot(*w.ball_vel)
    if speed > 3:
        return Decision([_cmd("INTERCEPT", w, {"aggressive": True}, duration=2)], True,
                        "nearest to the moving loose ball: intercept")
    return Decision([_move(w, target, True)], True, "nearest to the loose ball: go and win it")


def defend(w: World, cfg: FallbackConfig, mode: str) -> Decision | None:
    carrier = w.holder_pos
    if carrier is None:
        return None
    order = _pressers(w, carrier, mode)
    d_carrier = _d(w.pos, carrier)
    if w.role == "GK":
        if d_carrier < cfg.press_distance and _d(carrier, w.my_goal) < 20:
            return Decision([_cmd("PRESS_BALL", w, {"intensity": cfg.press_intensity}, cfg.press_duration)], False,
                            "carrier close to goal: close him down")
        return None
    if order and order[0] == w.pid and d_carrier < cfg.press_distance * 1.3:
        return Decision([_cmd("PRESS_BALL", w, {"intensity": cfg.press_intensity}, cfg.press_duration)], False,
                        "you are our nearest presser")
    if len(order) > 1 and order[1] == w.pid and d_carrier < cfg.press_distance and w.role != "DEF":
        return Decision([_cmd("INTERCEPT", w, {"aggressive": False}, duration=2)], False,
                        "second presser: cover the passing lane")
    if w.role == "DEF" and cfg.mark_threshold > 0:
        threats = [(i, p) for i, p in w.opponents.items() if i != 0 and _d(p, carrier) > 1.0]
        if threats:
            i, p = min(threats, key=lambda t: _d(t[1], w.my_goal))
            if abs(p[0] - w.my_goal[0]) < cfg.mark_threshold:
                return Decision([_cmd("MARK", w, {"target_player_id": i, "tightness": cfg.mark_tightness}, 3)],
                                False, f"mark P{i}, their most advanced runner")
    return None


def support(w: World, cfg: FallbackConfig) -> Decision | None:
    if cfg.possession_action != "SHOOT_OR_ADVANCE":
        return None
    base = (w.opp_goal[0] * cfg.support_x_factor, float(cfg.support_y))
    nearest = min(w.opp_points, key=lambda o: _d(o, base), default=None)
    target = base
    if nearest is not None and _d(nearest, base) < 6:
        shift = 6.0 if nearest[1] <= base[1] else -6.0
        target = (base[0], base[1] + shift)
    sprint = cfg.support_sprint and _d(w.pos, target) > 6
    return Decision([_move(w, target, sprint)], False, "run into space for a pass")


def hold_shape(w: World, cfg: FallbackConfig) -> Decision:
    tx, ty = _default_pos(cfg, w.my_goal[0], w.opp_goal[0], {"x": w.ball[0], "y": w.ball[1]})
    return Decision([_move(w, (tx, ty), _d(w.pos, (tx, ty)) > 20 and w.role != "GK")], False, "hold position")


def decide(game_state: dict, team_id: int, my_pid: int, cfg: FallbackConfig,
           mode: str = "ATTACK", kickoff: bool = False, our_kickoff: bool | None = None) -> Decision:
    w = build_world(game_state, team_id, my_pid)
    if w is None:
        return Decision([{"commandType": "SET_STANCE", "playerId": my_pid, "teamId": team_id,
                          "parameters": {"stance": cfg.default_stance}, "duration": 0}], False,
                        "player not found in state")

    if w.i_have_ball:
        return on_ball(w, cfg, kickoff)

    if kickoff and our_kickoff is False and w.role == "MID":
        return Decision([_cmd("PRESS_BALL", w, {"intensity": 0.9}, 3)], False, "their kickoff: press at once")

    if w.ball_free:
        d = loose_ball(w, cfg, mode)
        if d:
            return d
    elif w.holder_mine is False:
        d = defend(w, cfg, mode)
        if d:
            return d
    elif w.holder_mine:
        d = support(w, cfg)
        if d:
            return d

    return hold_shape(w, cfg)
