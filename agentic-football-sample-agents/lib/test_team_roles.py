"""Tests for lib/team_roles.py: one presser, distinct markers, forward at halfway, ball guard."""

import copy
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from team_roles import assign, commands_fit_ball, summarize  # noqa: E402
from test_helpers import GAME_STATE  # noqa: E402


def _their_ball(team_id=0):
    """Away P1 (10,-3) carries the ball. HOME FWD1 (14,-5) is our nearest player."""
    s = copy.deepcopy(GAME_STATE)
    s["ball"]["possessionAgentId"] = "agentId_1"
    s["ball"]["position"] = {"x": 11, "y": -3}
    return s


def _roles(state, team_id=0):
    return {pid: assign(state, team_id, pid) for pid in range(5)}


def test_exactly_one_presser():
    roles = _roles(_their_ball())
    pressers = [pid for pid, a in roles.items() if a.role == "PRESS"]
    assert pressers == [3], pressers
    assert all(a.presser == 3 for a in roles.values())


def test_def_and_mid_mark_different_runners():
    roles = _roles(_their_ball())
    assert roles[1].role == "MARK" and roles[2].role == "MARK"
    t1 = roles[1].command["parameters"]["target_player_id"]
    t2 = roles[2].command["parameters"]["target_player_id"]
    assert t1 != t2 and 1 not in (t1, t2) and 0 not in (t1, t2), (t1, t2)


def test_other_forward_holds_at_halfway():
    roles = _roles(_their_ball())
    a = roles[4]
    assert a.role == "HOLD" and a.command["commandType"] == "MOVE_TO", a
    assert abs(a.command["parameters"]["target_x"]) < 5


def test_def_stays_home_when_ball_in_their_half():
    s = _their_ball()
    s["players"][1]["position"] = {"x": 9, "y": -3}   # DEF right next to the carrier, in their half
    roles = _roles(s)
    assert roles[1].role != "PRESS"


def test_on_ball_has_no_command():
    a = assign(GAME_STATE, 0, 3)          # home P3 holds the ball in the fixture
    assert a.role == "ON_BALL" and a.command is None


def test_loose_ball_one_chaser():
    s = copy.deepcopy(GAME_STATE)
    s["ball"]["isFree"] = True
    s["ball"]["possessionAgentId"] = None
    roles = _roles(s)
    assert [p for p, a in roles.items() if a.role == "CHASE"] == [3]


def test_away_team_mirrors():
    s = _their_ball()
    # From AWAY's point of view P1 has the ball: it's ON_BALL for away P1.
    assert assign(s, 1, 1).role == "ON_BALL"
    assert [p for p in range(5) if assign(s, 1, p).role == "PRESS"] == []


def test_guard_blocks_shot_without_ball():
    shoot = [{"commandType": "SHOOT", "playerId": 4, "parameters": {"aim_location": "BL", "power": 1.0}}]
    assert commands_fit_ball(shoot, GAME_STATE, 0, 4) is False     # P4 doesn't have it
    shoot[0]["playerId"] = 3
    assert commands_fit_ball(shoot, GAME_STATE, 0, 3) is True      # P3 does


def test_guard_blocks_press_with_ball():
    press = [{"commandType": "PRESS_BALL", "playerId": 3, "parameters": {"intensity": 0.8}}]
    assert commands_fit_ball(press, GAME_STATE, 0, 3) is False


def test_summary_contains_plan_and_coach():
    s = _their_ball()
    s["teamChat"] = ["press higher", {"message": "mark their midfielder"}]
    text = summarize(s, 0, 4, "FWD2")
    assert "## Team plan" in text and "YOUR JOB: HOLD" in text
    assert '"mark their midfielder"' in text


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} team_roles tests passed")
