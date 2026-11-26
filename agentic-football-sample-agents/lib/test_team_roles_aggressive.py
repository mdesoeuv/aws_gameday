"""Tests for lib/team_roles_aggressive.py and the EA shot / memory helpers (both teams)."""
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))
from test_helpers import mock_agentcore  # noqa: E402
mock_agentcore()
from team_roles_aggressive import assign, format_plan, gk_target_x  # noqa: E402
from ea_support import ea_plan_summarize, ea_team_fallback, ea_validate, shot_hint  # noqa: E402
from fallback import FWD1_CONFIG  # noqa: E402
from parsing import VALID_COMMANDS  # noqa: E402

HOME_POS = {0: (-50, 0), 1: (-14, 0), 2: (0, 0), 3: (20, -10), 4: (20, 10)}
AWAY_POS = {0: (50, 0), 1: (14, 0), 2: (0, 5), 3: (-20, 10), 4: (-20, -10)}


def scene(home=None, away=None, ball=(0, 0), holder=None, tick=100, score=(0, 0)):
    home = {**HOME_POS, **(home or {})}
    away = {**AWAY_POS, **(away or {})}
    players = []
    for code, team in (("home", home), ("away", away)):
        for idx, (x, y) in team.items():
            players.append({"agentId": f"agentId_{idx}", "teamCode": code, "position": {"x": x, "y": y},
                            "velocity": {"x": 0, "y": 0}, "stamina": 0.9})
    b = {"position": {"x": ball[0], "y": ball[1], "z": 0}, "velocity": {"x": 0, "y": 0, "z": 0},
         "isFree": holder is None}
    if holder:
        b["possessionAgentId"] = f"agentId_{holder[1]}"
        b["possessionTeamCode"] = holder[0]
    return {"tick": tick, "gameTime": 60, "playMode": "OPEN_PLAY", "score": {"home": score[0], "away": score[1]},
            "ball": b, "players": players, "teamChat": []}


def mirror(s):
    """Same situation seen by AWAY: swap sides (x -> -x, y -> -y, teams swapped)."""
    out = scene()
    b, ob = s["ball"], out["ball"]
    ob["position"] = {"x": -b["position"]["x"], "y": -b["position"]["y"], "z": 0}
    ob["isFree"] = b["isFree"]
    if "possessionAgentId" in b:
        ob["possessionAgentId"] = b["possessionAgentId"]
        ob["possessionTeamCode"] = "away" if b["possessionTeamCode"] == "home" else "home"
    for p in out["players"]:
        src = next(q for q in s["players"] if q["agentId"] == p["agentId"] and q["teamCode"] != p["teamCode"])
        p["position"] = {"x": -src["position"]["x"], "y": -src["position"]["y"]}
    return out


def _roles(state, team_id=0):
    return {pid: assign(state, team_id, pid) for pid in range(5)}


def test_two_pressers_never_gk():
    # Away P3 carries in our half; HOME P1, P2 are the two nearest (P1 is eligible: ball in our half).
    s = scene(away={3: (-20, 5)}, ball=(-20, 5), holder=("away", 3), home={1: (-22, 3), 2: (-18, 8)})
    roles = _roles(s)
    pressers = sorted(pid for pid, a in roles.items() if a.role == "PRESS")
    assert pressers == [1, 2], pressers
    assert roles[0].role == "GUARD"
    assert roles[1].command["parameters"]["intensity"] >= 0.9


def test_def_not_presser_when_ball_in_their_half():
    s = scene(away={3: (30, 5)}, ball=(30, 5), holder=("away", 3))
    roles = _roles(s)
    assert roles[1].role == "HOLD"
    assert sorted(pid for pid, a in roles.items() if a.role == "PRESS") == [3, 4]


def test_forward_channels_when_we_attack():
    s = scene(ball=(10, 0), holder=("home", 2))
    roles = _roles(s)
    for pid, y in ((3, -10.0), (4, 10.0)):
        p = roles[pid].command["parameters"]
        assert roles[pid].role == "SUPPORT" and abs(p["target_y"] - y) <= 6.0 + 1e-6, (pid, p)
        assert p["target_x"] > 30
    assert roles[2].role == "ON_BALL"


def test_mid_second_striker_and_def_rest_defence_home_and_away():
    s = scene(home={3: (30, 5)}, ball=(30, 5), holder=("home", 3))
    for team_id, state in ((0, s), (1, mirror(s))):
        roles = _roles(state, team_id)
        direction = 1 if team_id == 0 else -1
        mid = roles[2].command["parameters"]
        assert roles[2].role == "SUPPORT" and mid["target_x"] * direction > 25, mid
        d = roles[1].command["parameters"]
        assert d["target_x"] * direction >= 0, (team_id, d)
        assert roles[1].role == "HOLD"


def test_gk_bounded_sweeper():
    s = scene(ball=(10, 0), holder=("home", 2), away={3: (10, 5), 4: (15, -5)})
    gk = assign(s, 0, 0).command["parameters"]
    assert abs(gk["target_x"] - (-55 * 0.2)) < 0.11, gk            # up to my_goal*0.2 when we have the ball
    crossed = scene(ball=(10, 0), holder=("home", 2), away={3: (-5, 5)})   # opponent past halfway
    gk = assign(crossed, 0, 0).command["parameters"]
    assert abs(gk["target_x"] - (-55 * 0.7)) < 0.11, gk
    # AWAY side mirrors it
    away_view = mirror(crossed)
    gk = assign(away_view, 1, 0).command["parameters"]
    assert abs(gk["target_x"] - 55 * 0.7) < 0.11, gk
    assert gk_target_x(-55.0, True, False) == -11.0 and gk_target_x(55.0, False, True) == 38.5


def test_all_commands_valid_and_in_bounds():
    states = [scene(ball=(x, y), holder=h) for x, y in ((-40, 20), (0, 0), (45, -30))
              for h in (None, ("home", 2), ("away", 3), ("away", 0))]
    for st in states:
        for team_id in (0, 1):
            for pid in range(5):
                a = assign(st, team_id, pid)
                assert a is not None and format_plan(a, pid).startswith("## YOUR JOB this tick")
                if a.command is None:
                    continue
                assert a.command["commandType"] in VALID_COMMANDS and a.command["playerId"] == pid
                p = a.command["parameters"]
                if a.command["commandType"] == "MOVE_TO":
                    assert -55 <= p["target_x"] <= 55 and -35 <= p["target_y"] <= 35, p


def test_shot_hint_aims_away_from_keeper_and_empty_goal():
    s = scene(home={3: (40, 0)}, ball=(40, 0), holder=("home", 3), away={0: (50, 6), 1: (46, 1), 2: (0, 25), 3: (0, 30), 4: (0, -30)})
    assert "corner opposite" in shot_hint(s, 0, 3)
    alone = scene(home={3: (40, 0)}, ball=(40, 0), holder=("home", 3), away={0: (50, 6), 1: (0, 20), 2: (0, 25), 3: (0, 30), 4: (0, -30)})
    assert "ALONE" in shot_hint(alone, 0, 3)
    assert ea_team_fallback(FWD1_CONFIG)(alone, 0, 3)[0]["parameters"]["power"] == 1.0
    cmds = ea_team_fallback(FWD1_CONFIG)(s, 0, 3)
    assert cmds[0]["commandType"] == "SHOOT"
    aim_keeper_high_y = cmds[0]["parameters"]["aim_location"]
    s["players"][5]["position"]["y"] = -6   # keeper (home 0..4, away 0 is index 5) moves to the other side
    aim_keeper_low_y = ea_team_fallback(FWD1_CONFIG)(s, 0, 3)[0]["parameters"]["aim_location"]
    assert aim_keeper_high_y != aim_keeper_low_y
    empty = scene(home={3: (40, 0)}, ball=(40, 0), holder=("home", 3), away={0: (20, 0), 1: (-10, 20), 2: (-10, 25), 3: (-10, 30), 4: (-10, -30)})
    assert "EMPTY GOAL" in shot_hint(empty, 0, 3)
    c = ea_team_fallback(FWD1_CONFIG)(empty, 0, 3)[0]
    assert c["commandType"] == "SHOOT" and c["parameters"]["aim_location"] == "CENTER" and c["parameters"]["power"] == 1.0


def test_memory_in_summary():
    s = scene(home={3: (40, 0)}, ball=(40, 0), holder=("home", 3), tick=500)
    cmds = ea_team_fallback(FWD1_CONFIG)(s, 0, 3)
    assert cmds[0]["commandType"] == "SHOOT"
    s2 = scene(home={3: (40, 0)}, ball=(40, 0), holder=("home", 3), tick=502, score=(1, 0))
    text = ea_plan_summarize(s2, 0, 3, "FWD1")
    assert "## YOUR JOB this tick" in text and "## Memory" in text and "GOAL" in text, text
    assert ea_validate([{"commandType": "PASS", "playerId": 3, "parameters": {}}], s2, 0, 3) is True


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} team_roles_aggressive tests passed")
