"""Tests for brain.py (geometry engine) and its wiring through tactics.Tactics.

Run directly:  python test_brain.py
"""

import os

from test_helpers import mock_agentcore
mock_agentcore()

import brain
from fallback import FallbackConfig
from tactics import ATTACK, CHASE, PROTECT, Tactics

HOME, AWAY = 0, 1

# Configs shaped like ai-team-strands-controlled-aggression's ATTACK configs.
CFG = {
    0: FallbackConfig(possession_action="GK_DISTRIBUTE", distribute_method="KICK", distribute_target="most_advanced",
                      default_x_factor=0.9, default_x_ref="my_goal", default_y="track_ball",
                      press_distance=12.0, press_intensity=0.8, default_stance=2),
    1: FallbackConfig(possession_action="SHOOT_OR_PASS", shoot_threshold=20.0, shoot_aim="CENTER",
                      default_x_factor=0.25, default_x_ref="my_goal", default_y="track_ball_30",
                      mark_threshold=45.0, press_distance=12.0, press_intensity=0.6),
    2: FallbackConfig(possession_action="SHOOT_OR_PASS", shoot_threshold=28.0, shoot_aim="TR",
                      default_x_factor=0.7, default_x_ref="ball_x", default_y="track_ball_30",
                      press_distance=28.0, press_intensity=0.85),
    3: FallbackConfig(possession_action="SHOOT_OR_ADVANCE", shoot_threshold=25.0, shoot_aim="TR",
                      advance_x_factor=0.75, advance_y=-6, support_x_factor=0.7, support_y=-10,
                      default_x_factor=0.45, default_x_ref="opp_goal", default_y=-10,
                      press_distance=25.0, press_intensity=0.85),
    4: FallbackConfig(possession_action="SHOOT_OR_ADVANCE", shoot_threshold=25.0, shoot_aim="BL",
                      advance_x_factor=0.75, advance_y=6, support_x_factor=0.7, support_y=10,
                      default_x_factor=0.45, default_x_ref="opp_goal", default_y=10,
                      press_distance=25.0, press_intensity=0.85),
}

HOME_POS = {0: (-50, 0), 1: (-14, 0), 2: (0, 0), 3: (20, -10), 4: (20, 10)}
AWAY_POS = {0: (50, 0), 1: (14, 0), 2: (0, 5), 3: (-20, 10), 4: (-20, -10)}


def scene(home=None, away=None, ball=(0, 0), holder=None, vel=(0, 0), **extra):
    """holder: ("home"|"away", idx) or None for a loose ball."""
    home = {**HOME_POS, **(home or {})}
    away = {**AWAY_POS, **(away or {})}
    players = []
    for code, team in (("home", home), ("away", away)):
        for idx, (x, y) in team.items():
            players.append({"agentId": f"agentId_{idx}", "teamCode": code,
                            "position": {"x": x, "y": y}, "velocity": {"x": 0, "y": 0}, "stamina": 0.9})
    b = {"position": {"x": ball[0], "y": ball[1], "z": 0}, "velocity": {"x": vel[0], "y": vel[1], "z": 0},
         "isFree": holder is None}
    if holder:
        b["possessionAgentId"] = f"agentId_{holder[1]}"
    s = {"tick": 100, "gameTime": 60, "playMode": "OPEN_PLAY", "score": {"home": 0, "away": 0},
         "ball": b, "players": players, "teamChat": []}
    s.update(extra)
    return s


def decide(s, pid, team=HOME, **kw):
    return brain.decide(s, team, pid, CFG[pid], **kw)


def first(s, pid, team=HOME, **kw):
    return decide(s, pid, team, **kw).commands[0]


# ---------------------------------------------------------------------------

def test_ambiguous_holder_resolves_to_player_at_the_ball():
    # Away P3 carries it at x=-30; home P3 is at x=20. Same agentId on both teams.
    s = scene(away={3: (-30, 0)}, ball=(-30, 0), holder=("away", 3))
    cmd = first(s, 3)
    assert cmd["commandType"] != "SHOOT", "home P3 must not think it has the ball"
    w = brain.build_world(s, HOME, 3)
    assert w.holder_mine is False and not w.i_have_ball
    print("  [PASS] shared agentId: holder is the player at the ball")


def test_shot_aims_away_from_keeper_both_teams():
    s = scene(home={3: (40, 0)}, away={0: (52, 3)}, ball=(40, 0), holder=("home", 3))
    cmd = first(s, 3)
    assert cmd["commandType"] == "SHOOT" and cmd["parameters"]["aim_location"] == "TR", cmd   # keeper +y → shoot -y = right for HOME
    s = scene(home={3: (40, 0)}, away={0: (52, -3)}, ball=(40, 0), holder=("home", 3))
    assert first(s, 3)["parameters"]["aim_location"] == "TL"
    # AWAY attacks -x: keeper at +y → shoot -y, which is the shooter's left.
    s = scene(away={3: (-40, 0)}, home={0: (-52, 3)}, ball=(-40, 0), holder=("away", 3))
    cmd = first(s, 3, AWAY)
    assert cmd["commandType"] == "SHOOT" and cmd["parameters"]["aim_location"] == "TL", cmd
    print("  [PASS] shot goes to the corner away from the keeper, mirrored for AWAY")


def test_empty_net_long_shot():
    # Their keeper has come out to x=25 (30 off his line); our forward is 45 from goal with a clear lane.
    s = scene(home={3: (10, 0)}, away={0: (25, 15), 1: (14, 20), 2: (0, 25)}, ball=(10, 0), holder=("home", 3))
    cmd = first(s, 3)
    assert cmd["commandType"] == "SHOOT" and cmd["parameters"]["power"] == 1.0, cmd
    # Keeper at home: same spot means run, not shoot.
    s = scene(home={3: (10, 0)}, away={1: (14, 20), 2: (0, 25)}, ball=(10, 0), holder=("home", 3))
    assert first(s, 3)["commandType"] == "MOVE_TO"
    print("  [PASS] empty net: shoot from distance when the keeper is off his line")


def test_alone_in_front_of_goal_always_shoots():
    # Their outfield players are all behind our forward, who is 30 from goal:
    # past FWD's 25 threshold, but only the keeper to beat.
    behind = {1: (10, 0), 2: (5, 5), 3: (-20, 10), 4: (-20, -10)}
    s = scene(home={3: (25, 0)}, away=behind, ball=(25, 0), holder=("home", 3))
    cmd = first(s, 3)
    assert cmd["commandType"] == "SHOOT" and cmd["parameters"]["power"] == 1.0, cmd
    # Any role: midfielder 33 out, defender 34 out (thresholds 28 and 20)
    s = scene(home={2: (22, 0)}, away=behind, ball=(22, 0), holder=("home", 2))
    assert first(s, 2)["commandType"] == "SHOOT"
    s = scene(home={1: (21, -3)}, away=behind, ball=(21, -3), holder=("home", 1))
    assert first(s, 1)["commandType"] == "SHOOT"
    # In PROTECT and CHASE too
    for mode in (PROTECT, CHASE):
        s = scene(home={3: (25, 0)}, away=behind, ball=(25, 0), holder=("home", 3))
        assert decide(s, 3, mode=mode).commands[0]["commandType"] == "SHOOT"
    # AWAY mirror
    s = scene(away={3: (-25, 0)}, home={1: (-10, 0), 2: (-5, 5), 3: (20, -10), 4: (20, 10)},
              ball=(-25, 0), holder=("away", 3))
    assert first(s, 3, AWAY)["commandType"] == "SHOOT"
    # A defender between us and goal: not alone, keep running
    s = scene(home={3: (25, 0)}, away={**behind, 1: (40, 1)}, ball=(25, 0), holder=("home", 3))
    assert first(s, 3)["commandType"] != "SHOOT"
    # Too far out (45), or out wide (y=25): run at goal instead
    s = scene(home={3: (10, 0)}, away={1: (0, 0), 2: (-5, 5)}, ball=(10, 0), holder=("home", 3))
    assert first(s, 3)["commandType"] == "MOVE_TO"
    s = scene(home={3: (30, 25)}, away=behind, ball=(30, 25), holder=("home", 3))
    assert first(s, 3)["commandType"] != "SHOOT"
    print("  [PASS] alone in front of goal: shoot in every mode and role; not when blocked, too far or too wide")


def test_midfielder_picks_open_forward_not_blocked_one():
    # P4 lane blocked by away P1 sitting on it; P3 is open.
    s = scene(home={2: (0, 0), 3: (20, -10), 4: (20, 10)},
              away={1: (10, 5), 2: (-2, 3)}, ball=(0, 0), holder=("home", 2))
    cmd = first(s, 2)
    assert cmd["commandType"] == "PASS" and cmd["parameters"]["target_player_id"] == 3, cmd
    assert cmd["parameters"]["type"] == "THROUGH"
    print("  [PASS] midfielder passes through the open lane")


def test_defender_never_passes_back_to_keeper_by_default():
    s = scene(home={1: (-30, 0)}, ball=(-30, 0), holder=("home", 1))
    cmd = first(s, 1)
    assert not (cmd["commandType"] == "PASS" and cmd["parameters"]["target_player_id"] == 0), cmd
    print("  [PASS] defender doesn't pass back to the GK")


def _team_decisions(s, team=HOME, mode=ATTACK):
    return {pid: decide(s, pid, team, mode=mode) for pid in range(5)}


def test_exactly_one_chaser_for_a_loose_ball():
    s = scene(ball=(5, -3))
    ds = _team_decisions(s)
    chasers = [pid for pid, d in ds.items() if d.urgent]
    assert len(chasers) == 1, {p: d.reason for p, d in ds.items()}
    assert chasers[0] == 2  # MID at (0,0) is nearest
    print("  [PASS] loose ball: exactly one chaser, the nearest")


def test_exactly_one_presser():
    s = scene(away={2: (8, 2)}, ball=(8, 2), holder=("away", 2))
    ds = _team_decisions(s)
    pressers = [pid for pid, d in ds.items() if d.commands[0]["commandType"] == "PRESS_BALL"]
    assert pressers == [2], {p: d.commands[0]["commandType"] for p, d in ds.items()}
    covers = [pid for pid, d in ds.items() if d.commands[0]["commandType"] == "INTERCEPT"]
    assert len(covers) <= 1
    print("  [PASS] they have it: one presser, at most one cover")


def test_defender_stays_home_unless_chasing():
    # Carrier in their half, right next to our DEF who has pushed up; MID/FWDs far away.
    s = scene(home={1: (8, 0), 2: (-30, 0), 3: (-30, -10), 4: (-30, 10)},
              away={1: (14, 0)}, ball=(14, 0), holder=("away", 1))
    assert first(s, 1, mode=ATTACK)["commandType"] != "PRESS_BALL"
    assert decide(s, 1, mode=CHASE).commands[0]["commandType"] == "PRESS_BALL"
    print("  [PASS] DEF presses in their half only in CHASE")


def test_gk_stays_in_his_area():
    s = scene(home={0: (-50, 0)}, ball=(-36, 0))   # loose ball 19 from goal: outside GK claim radius
    cmd = first(s, 0)
    assert cmd["parameters"]["target_x"] <= -38.5
    s = scene(home={0: (-50, 0), 2: (20, 0)}, ball=(-44, 4))   # loose ball near goal, GK nearest
    d = decide(s, 0)
    assert d.urgent and d.commands[0]["parameters"]["target_x"] <= -38.5
    # AWAY GK mirrored
    s = scene(away={0: (50, 0)}, ball=(30, 0))
    assert first(s, 0, AWAY)["parameters"]["target_x"] >= 38.5
    print("  [PASS] GK claims loose balls near goal and never leaves his area")


def test_kickoff_with_ball_passes():
    s = scene(home={2: (0, 0)}, ball=(0, 0), holder=("home", 2), playMode="KICK_OFF")
    d = decide(s, 2, kickoff=True, our_kickoff=True)
    assert d.urgent and d.commands[0]["commandType"] == "PASS"
    print("  [PASS] kickoff with the ball: pass at once")


def test_forward_supports_away_from_defender():
    s = scene(away={1: (38.5, -10)}, ball=(0, 0), holder=("home", 2))
    cmd = first(s, 3)
    assert cmd["commandType"] == "MOVE_TO" and abs(cmd["parameters"]["target_y"] - -10) >= 5, cmd
    print("  [PASS] support run shifts away from a defender standing on the spot")


def test_commands_are_valid():
    from parsing import VALID_COMMANDS
    scenes = [scene(ball=(5, -3)), scene(ball=(8, 2), holder=("away", 2), away={2: (8, 2)}),
              scene(ball=(0, 0), holder=("home", 2)), scene(home={3: (40, 0)}, ball=(40, 0), holder=("home", 3))]
    for s in scenes:
        for team in (HOME, AWAY):
            for pid in range(5):
                for c in decide(s, pid, team).commands:
                    assert c["commandType"] in VALID_COMMANDS
                    assert c["playerId"] == pid and c["teamId"] == team
                    if c["commandType"] == "MOVE_TO":
                        p = c["parameters"]
                        assert -55 <= p["target_x"] <= 55 and -35 <= p["target_y"] <= 35
                    if c["commandType"] == "GK_DISTRIBUTE":
                        assert pid == 0
                    if c["commandType"] == "SHOOT":
                        assert c["parameters"]["aim_location"] in ("TL", "TR", "BL", "BR", "CENTER")
    print("  [PASS] every command is valid, targets the invoked player, stays on the pitch")


# -- tactics wiring ---------------------------------------------------------

def test_rules_first_and_suggestion():
    t = Tactics()
    t.build_brain({ATTACK: CFG[3]})
    on_ball = scene(home={3: (40, 0)}, ball=(40, 0), holder=("home", 3))
    off_ball = scene(ball=(0, 0), holder=("home", 2))
    os.environ.pop("DECISION_MODE", None)
    assert t.rules_first(on_ball, HOME, 3)[0]["commandType"] == "SHOOT"
    assert t.rules_first(off_ball, HOME, 3) is None
    os.environ["DECISION_MODE"] = "rules"
    assert t.rules_first(off_ball, HOME, 3)[0]["commandType"] == "MOVE_TO"
    os.environ["DECISION_MODE"] = "llm"
    assert t.rules_first(on_ball, HOME, 3) is None
    os.environ.pop("DECISION_MODE")
    text = t.summarize(off_ball, HOME, 3, "FWD1")
    assert "## Suggested command" in text and '"commandType":"MOVE_TO"' in text
    print("  [PASS] rules_first (hybrid/rules/llm) and suggested command in the summary")


if __name__ == "__main__":
    print("=== BRAIN ===")
    test_ambiguous_holder_resolves_to_player_at_the_ball()
    test_shot_aims_away_from_keeper_both_teams()
    test_empty_net_long_shot()
    test_alone_in_front_of_goal_always_shoots()
    test_midfielder_picks_open_forward_not_blocked_one()
    test_defender_never_passes_back_to_keeper_by_default()
    test_exactly_one_chaser_for_a_loose_ball()
    test_exactly_one_presser()
    test_defender_stays_home_unless_chasing()
    test_gk_stays_in_his_area()
    test_kickoff_with_ball_passes()
    test_forward_supports_away_from_defender()
    test_commands_are_valid()
    test_rules_first_and_suggestion()
    print("All brain tests passed")
