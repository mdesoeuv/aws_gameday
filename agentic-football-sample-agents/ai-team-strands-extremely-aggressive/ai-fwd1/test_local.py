"""Local test for the FWD1 agent (Extremely Aggressive).

Covers: state summary (distOppGoal, plan block, coach block), the aggressive fallback config (CFG),
ball-holder behaviour, empty goal, KICK_OFF, coach messages, AWAY mirror (teamId 1), valid commands/coords.
Run `python3 test_local.py --llm` to also call the model.
"""
import json
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "lib"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from test_helpers import mock_agentcore, GAME_STATE, TEAM_ID
mock_agentcore()
from state import summarize_state
from parsing import parse_commands, VALID_COMMANDS
from main import fallback_commands, MY_PLAYER_ID, POSITION_LABEL, SYSTEM_PROMPT, CFG
from ea_support import ea_plan_summarize, ea_validate


def clone(state=None):
    return json.loads(json.dumps(state or GAME_STATE))


def player(state, idx, team="home"):
    return next(p for p in state["players"] if p["agentId"] == f"agentId_{idx}" and p["teamCode"] == team)


def with_ball(x=None, y=None, team_id=TEAM_ID, play_mode="OPEN_PLAY"):
    """State where MY player holds the ball (ball placed on the player, optionally moved first)."""
    state = clone()
    team = "home" if team_id == 0 else "away"
    me = player(state, MY_PLAYER_ID, team)
    if x is not None:
        me["position"] = {"x": x, "y": y if y is not None else me["position"]["y"]}
    state["ball"]["position"] = {"x": me["position"]["x"], "y": me["position"]["y"], "z": 0}
    state["ball"]["possessionAgentId"] = f"agentId_{MY_PLAYER_ID}"
    state["ball"]["possessionTeamCode"] = team
    state["ball"]["isFree"] = False
    state["playMode"] = play_mode
    return state


def check_cmds(cmds, team_id=TEAM_ID):
    assert cmds, "FAIL: no command"
    assert len(cmds) == 1, f"FAIL: expected one command, got {len(cmds)}"
    for c in cmds:
        assert c["commandType"] in VALID_COMMANDS, f"FAIL: invalid commandType {c['commandType']}"
        assert c["playerId"] == MY_PLAYER_ID and c["teamId"] == team_id, "FAIL: wrong player/team"
        p = c.get("parameters", {})
        if c["commandType"] == "MOVE_TO":
            assert -55 <= p["target_x"] <= 55 and -35 <= p["target_y"] <= 35, f"FAIL: out of bounds {p}"


def test_summarize():
    print(f"=== STATE SUMMARY ({POSITION_LABEL}, player {MY_PLAYER_ID}) ===")
    summary = summarize_state(GAME_STATE, TEAM_ID, MY_PLAYER_ID, POSITION_LABEL)
    print(summary)
    assert "distOppGoal=" in summary, "FAIL: distOppGoal missing for this role"
    print()


def test_plan_block():
    print(f"=== PLAN BLOCK ({POSITION_LABEL}) ===")
    for tid in (0, 1):
        out = ea_plan_summarize(GAME_STATE, tid, MY_PLAYER_ID, POSITION_LABEL)
        assert "YOUR JOB" in out, f"FAIL: plan block missing for team {tid}"
    print("  plan block present for both teams")
    print()


def test_coach_messages():
    print(f"=== COACH MESSAGES ({POSITION_LABEL}) ===")
    state = clone()
    state["teamChat"] = ["Hold position", {"message": "Push forward, we need a goal"}]
    out = ea_plan_summarize(state, TEAM_ID, MY_PLAYER_ID, POSITION_LABEL)
    assert "## Coach" in out and "Push forward, we need a goal" in out, "FAIL: coach block missing"
    assert "## Coach" not in ea_plan_summarize(GAME_STATE, TEAM_ID, MY_PLAYER_ID, POSITION_LABEL)
    print("  coach block shown only when teamChat is not empty")
    print()


def test_fallback():
    print(f"=== FALLBACK ({POSITION_LABEL}) ===")
    for tid in (0, 1):
        cmds = fallback_commands(GAME_STATE, tid, MY_PLAYER_ID)
        for c in cmds:
            print(f"  T{tid} P{c['playerId']}: {c['commandType']} {c.get('parameters', {})}")
        check_cmds(cmds, tid)
    print()


def test_cfg_is_aggressive():
    print(f"=== AGGRESSIVE CFG ({POSITION_LABEL}) ===")
    assert CFG.shoot_threshold == 40.0 and CFG.press_intensity == 1.0 and CFG.press_distance == 30.0
    print("  CFG values match the EA identity")
    print()


def test_fallback_with_ball():
    print(f"=== FALLBACK WITH BALL ({POSITION_LABEL}) ===")
    near = fallback_commands(with_ball(x=30, y=0), TEAM_ID, MY_PLAYER_ID)
    check_cmds(near)
    print(f"  near goal: {near[0]['commandType']} {near[0].get('parameters')}")
    assert near[0]["commandType"] == "SHOOT", f"FAIL: expected SHOOT, got {near[0]['commandType']}"
    far = fallback_commands(with_ball(x=-20, y=0), TEAM_ID, MY_PLAYER_ID)
    check_cmds(far)
    print(f"  far from goal: {far[0]['commandType']}")
    assert far[0]["commandType"] != "SHOOT"
    print()


def test_empty_goal():
    """Opponent keeper far off his line, nobody in the lane, and we are close: SHOOT now."""
    print(f"=== EMPTY GOAL ({POSITION_LABEL}) ===")
    if MY_PLAYER_ID == 0:
        print("  skipped for the GK")
        print()
        return
    state = with_ball(x=40, y=0)
    player(state, 0, "away")["position"] = {"x": 20, "y": 20}
    for p in state["players"]:
        if p["teamCode"] == "away" and p["agentId"] != "agentId_0":
            p["position"] = {"x": 0, "y": -30}
    cmds = fallback_commands(state, TEAM_ID, MY_PLAYER_ID)
    check_cmds(cmds)
    assert cmds[0]["commandType"] == "SHOOT", f"FAIL: expected SHOOT, got {cmds[0]['commandType']}"
    assert cmds[0]["parameters"]["power"] == 1.0
    print(f"  SHOOT {cmds[0]['parameters']}")
    print()


def test_kickoff():
    print(f"=== KICK_OFF ({POSITION_LABEL}) ===")
    if MY_PLAYER_ID == 0:
        print("  skipped for the GK (distributes instead)")
        print()
        return
    state = with_ball(play_mode="KICK_OFF")
    cmds = fallback_commands(state, TEAM_ID, MY_PLAYER_ID)
    check_cmds(cmds)
    assert cmds[0]["commandType"] == "PASS" and cmds[0]["parameters"]["type"] == "GROUND", f"FAIL: {cmds}"
    assert cmds[0]["parameters"]["target_player_id"] in (3, 4)
    print(f"  PASS GROUND to player {cmds[0]['parameters']['target_player_id']}")
    print()


def test_away_direction():
    """AWAY attacks -x: positions/shots must mirror, never use HOME's direction."""
    print(f"=== AWAY DIRECTION ({POSITION_LABEL}) ===")
    state = clone()
    for p in state["players"]:
        p["position"] = {"x": -p["position"]["x"], "y": p["position"]["y"]}
    state["ball"]["position"]["x"] *= -1
    state["ball"]["possessionAgentId"] = None
    state["ball"]["isFree"] = True
    cmds = fallback_commands(state, 1, MY_PLAYER_ID)
    check_cmds(cmds, 1)
    summary = summarize_state(state, 1, MY_PLAYER_ID, POSITION_LABEL)
    assert "Opponent goal at x=-55" in summary, "FAIL: AWAY must attack -x"
    print("  AWAY summary says opponent goal at x=-55, commands valid")
    print()


def test_prompt_rules():
    print(f"=== PROMPT RULES ({POSITION_LABEL}) ===")
    assert "true/false" in SYSTEM_PROMPT and "exactly ONE command" in SYSTEM_PROMPT
    assert "hasBall" in SYSTEM_PROMPT and "KICK_OFF" in SYSTEM_PROMPT and "Team Plan" in SYSTEM_PROMPT
    assert "left striker" not in SYSTEM_PROMPT and "right side" not in SYSTEM_PROMPT
    for bad in ("throw-in", "corner kick", "goal kick", "penalty kick"):
        assert bad not in SYSTEM_PROMPT.lower(), f"FAIL: prompt mentions {bad}"
    ex = [l for l in SYSTEM_PROMPT.splitlines() if l.startswith("Example")]
    assert ex and all('"SHOOT"' not in l and "GK_DISTRIBUTE" not in l for l in ex), "FAIL: ball-only example"
    assert '"target_x":30' not in SYSTEM_PROMPT
    print("  OK")
    print()


def test_validate_rejects_ballless_shot():
    print(f"=== VALIDATE ({POSITION_LABEL}) ===")
    shoot = [{"commandType": "SHOOT", "playerId": MY_PLAYER_ID, "teamId": TEAM_ID,
              "parameters": {"aim_location": "BL", "power": 1.0}, "duration": 0}]
    ballless = clone()
    ballless["ball"]["possessionAgentId"] = None
    ballless["ball"]["isFree"] = True
    assert not ea_validate(shoot, ballless, TEAM_ID, MY_PLAYER_ID), "FAIL: SHOOT without ball accepted"
    print("  SHOOT without the ball rejected")
    print()


def test_parse():
    print("=== PARSE TESTS ===")
    tests = [
        ('[{"commandType":"MOVE_TO","playerId":{pid},"parameters":{"target_x":10,"target_y":0,"sprint":True},"duration":0}]', 1),
        ('Here:\n[{"commandType":"INTERCEPT","playerId":{pid},"parameters":{"aggressive":true},"duration":0}]\nDone!', 1),
        ("invalid json", 0),
        ('[]', 0),
    ]
    for resp, expected in tests:
        resp = resp.replace("{pid}", str(MY_PLAYER_ID))
        cmds = parse_commands(resp, TEAM_ID, MY_PLAYER_ID)
        assert len(cmds) == expected, f"FAIL: {resp[:50]} -> {len(cmds)}"
        assert all(c["playerId"] == MY_PLAYER_ID for c in cmds)
    print("  All parse tests passed")
    print()


def test_llm():
    print(f"=== LLM TEST ({POSITION_LABEL}) ===")
    try:
        from strands import Agent
        from strands.models import BedrockModel
        from main import MODEL_ID
        agent = Agent(model=BedrockModel(model_id=MODEL_ID), system_prompt=SYSTEM_PROMPT)
        summary = ea_plan_summarize(GAME_STATE, TEAM_ID, MY_PLAYER_ID, POSITION_LABEL)
        print(f"Sending to {MODEL_ID} ({len(summary)} chars)...")
        response_text = str(agent(summary))
        print(response_text[:500])
        cmds = parse_commands(response_text, TEAM_ID, MY_PLAYER_ID)
        for c in cmds:
            print(f"  P{c.get('playerId')}: {c.get('commandType')} {c.get('parameters', {})}")
        print("LLM test PASSED" if cmds and all(c["playerId"] == MY_PLAYER_ID for c in cmds) else "LLM test FAILED")
    except Exception as e:
        print(f"LLM test error: {e}")


if __name__ == "__main__":
    test_summarize()
    test_plan_block()
    test_coach_messages()
    test_fallback()
    test_cfg_is_aggressive()
    test_fallback_with_ball()
    test_empty_goal()
    test_kickoff()
    test_away_direction()
    test_prompt_rules()
    test_validate_rejects_ballless_shot()
    test_parse()
    if "--llm" in sys.argv:
        test_llm()
    else:
        print("Skipping LLM test. Run with --llm to test.")
    print("ALL LOCAL TESTS PASSED")
