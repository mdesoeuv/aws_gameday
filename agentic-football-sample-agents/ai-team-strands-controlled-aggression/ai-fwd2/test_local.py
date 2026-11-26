"""Local test for the FWD2 agent (Controlled Aggression) — summary, fallback per mode, parsing, LLM."""

import copy
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "lib"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from test_helpers import mock_agentcore, GAME_STATE, TEAM_ID
mock_agentcore()

from parsing import parse_commands
from tactics import Tactics
from main import (FALLBACKS, MY_PLAYER_ID, POSITION_LABEL, SYSTEM_PROMPT, MODEL_ID,
                  CHANNEL_Y, SHOT_AIM, tactics)


def fresh_fallback():
    return Tactics().build_fallback(FALLBACKS)


def state(**overrides):
    s = copy.deepcopy(GAME_STATE)
    s.update(overrides)
    return s


def me(s):
    return next(p for p in s["players"] if p["teamCode"] == "home" and p["agentId"] == f"agentId_{MY_PLAYER_ID}")


def with_ball_at(x, **overrides):
    s = state(**overrides)
    s["ball"]["possessionAgentId"] = f"agentId_{MY_PLAYER_ID}"
    me(s)["position"] = {"x": x, "y": CHANNEL_Y}
    s["ball"]["position"] = {"x": x, "y": CHANNEL_Y}
    return s


def show(cmds):
    for c in cmds:
        print(f"  P{c['playerId']} T{c['teamId']}: {c['commandType']} {c.get('parameters', {})}")


def check_ids(cmds, team_id=TEAM_ID):
    assert all(c["playerId"] == MY_PLAYER_ID for c in cmds), "FAIL: wrong playerId"
    assert all(c["teamId"] == team_id for c in cmds), "FAIL: wrong teamId"


def test_summarize():
    print(f"=== STATE SUMMARY ({POSITION_LABEL}, player {MY_PLAYER_ID}) ===")
    out = Tactics().summarize(state(), TEAM_ID, MY_PLAYER_ID, POSITION_LABEL)
    print(out)
    assert "MODE: ATTACK" in out and "Your stamina:" in out
    print()


def test_shoots_within_25():
    print("=== FALLBACK: ball at 24 from goal → SHOOT ===")
    cmds = fresh_fallback()(with_ball_at(31), TEAM_ID, MY_PLAYER_ID)
    show(cmds); check_ids(cmds)
    assert cmds[0]["commandType"] == "SHOOT" and cmds[0]["parameters"]["aim_location"] == SHOT_AIM
    print()


def test_chase_shoots_from_further():
    print("=== FALLBACK: ball at 28 from goal → ATTACK advances, CHASE (coach) shoots ===")
    attack = fresh_fallback()(with_ball_at(27), TEAM_ID, MY_PLAYER_ID)
    chase = fresh_fallback()(with_ball_at(27, teamChat=["Push forward, we need a goal"]), TEAM_ID, MY_PLAYER_ID)
    show(attack); show(chase)
    assert attack[0]["commandType"] == "MOVE_TO" and chase[0]["commandType"] == "SHOOT"
    print()


def test_runs_with_ball_and_eases_off_when_tired():
    print("=== FALLBACK: far from goal → sprint forward; tired → no sprint ===")
    fresh = fresh_fallback()(with_ball_at(0), TEAM_ID, MY_PLAYER_ID)
    tired_state = with_ball_at(0)
    me(tired_state)["stamina"] = 0.2
    tired = fresh_fallback()(tired_state, TEAM_ID, MY_PLAYER_ID)
    show(fresh); show(tired)
    assert fresh[0]["commandType"] == "MOVE_TO" and fresh[0]["parameters"]["sprint"] is True
    assert fresh[0]["parameters"]["target_x"] > 35
    assert tired[0]["parameters"]["sprint"] is False
    print()


def test_presses_their_defenders():
    print("=== FALLBACK: opponent has the ball 15 away → PRESS_BALL ===")
    s = state()
    # Away P1 carries it. Home P1 is dropped so the shared agentId resolves to the opponent.
    s["ball"]["possessionAgentId"] = "agentId_1"
    s["players"] = [p for p in s["players"] if not (p["teamCode"] == "home" and p["agentId"] == "agentId_1")]
    pos = me(s)["position"]
    s["ball"]["position"] = {"x": pos["x"] + 15, "y": pos["y"]}  # 15 in front of the forward
    cmds = fresh_fallback()(s, TEAM_ID, MY_PLAYER_ID)
    show(cmds); check_ids(cmds)
    assert cmds[0]["commandType"] == "PRESS_BALL"
    print()


def test_parse():
    print("=== PARSE TESTS ===")
    tests = [
        (f'[{{"commandType":"SHOOT","playerId":{MY_PLAYER_ID},"parameters":{{"aim_location":"{SHOT_AIM}","power":0.9}},"duration":0}}]', 1),
        (f'[{{"commandType":"MOVE_TO","playerId":{MY_PLAYER_ID},"parameters":{{"target_x":41,"target_y":{CHANNEL_Y},"sprint":true}},"duration":0}}]', 1),
        ("invalid json", 0),
        ("[]", 0),
    ]
    for resp, expected in tests:
        cmds = parse_commands(resp, TEAM_ID, MY_PLAYER_ID)
        assert len(cmds) == expected, f"FAIL: {resp[:50]}"
        assert all(c["playerId"] == MY_PLAYER_ID for c in cmds)
    print(f"  All {len(tests)} parse tests passed")
    print()


def test_llm():
    print(f"=== LLM TEST ({POSITION_LABEL}, {MODEL_ID}) ===")
    import time
    from agent_base import create_agent
    try:
        agent = create_agent(SYSTEM_PROMPT, model_id=MODEL_ID, max_tokens=150, temperature=0.2,
                             read_timeout_s=3.5, max_attempts=1)
        summary = tactics.summarize(state(), TEAM_ID, MY_PLAYER_ID, POSITION_LABEL)
        started = time.monotonic()
        text = str(agent(summary))
        elapsed = time.monotonic() - started
        print(f"Response in {elapsed:.2f}s: {text[:300]}")
        cmds = parse_commands(text, TEAM_ID, MY_PLAYER_ID)
        show(cmds)
        ok = bool(cmds) and elapsed < 5
        print(f"\nLLM test {'PASSED' if ok else 'FAILED'} (needs a parsed command in under 5 s)")
    except Exception as e:
        print(f"LLM test error: {e}\n(Make sure AWS credentials are set)")


if __name__ == "__main__":
    test_summarize()
    test_shoots_within_25()
    test_chase_shoots_from_further()
    test_runs_with_ball_and_eases_off_when_tired()
    test_presses_their_defenders()
    test_parse()
    print(f"All {POSITION_LABEL} tests passed")
    if "--llm" in sys.argv:
        test_llm()
    else:
        print("Skipping LLM test. Run with --llm to test.")
