"""Local test for the MID agent (Controlled Aggression) — summary, fallback per mode, parsing, LLM."""

import copy
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "lib"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from test_helpers import mock_agentcore, GAME_STATE, TEAM_ID
mock_agentcore()

from parsing import parse_commands
from tactics import Tactics
from main import FALLBACKS, MY_PLAYER_ID, POSITION_LABEL, SYSTEM_PROMPT, MODEL_ID, tactics


def fresh_fallback():
    return Tactics().build_fallback(FALLBACKS)


def state(**overrides):
    s = copy.deepcopy(GAME_STATE)
    s.update(overrides)
    return s


def show(cmds):
    for c in cmds:
        print(f"  P{c['playerId']} T{c['teamId']}: {c['commandType']} {c.get('parameters', {})}")


def check_ids(cmds, team_id=TEAM_ID):
    assert all(c["playerId"] == MY_PLAYER_ID for c in cmds), "FAIL: wrong playerId"
    assert all(c["teamId"] == team_id for c in cmds), "FAIL: wrong teamId"


def opponent_ball_20_away(**overrides):
    """Away P1 carries the ball about 20 units from our MID at (5, -8)."""
    s = state(**overrides)
    s["ball"]["possessionAgentId"] = "agentId_1"
    s["ball"]["position"] = {"x": 25, "y": -8}
    s["players"] = [p for p in s["players"] if not (p["teamCode"] == "home" and p["agentId"] == "agentId_1")]
    return s


def test_summarize():
    print(f"=== STATE SUMMARY ({POSITION_LABEL}, player {MY_PLAYER_ID}) ===")
    out = Tactics().summarize(state(), TEAM_ID, MY_PLAYER_ID, POSITION_LABEL)
    print(out)
    assert "MODE: ATTACK" in out and "distOppGoal" in out
    print()


def test_high_press_in_attack():
    print("=== FALLBACK: opponent has the ball 20 away, ATTACK → PRESS_BALL ===")
    cmds = fresh_fallback()(opponent_ball_20_away(score={"home": 0, "away": 0}), TEAM_ID, MY_PLAYER_ID)
    show(cmds); check_ids(cmds)
    assert cmds[0]["commandType"] == "PRESS_BALL" and cmds[0]["parameters"]["intensity"] == 0.85
    print()


def test_no_press_when_protecting():
    print("=== FALLBACK: same situation, 2-0 up → PROTECT → hold shape ===")
    cmds = fresh_fallback()(opponent_ball_20_away(score={"home": 2, "away": 0}), TEAM_ID, MY_PLAYER_ID)
    show(cmds); check_ids(cmds)
    assert cmds[0]["commandType"] == "MOVE_TO" and cmds[0]["parameters"]["target_x"] < 0
    print()


def test_shoots_in_range():
    print("=== FALLBACK: MID has the ball 25 from goal → SHOOT ===")
    s = state()
    s["ball"]["possessionAgentId"] = f"agentId_{MY_PLAYER_ID}"
    s["players"][2]["position"] = {"x": 30, "y": 0}
    cmds = fresh_fallback()(s, TEAM_ID, MY_PLAYER_ID)
    show(cmds); check_ids(cmds)
    assert cmds[0]["commandType"] == "SHOOT"
    print()


def test_parse():
    print("=== PARSE TESTS ===")
    tests = [
        ('[{"commandType":"PRESS_BALL","playerId":2,"parameters":{"intensity":0.85},"duration":3}]', 1),
        ('[{"commandType":"PASS","playerId":2,"parameters":{"target_player_id":3,"type":"THROUGH"},"duration":0}]', 1),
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
    test_high_press_in_attack()
    test_no_press_when_protecting()
    test_shoots_in_range()
    test_parse()
    print("All MID tests passed")
    if "--llm" in sys.argv:
        test_llm()
    else:
        print("Skipping LLM test. Run with --llm to test.")
