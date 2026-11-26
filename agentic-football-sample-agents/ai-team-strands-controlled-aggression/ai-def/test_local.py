"""Local test for the DEF agent (Controlled Aggression) — summary, fallback per mode, parsing, LLM."""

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


def target_x(score, chat=None):
    """Where the fallback sends the DEF when no opponent is near and we have the ball."""
    cmds = fresh_fallback()(state(score=score, teamChat=chat or []), TEAM_ID, MY_PLAYER_ID)
    check_ids(cmds)
    assert cmds[0]["commandType"] == "MOVE_TO", cmds
    return cmds[0]["parameters"]["target_x"]


def test_summarize():
    print(f"=== STATE SUMMARY ({POSITION_LABEL}, player {MY_PLAYER_ID}) ===")
    out = Tactics().summarize(state(), TEAM_ID, MY_PLAYER_ID, POSITION_LABEL)
    print(out)
    assert "MODE: ATTACK" in out
    print()


def test_position_by_mode():
    print("=== FALLBACK: holding position by mode ===")
    attack, protect = target_x({"home": 1, "away": 0}), target_x({"home": 2, "away": 0})
    chase = target_x({"home": 0, "away": 0}, chat=["Push forward, we need a goal"])
    print(f"  ATTACK x={attack:.1f}  PROTECT x={protect:.1f}  CHASE (coach) x={chase:.1f}")
    assert -20 < attack < -8, "FAIL: ATTACK should hold just inside our half"
    assert protect < attack, "FAIL: PROTECT should drop deeper"
    assert chase > 0, "FAIL: CHASE should push past halfway"
    print()


def test_marks_advanced_opponent():
    print("=== FALLBACK: opponent breaks into our half → MARK TIGHT ===")
    s = state()
    s["players"][6]["position"] = {"x": -20, "y": 0}  # away P1
    cmds = fresh_fallback()(s, TEAM_ID, MY_PLAYER_ID)
    show(cmds); check_ids(cmds)
    assert cmds[0]["commandType"] == "MARK"
    assert cmds[0]["parameters"] == {"target_player_id": 1, "tightness": "TIGHT"}
    print()


def test_away_side():
    print("=== FALLBACK: AWAY team, mirrored ===")
    s = state()
    s["players"][1]["position"] = {"x": 0, "y": 12}   # pull home P1 back so only P4 is in the away half
    cmds = fresh_fallback()(s, 1, MY_PLAYER_ID)
    show(cmds); check_ids(cmds, team_id=1)
    assert cmds[0]["commandType"] == "MARK" and cmds[0]["parameters"]["target_player_id"] == 4
    print()


def test_passes_forward():
    print("=== FALLBACK: DEF has the ball → pass to the most advanced forward ===")
    s = state()
    s["ball"]["possessionAgentId"] = f"agentId_{MY_PLAYER_ID}"
    cmds = fresh_fallback()(s, TEAM_ID, MY_PLAYER_ID)
    show(cmds); check_ids(cmds)
    assert cmds[0]["commandType"] == "PASS" and cmds[0]["parameters"]["target_player_id"] == 4
    print()


def test_parse():
    print("=== PARSE TESTS ===")
    tests = [
        ('[{"commandType":"MARK","playerId":1,"parameters":{"target_player_id":3,"tightness":"TIGHT"},"duration":0}]', 1),
        ('[{"commandType":"PASS","playerId":1,"parameters":{"target_player_id":4,"type":"THROUGH"},"duration":0}]', 1),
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
    test_position_by_mode()
    test_marks_advanced_opponent()
    test_away_side()
    test_passes_forward()
    test_parse()
    print("All DEF tests passed")
    if "--llm" in sys.argv:
        test_llm()
    else:
        print("Skipping LLM test. Run with --llm to test.")
