"""Local test for the GK agent (Controlled Aggression) — summary, fallback per mode, parsing, LLM."""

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
    """A fallback with its own Tactics, so coaching from one test doesn't leak into the next."""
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


def test_summarize():
    print(f"=== STATE SUMMARY ({POSITION_LABEL}, player {MY_PLAYER_ID}) ===")
    out = Tactics().summarize(state(teamChat=["Press higher, win the ball back quickly"]),
                              TEAM_ID, MY_PLAYER_ID, POSITION_LABEL)
    print(out)
    assert "## Tactics" in out and "MODE: ATTACK" in out
    print()


def test_stays_home():
    print("=== FALLBACK: no ball, ball far away → hold the goal line ===")
    cmds = fresh_fallback()(state(), TEAM_ID, MY_PLAYER_ID)
    show(cmds); check_ids(cmds)
    assert cmds[0]["commandType"] == "MOVE_TO"
    assert cmds[0]["parameters"]["target_x"] <= -45, "FAIL: GK left the goal"
    print()


def test_kick_long_when_attacking():
    print("=== FALLBACK: GK has the ball, ATTACK → KICK to the most advanced teammate ===")
    s = state()
    s["ball"]["possessionAgentId"] = f"agentId_{MY_PLAYER_ID}"
    cmds = fresh_fallback()(s, TEAM_ID, MY_PLAYER_ID)
    show(cmds); check_ids(cmds)
    assert cmds[0]["commandType"] == "GK_DISTRIBUTE"
    assert cmds[0]["parameters"] == {"target_player_id": 4, "method": "KICK"}
    print()


def test_throw_short_when_protecting():
    print("=== FALLBACK: GK has the ball, 3-0 up → PROTECT → THROW to the nearest ===")
    s = state(score={"home": 3, "away": 0})
    s["ball"]["possessionAgentId"] = f"agentId_{MY_PLAYER_ID}"
    cmds = fresh_fallback()(s, TEAM_ID, MY_PLAYER_ID)
    show(cmds); check_ids(cmds)
    assert cmds[0]["parameters"] == {"target_player_id": 1, "method": "THROW"}
    print()


def test_parse():
    print("=== PARSE TESTS ===")
    tests = [
        ('[{"commandType":"GK_DISTRIBUTE","playerId":0,"parameters":{"target_player_id":3,"method":"KICK"},"duration":0}]', 1),
        ('[{"commandType":"MOVE_TO","playerId":0,"parameters":{"target_x":-49.5,"target_y":2,"sprint":false},"duration":0}]', 1),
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
    test_stays_home()
    test_kick_long_when_attacking()
    test_throw_short_when_protecting()
    test_parse()
    print("All GK tests passed")
    if "--llm" in sys.argv:
        test_llm()
    else:
        print("Skipping LLM test. Run with --llm to test.")
