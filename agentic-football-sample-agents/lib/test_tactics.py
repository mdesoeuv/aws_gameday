"""Tests for tactics.py, the opt-in fallback/agent_base options it relies on.

Run directly:  python test_tactics.py
"""

import asyncio
import copy
import json

from test_helpers import mock_agentcore, GAME_STATE
mock_agentcore()

from fallback import FallbackConfig, GK_CONFIG, build_fallback
from tactics import (
    ATTACK, PROTECT, CHASE, Tactics, format_snapshot,
    mode_from_instruction, mode_from_score, normalize_stamina,
)

HOME, AWAY = 0, 1


def _state(**overrides):
    s = copy.deepcopy(GAME_STATE)
    s.update(overrides)
    return s


def test_mode_from_score():
    assert mode_from_score(0, late=False) == ATTACK
    assert mode_from_score(1, late=False) == ATTACK
    assert mode_from_score(1, late=True) == PROTECT
    assert mode_from_score(2, late=False) == PROTECT
    assert mode_from_score(-1, late=False) == ATTACK
    assert mode_from_score(-1, late=True) == CHASE
    print("  [PASS] score/time → mode")


def test_workshop_coaching_examples():
    """The four example instructions from the workshop map to the intended mode."""
    cases = {
        "Press higher, win the ball back quickly": ATTACK,
        "Hold position, wait for counter-attack": PROTECT,   # 'attack' inside 'counter-attack' must not win
        "Focus on possession, slow the game down": PROTECT,
        "Push forward, we need a goal": CHASE,
        "mode: protect": PROTECT,
        "MODE=chase please": CHASE,
        "mode: auto": "AUTO",
        "back to normal": "AUTO",
        "Salomon, move left, tackle Rincon, and shoot": None,  # player-specific: left to the LLM
    }
    for text, expected in cases.items():
        got = mode_from_instruction(text)
        assert got == expected, f"{text!r}: expected {expected}, got {got}"
    print(f"  [PASS] {len(cases)} coaching phrases map to the right mode")


def test_score_is_read_from_our_side():
    t = Tactics(match_duration_s=300)
    s = _state(score={"home": 2, "away": 0})
    assert t.observe(s, HOME).mode == PROTECT
    assert t.observe(s, AWAY).mode == ATTACK
    assert t.observe(s, AWAY).goal_diff == -2
    print("  [PASS] goal difference uses teamId (HOME vs AWAY)")


def test_late_game_and_disabled_clock():
    s = _state(score={"home": 0, "away": 1}, gameTime=250)
    assert Tactics(match_duration_s=300).observe(s, HOME).mode == CHASE
    assert Tactics(match_duration_s=0).observe(s, HOME).mode == ATTACK  # clock rules off
    print("  [PASS] late-game rules, and MATCH_DURATION_S=0 disables them")


def test_team_chat_strings_and_objects():
    t = Tactics()
    s = _state(teamChat=["Press higher, win the ball back quickly"])
    snap = t.observe(s, HOME)
    assert snap.coach == ["Press higher, win the ball back quickly"] and snap.source == "coach"

    # Same message re-sent next tick is not duplicated
    s2 = _state(tick=151, teamChat=["Press higher, win the ball back quickly"])
    assert len(t.observe(s2, HOME).coach) == 1

    # Object entries, with an id so a repeated text is still recorded
    s3 = _state(tick=152, teamChat=[{"id": "m2", "message": "Hold position, wait for counter-attack"}])
    snap = t.observe(s3, HOME)
    assert snap.mode == PROTECT and snap.coach[-1].startswith("Hold position")

    # Back to score-based
    s4 = _state(tick=153, teamChat=[{"id": "m3", "text": "mode: auto"}])
    snap = t.observe(s4, HOME)
    assert snap.source == "score" and len(snap.coach) == 3
    print("  [PASS] teamChat: strings, objects, de-duplication, mode override and reset")


def test_new_match_resets_coaching():
    t = Tactics()
    t.observe(_state(tick=500, gameTime=200, teamChat=["mode: chase"]), HOME)
    snap = t.observe(_state(tick=1, gameTime=0, teamChat=[]), HOME)
    assert snap.coach == [] and snap.source == "score"
    print("  [PASS] coaching history resets when a new match starts")


def test_kickoff_and_stamina():
    t = Tactics()
    snap = t.observe(_state(playMode="KICK_OFF", modeTeamId=1), HOME, 3)
    assert snap.kickoff and snap.our_kickoff is False
    assert snap.stamina == 0.65  # fixture value for home P3

    assert normalize_stamina(65) == 0.65
    assert normalize_stamina(0.4) == 0.4
    assert normalize_stamina(None) is None
    text = format_snapshot(snap, "FWD1")
    assert "KICKOFF: THEIRS" in text and "MODE: ATTACK" in text
    print("  [PASS] kickoff side, stamina scale (0-1 and 0-100)")


def test_summarize_appends_tactics_block():
    t = Tactics()
    s = _state(teamChat=["Push forward, we need a goal"])
    out = t.summarize(s, HOME, 2, "MID")
    assert ">>> YOUR PLAYER (MID" in out, "base summary missing"
    assert "## Tactics" in out and "MODE: CHASE (set by coach)" in out
    assert '"Push forward, we need a goal"' in out
    print("  [PASS] summary = base state + tactics block with coach text")


def test_adaptive_fallback_switches_config_and_eases_off_when_tired():
    attack = FallbackConfig(possession_action="SHOOT_OR_ADVANCE", advance_x_factor=0.75, advance_sprint=True)
    protect = FallbackConfig(possession_action="SHOOT_OR_ADVANCE", advance_x_factor=0.3, advance_sprint=True)
    t = Tactics()
    fb = t.build_fallback({ATTACK: attack, PROTECT: protect})

    s = _state()  # home P3 has the ball at x=14, score 1-0, early → ATTACK
    cmd = fb(s, HOME, 3)[0]
    assert cmd["commandType"] == "MOVE_TO" and cmd["parameters"]["target_x"] == 55 * 0.75

    s = _state(score={"home": 3, "away": 0})
    assert fb(s, HOME, 3)[0]["parameters"]["target_x"] == 55 * 0.3

    s = _state()
    s["players"][3]["stamina"] = 0.2
    assert fb(s, HOME, 3)[0]["parameters"]["sprint"] is False
    print("  [PASS] fallback follows the mode, and stops sprinting when tired")


def test_gk_distribution_options_and_default_unchanged():
    s = _state()
    s["ball"]["possessionAgentId"] = "agentId_0"
    default = build_fallback(GK_CONFIG)(s, HOME, 0)[0]
    assert default["parameters"] == {"target_player_id": 1, "method": "THROW"}, default

    kick = FallbackConfig(possession_action="GK_DISTRIBUTE", distribute_method="KICK",
                          distribute_target="most_advanced")
    cmd = build_fallback(kick)(s, HOME, 0)[0]
    assert cmd["parameters"] == {"target_player_id": 4, "method": "KICK"}, cmd  # P4 at x=20 is furthest up
    print("  [PASS] GK KICK to most advanced; existing GK_CONFIG still THROWs to nearest")


def test_invoke_handler_options():
    """summarize_fn is used, history is cleared per tick, and defaults are unchanged."""
    from agent_base import create_invoke_handler
    from test_helpers import _FakeApp

    class FakeAgent:
        def __init__(self):
            self.messages, self.prompts = [], []

        def __call__(self, prompt):
            self.prompts.append(prompt)
            self.messages += [{"role": "user"}, {"role": "assistant"}]
            return '[{"commandType":"INTERCEPT","parameters":{"aggressive":true}}]'

    async def run(handler):
        payload = {"prompt": json.dumps({"gameState": GAME_STATE, "teamId": 0, "myPlayers": [2]})}
        return [chunk async for chunk in handler(payload, None)]

    for reset in (False, True):
        agent = FakeAgent()
        handler = create_invoke_handler(
            _FakeApp(), agent, 2, "MID", lambda *a: [], FallbackConfig(),
            summarize_fn=lambda gs, tid, pid, label: f"CUSTOM {label} {pid}",
            reset_history_each_tick=reset,
        )
        asyncio.run(run(handler))
        out = asyncio.run(run(handler))
        assert agent.prompts == ["CUSTOM MID 2"] * 2
        assert len(agent.messages) == (2 if reset else 4), (reset, len(agent.messages))
        assert json.loads(out[0])[0]["playerId"] == 2
    print("  [PASS] invoke handler: custom summarizer, optional per-tick history reset")


def test_create_agent_options():
    import os
    os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")
    from agent_base import create_agent

    plain = create_agent("x")
    assert "max_tokens" not in plain.model.config

    tuned = create_agent("x", max_tokens=150, temperature=0.2, read_timeout_s=3.5, max_attempts=1)
    assert tuned.model.config["max_tokens"] == 150 and tuned.model.config["temperature"] == 0.2
    client_cfg = tuned.model.client.meta.config
    assert client_cfg.read_timeout == 3.5
    assert client_cfg.retries["total_max_attempts"] == 1
    print("  [PASS] create_agent: token cap, temperature, timeout and no retries")


def test_repeated_instruction_is_honoured():
    """attack → protect → attack used to stay in PROTECT: the repeat was deduped by text."""
    t = Tactics()
    t.observe(_state(tick=1, teamChat=["mode: attack"]), HOME)
    assert t.observe(_state(tick=2, teamChat=["mode: attack", "mode: protect"]), HOME).mode == PROTECT
    snap = t.observe(_state(tick=3, teamChat=["mode: attack", "mode: protect", "mode: attack"]), HOME)
    assert snap.mode == ATTACK and len(snap.coach) == 3
    # Re-sent unchanged: nothing new
    assert len(t.observe(_state(tick=4, teamChat=["mode: attack", "mode: protect", "mode: attack"]), HOME).coach) == 3
    # Sliding window of the last 2 messages
    t2 = Tactics()
    t2.observe(_state(tick=1, teamChat=["mode: chase", "mode: protect"]), HOME)
    snap = t2.observe(_state(tick=2, teamChat=["mode: protect", "mode: chase"]), HOME)
    assert snap.mode == CHASE and snap.coach == ["mode: chase", "mode: protect", "mode: chase"]
    print("  [PASS] teamChat: repeated instruction and sliding window")


def test_kickoff_side_inferred():
    t = Tactics()
    t.observe(_state(tick=10, score={"home": 0, "away": 0}), HOME)
    s = _state(tick=11, score={"home": 1, "away": 0}, playMode="KICK_OFF", modeTeamId=None)
    s["ball"]["isFree"] = True
    assert t.observe(s, HOME).our_kickoff is False     # we scored, they kick off
    assert t.observe(s, AWAY).our_kickoff is True
    # The ball holder wins over the score rule
    s2 = _state(tick=12, score={"home": 1, "away": 0}, playMode="KICK_OFF", modeTeamId=None)
    s2["ball"]["position"] = {"x": 14, "y": -5, "z": 0}   # at home P3
    assert t.observe(s2, HOME).our_kickoff is True
    print("  [PASS] kickoff side from the last goal or the ball holder when modeTeamId is missing")


def test_countdown_clock_does_not_reset_history():
    t = Tactics()
    t.observe(_state(tick=1, gameTime=300, teamChat=["mode: chase"]), HOME)
    snap = t.observe(_state(tick=2, gameTime=290, teamChat=["mode: chase"]), HOME)
    assert snap.source == "coach" and snap.mode == CHASE
    print("  [PASS] a decreasing gameTime with an increasing tick is not a new match")


def test_llm_deadline_and_rules_first():
    import time
    from agent_base import create_invoke_handler
    from test_helpers import _FakeApp

    class SlowAgent:
        def __init__(self, delay):
            self.messages, self.calls, self.delay = [], 0, delay

        def __call__(self, prompt):
            self.calls += 1
            time.sleep(self.delay)
            return '[{"commandType":"INTERCEPT","parameters":{"aggressive":true}}]'

    fallback = lambda gs, tid, pid: [{"commandType": "SET_STANCE", "playerId": pid, "teamId": tid,
                                       "parameters": {"stance": 1}, "duration": 0}]
    payload = {"prompt": json.dumps({"gameState": GAME_STATE, "teamId": 0, "myPlayers": [2]})}

    async def run(handler):
        return [json.loads(c) async for c in handler(payload, None)]

    async def two_ticks(handler):
        # Timed inside the loop: asyncio.run() itself waits for the background
        # thread at shutdown, which a long-lived server loop never does.
        started = time.monotonic()
        out = await run(handler), await run(handler)
        return out, time.monotonic() - started

    slow = SlowAgent(0.5)
    h = create_invoke_handler(_FakeApp(), slow, 2, "MID", fallback, FallbackConfig(), llm_deadline_s=0.1)
    (out1, out2), elapsed = asyncio.run(two_ticks(h))
    assert elapsed < 0.3, f"deadline not enforced ({elapsed:.2f}s)"
    assert out1[0][0]["commandType"] == "SET_STANCE" and out2[0][0]["commandType"] == "SET_STANCE"
    assert slow.calls == 1, "second tick must not queue behind the running call"
    time.sleep(0.5)

    fast = SlowAgent(0.0)
    h = create_invoke_handler(_FakeApp(), fast, 2, "MID", fallback, FallbackConfig(), llm_deadline_s=1.0)
    assert asyncio.run(run(h))[0][0]["commandType"] == "INTERCEPT"

    fast = SlowAgent(0.0)
    h = create_invoke_handler(_FakeApp(), fast, 2, "MID", fallback, FallbackConfig(), llm_deadline_s=1.0,
                              rules_first=lambda gs, tid, pid: [{"commandType": "SHOOT", "playerId": pid,
                                                                  "teamId": tid, "parameters": {}, "duration": 0}])
    assert asyncio.run(run(h))[0][0]["commandType"] == "SHOOT" and fast.calls == 0
    print("  [PASS] LLM deadline, no queueing behind a slow call, rules_first skips the LLM")


if __name__ == "__main__":
    print("=== TACTICS ===")
    test_mode_from_score()
    test_workshop_coaching_examples()
    test_score_is_read_from_our_side()
    test_late_game_and_disabled_clock()
    test_team_chat_strings_and_objects()
    test_new_match_resets_coaching()
    test_kickoff_and_stamina()
    test_summarize_appends_tactics_block()
    test_adaptive_fallback_switches_config_and_eases_off_when_tired()
    test_gk_distribution_options_and_default_unchanged()
    test_invoke_handler_options()
    test_create_agent_options()
    test_repeated_instruction_is_honoured()
    test_kickoff_side_inferred()
    test_countdown_clock_does_not_reset_history()
    test_llm_deadline_and_rules_first()
    print("All tactics tests passed")
