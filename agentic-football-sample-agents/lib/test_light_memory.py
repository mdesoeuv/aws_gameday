"""Tests for lib/light_memory.py: last shot, last 3 orders, reset on a new match."""
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))
from light_memory import LightMemory  # noqa: E402


def state(tick, score=(0, 0), me=(30, 0), gk=(50, 4)):
    return {"tick": tick, "score": {"home": score[0], "away": score[1]}, "players": [
        {"agentId": "agentId_3", "teamCode": "home", "position": {"x": me[0], "y": me[1]}},
        {"agentId": "agentId_0", "teamCode": "away", "position": {"x": gk[0], "y": gk[1]}}]}


def mv(x):
    return [{"commandType": "MOVE_TO", "parameters": {"target_x": x, "target_y": 0, "sprint": False}}]


def test_keeps_last_three_orders():
    m = LightMemory()
    for t in range(1, 6):
        s = state(t)
        m.observe(s, 0)
        m.record_orders(mv(t), s, 0, 3)
    assert [o["tick"] for o in m.orders] == [3, 4, 5]


def test_last_shot_and_goal_result():
    m = LightMemory()
    s = state(10)
    m.observe(s, 0)
    m.record_orders([{"commandType": "SHOOT", "parameters": {"aim_location": "BL", "power": 1.0}}], s, 0, 3)
    assert m.last_shot["aim"] == "BL" and m.last_shot["pos"] == (30.0, 0.0)
    text = m.summary(state(12, score=(1, 0)), 0)
    assert "GOAL" in text and "aim BL" in text and "(50,4)" in text
    assert "no goal" in m.summary(state(12), 0)


def test_reset_when_tick_goes_back():
    m = LightMemory()
    s = state(50)
    m.observe(s, 0)
    m.record_orders(mv(1), s, 0, 3)
    m.observe(state(2), 0)
    assert not m.orders and m.last_shot is None and m.summary(state(2), 0) == "" or "keeper" in m.summary(state(2), 0)
    assert not m.orders


def test_same_tick_replaces_order():
    m = LightMemory()
    s = state(7)
    m.record_orders(mv(1), s, 0, 3)
    m.record_orders(mv(2), s, 0, 3)
    assert len(m.orders) == 1 and m.orders[0]["params"]["target_x"] == 2


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} light_memory tests passed")
