"""Light in-process memory for the extremely-aggressive agents (no AgentCore Memory).

Keeps, per (team, player), in this process only:
  - the last shot (tick, where from, aim, power, score at that moment)
  - the last 3 orders this agent sent
  - where the opposing keeper was last seen

It is cleared when `tick` goes backwards (a new match). The summary is one
short block for the LLM. Nothing is persisted and nothing calls the network.
"""

from __future__ import annotations

from collections import deque

from state import _is_my_team, _player_idx

MAX_ORDERS = 3


def _score(game_state: dict, team_id: int) -> tuple[int, int]:
    s = game_state.get("score") or {}
    home, away = int(s.get("home", 0) or 0), int(s.get("away", 0) or 0)
    return (home, away) if team_id == 0 else (away, home)


def _pos(p: dict | None) -> tuple[float, float]:
    pos = (p or {}).get("position") or {}
    return float(pos.get("x", 0) or 0), float(pos.get("y", 0) or 0)


class LightMemory:
    def __init__(self, max_orders: int = MAX_ORDERS):
        self.max_orders = max_orders
        self.reset()

    def reset(self) -> None:
        self.last_tick: float | None = None
        self.orders: deque = deque(maxlen=self.max_orders)
        self.last_shot: dict | None = None
        self.keeper_pos: tuple[float, float] | None = None

    def observe(self, game_state: dict, team_id: int) -> None:
        """Call once per tick with the new state."""
        tick = game_state.get("tick")
        if isinstance(tick, (int, float)):
            if isinstance(self.last_tick, (int, float)) and tick < self.last_tick:
                self.reset()
            self.last_tick = tick
        gk = next((p for p in game_state.get("players") or []
                   if _player_idx(p) == 0 and not _is_my_team(p, team_id)), None)
        if gk is not None:
            self.keeper_pos = _pos(gk)

    def record_orders(self, commands: list[dict], game_state: dict, team_id: int, pid: int) -> None:
        """Remember what this agent just sent (LLM or fallback). One entry per tick."""
        tick = game_state.get("tick")
        if not commands:
            return
        if self.orders and tick is not None and self.orders[-1]["tick"] == tick:
            self.orders.pop()
        c = commands[0]
        params = c.get("parameters") or {}
        self.orders.append({"tick": tick, "type": c.get("commandType"), "params": dict(params)})
        if c.get("commandType") == "SHOOT":
            me = next((p for p in game_state.get("players") or []
                       if _player_idx(p) == pid and _is_my_team(p, team_id)), None)
            self.last_shot = {
                "tick": tick, "pos": _pos(me), "aim": params.get("aim_location"),
                "power": params.get("power"), "score": _score(game_state, team_id),
            }

    def summary(self, game_state: dict, team_id: int) -> str:
        lines = []
        if self.last_shot:
            s = self.last_shot
            mine_then, theirs_then = s["score"]
            mine, theirs = _score(game_state, team_id)
            result = "GOAL" if mine > mine_then else "no goal"
            lines.append(f"Last shot: tick {s['tick']} from ({s['pos'][0]:.0f},{s['pos'][1]:.0f}) "
                         f"aim {s['aim']} power {s['power']} -> {result} (score {mine_then}-{theirs_then} then, "
                         f"{mine}-{theirs} now)")
        if self.keeper_pos:
            lines.append(f"Their keeper was last at ({self.keeper_pos[0]:.0f},{self.keeper_pos[1]:.0f})")
        if self.orders:
            lines.append("Your last orders (oldest first): " + "; ".join(
                f"t{o['tick']} {o['type']} {o['params']}" for o in self.orders))
        if not lines:
            return ""
        return "## Memory (this match)\n" + "\n".join(f"- {l}" for l in lines)


_MEMORIES: dict[tuple[int, int], LightMemory] = {}


def get_memory(team_id: int, pid: int) -> LightMemory:
    return _MEMORIES.setdefault((team_id, pid), LightMemory())
