"""Base agent factory for AI soccer position agents."""

import asyncio
import json
import threading
import time
from typing import Callable
from strands import Agent
from strands.models import BedrockModel

from parsing import parse_commands
from state import summarize_state
from fallback import FallbackConfig, build_last_resort


def create_agent(
    system_prompt: str,
    model_id: str = "us.amazon.nova-micro-v1:0",
    *,
    max_tokens: int | None = None,
    temperature: float | None = None,
    read_timeout_s: float | None = None,
    max_attempts: int | None = None,
) -> Agent:
    """Create a Strands Agent with the given system prompt.

    The keyword-only options are for latency-sensitive agents. The match
    server waits at most 5 seconds for a decision, so a call that is slow,
    retried, or long-winded is worth less than a quick fallback:

      max_tokens      caps the response (one JSON command needs ~100 tokens)
      temperature     lower values give more consistent JSON
      read_timeout_s  fail the Bedrock call instead of waiting past the deadline
      max_attempts    total Bedrock attempts, including the first (1 = no retries)

    Leaving them all as None keeps the previous behaviour.
    """
    model_config = {"model_id": model_id}
    if max_tokens is not None:
        model_config["max_tokens"] = max_tokens
    if temperature is not None:
        model_config["temperature"] = temperature

    client_config = None
    if read_timeout_s is not None or max_attempts is not None:
        from botocore.config import Config

        kwargs = {}
        if read_timeout_s is not None:
            kwargs["read_timeout"] = read_timeout_s
            kwargs["connect_timeout"] = min(2.0, read_timeout_s)
        if max_attempts is not None:
            kwargs["retries"] = {"total_max_attempts": max_attempts, "mode": "standard"}
        client_config = Config(**kwargs)

    model = BedrockModel(boto_client_config=client_config, **model_config)
    return Agent(model=model, system_prompt=system_prompt)


def parse_prompt(payload) -> dict:
    """Parse the invocation payload's prompt, accepting either str or dict.

    The main path has always accepted both, but the error handler used to
    re-parse with a bare json.loads(), which raises TypeError on a dict. That
    exception was caught by the outer bare except, so the rule-based fallback
    was skipped entirely and control fell through to the last resort.
    """
    prompt = payload.get("prompt", "{}")
    if isinstance(prompt, dict):
        return prompt
    try:
        parsed = json.loads(prompt)
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def team_id_from(prompt_data: dict, log, label: str) -> int:
    """teamId from the payload; HOME only as a loudly logged last resort.

    teamId is authoritative input, not a guessable default. Silently
    defaulting to 0 makes an away agent emit commands tagged HOME, which the
    server attributes to the opposing team — and leaves nothing in the logs
    to explain why the away side played as though it were the home side.
    """
    team_id = prompt_data.get("teamId")
    if team_id is None:
        log.error(
            f"{label}: payload contained no teamId; falling back to HOME (0). "
            "Commands this tick may be attributed to the wrong team."
        )
        return 0
    return team_id


def create_invoke_handler(
    app,
    agent: Agent,
    my_player_id: int,
    position_label: str,
    fallback_fn: Callable[[dict, int, int], list[dict]],
    fallback_cfg: FallbackConfig,
    *,
    summarize_fn: Callable[[dict, int, int, str], str] = summarize_state,
    reset_history_each_tick: bool = False,
    rules_first: Callable[[dict, int, int], list[dict] | None] | None = None,
    llm_deadline_s: float | None = None,
    validate_fn: Callable[[list[dict], dict, int, int], bool] | None = None,
):
    """Create and register the @app.entrypoint invoke handler.

    Three layers of error handling, from best to worst:
      1. LLM response → parse into commands
      2. fallback_fn(game_state, team_id, my_player_id) → rule-based commands
      3. last-resort command from fallback_cfg → single safe command

    Options (defaults keep the previous behaviour):
      summarize_fn             builds the text sent to the LLM, same signature
                               as state.summarize_state
      reset_history_each_tick  clear the agent's conversation before each call.
                               A Strands Agent otherwise keeps up to 40 prior
                               messages (about 20 ticks), which grows every
                               prompt and slows each decision. Turn this on when
                               everything the model needs is in the summary.
      rules_first              rules_first(game_state, team_id, player_id)
                               returns commands to send without asking the
                               LLM, or None to ask it. Used for urgent ticks
                               (on the ball), where waiting 1-3 s for a model
                               means acting on a stale state.
      llm_deadline_s           hard wall-clock budget for the LLM call. Past
                               it the fallback answers. Ticks arrive about
                               every 2 s and the server gives up at 5 s, and
                               botocore timeouts alone don't bound the total
                               (connect + read can exceed 5 s). While a timed
                               out call is still running, later ticks skip the
                               LLM instead of queueing behind it.
      validate_fn              validate_fn(commands, game_state, team_id,
                               player_id) returns False when the LLM's
                               commands can't work (e.g. SHOOT without the
                               ball). The fallback answers instead.
    """
    log = app.logger
    last_resort = build_last_resort(fallback_cfg, my_player_id)
    llm_busy = threading.Lock()

    def call_llm(state_summary: str) -> str:
        if reset_history_each_tick:
            agent.messages.clear()
        return str(agent(state_summary))

    def call_llm_locked(state_summary: str) -> str:
        try:
            return call_llm(state_summary)
        finally:
            llm_busy.release()

    async def ask_llm(state_summary: str) -> str | None:
        """Model text, or None when it is busy or past the deadline."""
        if llm_deadline_s is None:
            return call_llm(state_summary)
        if not llm_busy.acquire(blocking=False):
            log.warn(f"{position_label} previous LLM call still running, using fallback")
            return None
        try:
            future = asyncio.get_running_loop().run_in_executor(None, call_llm_locked, state_summary)
        except Exception:
            llm_busy.release()
            raise
        # A call that outlives the deadline finishes in the background; read
        # its exception so asyncio doesn't log "exception was never retrieved".
        future.add_done_callback(lambda f: f.cancelled() or f.exception())
        try:
            return await asyncio.wait_for(asyncio.shield(future), llm_deadline_s)
        except asyncio.TimeoutError:
            log.warn(f"{position_label} LLM missed the {llm_deadline_s:.1f}s deadline, using fallback")
            return None

    @app.entrypoint
    async def invoke(payload, context):
        # Parsed once, outside the try, so the error handler below can reuse
        # it instead of re-parsing and throwing a second exception.
        prompt_data = parse_prompt(payload)
        team_id = team_id_from(prompt_data, log, position_label)
        try:
            game_state = prompt_data.get("gameState", {})

            # Honor myPlayers from payload if present, otherwise use configured player ID
            my_players = prompt_data.get("myPlayers", [my_player_id])
            effective_pid = my_players[0] if my_players else my_player_id

            log.info(f"{position_label} agent invoked for team {team_id}, controlling player {effective_pid}")

            if rules_first is not None:
                commands = rules_first(game_state, team_id, effective_pid)
                if commands:
                    log.info(f"{position_label} rules answered: {[c.get('commandType') for c in commands]}")
                    yield json.dumps(commands)
                    return

            state_summary = summarize_fn(
                game_state, team_id, effective_pid, position_label
            )

            started = time.monotonic()
            response_text = await ask_llm(state_summary)
            if response_text is None:
                yield json.dumps(fallback_fn(game_state, team_id, effective_pid))
                return
            log.info(f"{position_label} LLM answered in {(time.monotonic() - started) * 1000:.0f} ms")

            def on_recovered(raw: str) -> None:
                # The model wrote Python-flavoured JSON (usually `True`/`False`/`None`).
                # We recovered it rather than dropping the command and falling back —
                # logged so you can see how often your model does this.
                log.warn(f"{position_label} recovered malformed JSON from the model: {raw[:200]}")

            commands = parse_commands(response_text, team_id, effective_pid, on_recovered)

            if commands and validate_fn is not None and not validate_fn(commands, game_state, team_id, effective_pid):
                log.warn(f"{position_label} LLM command doesn't fit who has the ball "
                         f"({[c.get('commandType') for c in commands]}), using fallback")
                yield json.dumps(fallback_fn(game_state, team_id, effective_pid))
                return

            if commands:
                log.info(f"LLM returned {len(commands)} commands: "
                         f"{[c.get('commandType') for c in commands]}")
                yield json.dumps(commands)
            else:
                log.warn(f"LLM parse failed, using fallback. Response: {response_text[:200]}")
                commands = fallback_fn(game_state, team_id, effective_pid)
                log.info(f"Fallback returned {len(commands)} commands")
                yield json.dumps(commands)

        except Exception as e:
            log.error(f"{position_label} agent error: {e}")
            try:
                # Reuse the payload parsed at entry. Re-parsing here is what
                # broke this path: json.loads() on an already-decoded dict
                # raises TypeError, the bare except below swallowed it, and
                # the rule-based fallback never ran.
                my_players = prompt_data.get("myPlayers", [my_player_id])
                effective_pid = my_players[0] if my_players else my_player_id
                commands = fallback_fn(
                    prompt_data.get("gameState", {}),
                    team_id,
                    effective_pid,
                )
                yield json.dumps(commands)
            except Exception as fallback_error:
                log.error(f"{position_label} fallback also failed: {fallback_error}")
                cmd = dict(last_resort)
                # team_id came from the payload at entry, so the last resort
                # is no longer hardcoded to HOME.
                cmd["teamId"] = team_id
                yield json.dumps([cmd])

    return invoke
