# WHAT: The per-step trace. A decorator that times each graph step and records what
#       happened (status, seconds, model, tokens, attempts, error), plus a function that
#       prints the trace as a table.
# WHY:  The plan says the user can open a "how this was made" view: latency, tokens,
#       retries and errors for every step. Recording it in ONE place (this decorator)
#       means steps never need their own timing code, and a failed step is recorded too.
# HOW:  Put @traced("step name") above a graph step. The step may return a special key
#       "_info" (dict with model, tokens_in, tokens_out, attempts, retries). The wrapper
#       moves it into the trace entry, adds the timing, and returns the trace as
#       {"trace": [entry]}. LangGraph joins these lists across steps automatically
#       (see the Annotated list in graph.py).

import functools
import time

from engine.errors import EngineError

# The website sets this to a function; every step then reports "running" when it starts and its
# finished entry when it ends, so the page can show live progress. None = nobody is listening
# (the command line). One run at a time, so a single module-level variable is enough.
listener = None


def notify(entry: dict):
    if listener is not None:
        listener(entry)


def traced(name: str):
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(state):
            entry = {
                "step": name, "status": "ok", "seconds": 0.0, "model": None,
                "tokens_in": 0, "tokens_out": 0, "attempts": 1, "retries": 0, "error": None,
                "tool_calls": [],
            }
            start = time.perf_counter()
            notify({"step": name, "status": "running", "started": time.time()})
            try:
                update = fn(state) or {}
            except EngineError as e:
                update = {"error": str(e)}
                entry.update(status="failed", error=str(e))
            except Exception as e:  # a bug, not a user problem: still record it cleanly
                message = f"Unexpected error in {name}: {type(e).__name__}: {e}"
                update = {"error": message}
                entry.update(status="failed", error=message)
            entry.update(update.pop("_info", {}))
            entry["seconds"] = round(time.perf_counter() - start, 3)
            update["trace"] = [entry]
            notify(entry)
            return update

        return wrapper

    return decorator


def format_trace(trace: list[dict]) -> str:
    lines = [f"{'STEP':<12}{'STATUS':<9}{'TIME':>8}  {'MODEL':<28}{'TOKENS in/out':>15}{'TRIES':>7}"]
    for t in trace:
        model = t["model"] or "-"
        tokens = f"{t['tokens_in']}/{t['tokens_out']}"
        lines.append(
            f"{t['step']:<12}{t['status']:<9}{t['seconds']:>7.2f}s  {model:<28}{tokens:>15}{t['attempts']:>7}"
        )
        if t["retries"]:
            lines.append(f"{'':<12}(retried {t['retries']}x after temporary API errors)")
        for c in t.get("tool_calls", []):
            args = ", ".join(f"{k}={v!r}" for k, v in c["args"].items())
            result = f"{c['results']} results" if c["ok"] else "REFUSED"
            lines.append(f"{'':<12}tool {c['tool']}({args[:60]}) -> {result}, {c['seconds']:.2f}s")
        if t.get("note"):
            lines.append(f"{'':<12}{t['note']}")
        if t["error"]:
            lines.append(f"{'':<12}error: {t['error']}")
    total_s = sum(t["seconds"] for t in trace)
    total_tok = sum(t["tokens_in"] + t["tokens_out"] for t in trace)
    lines.append(f"Total: {total_s:.2f}s, {total_tok} tokens, money is not tracked here (only free models are allowed by default)")
    return "\n".join(lines)
