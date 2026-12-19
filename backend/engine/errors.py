# WHAT: One shared error type for the whole engine: EngineError.
# WHY:  Every step can fail for ordinary reasons (bad file, wrong API key, rate limit).
#       Raising EngineError with a human-readable message lets the runner and the graph
#       show a clear sentence to the user instead of a Python stack trace.
# HOW:  raise EngineError("what went wrong and what to do"). The graph's trace wrapper
#       catches it, records the failed step, and stops the run cleanly.


class EngineError(Exception):
    """A readable error from any engine step."""
