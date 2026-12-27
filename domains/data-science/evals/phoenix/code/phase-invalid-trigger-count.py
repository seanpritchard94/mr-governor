# Phoenix code evaluator: phase-invalid-trigger-count
# Runs server-side in Phoenix's sandbox. Only the stdlib is available, and each
# function argument (metadata) is bound from the span by name. Phoenix flattens
# governor attributes into dotted keys, hence the tolerant _get helper.


def _get(d, key):
    if not isinstance(d, dict):
        return None
    if key in d:
        return d[key]
    i = key.find(".")
    while i != -1:
        head = key[:i]
        if head in d and isinstance(d[head], dict):
            r = _get(d[head], key[i + 1 :])
            if r is not None:
                return r
        i = key.find(".", i + 1)
    return None


def _attrs(metadata):
    if not isinstance(metadata, dict):
        return None
    a = metadata.get("attributes")
    if isinstance(a, str):
        try:
            import json

            a = json.loads(a)
        except Exception:
            return None
    return a


def evaluate(metadata):
    a = _attrs(metadata)
    n = _get(a, "governor.phase.invalid_trigger_count")
    if n is None:
        raise ValueError("span has no governor.phase.invalid_trigger_count attribute")
    calls = _get(a, "governor.phase.tool_calls")
    return {
        "score": int(n),
        "explanation": str(n)
        + " signal_transition call(s) named a trigger the phase has no transition for (phase made "
        + str(calls)
        + " tool call(s))",
    }
