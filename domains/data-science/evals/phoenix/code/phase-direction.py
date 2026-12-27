# Phoenix code evaluator: phase-direction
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


def _text(output):
    if isinstance(output, dict):
        v = output.get("value", output)
        return v if isinstance(v, str) else str(v)
    return output if isinstance(output, str) else str(output)


def evaluate(metadata):
    a = _attrs(metadata)
    d = _get(a, "governor.phase.transition_direction")
    t = _get(a, "governor.phase.transition_trigger")
    if d is None:
        return {"label": "no_data", "explanation": "no transition_direction attribute"}
    label = d if d in ("forward", "backward") else "other"
    return {"label": label, "explanation": "direction=" + str(d) + " trigger=" + str(t)}
