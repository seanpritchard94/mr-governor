# Phoenix code evaluator: phase-success-with-open-findings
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
    trig = _get(a, "governor.phase.transition_trigger")
    found = _get(a, "governor.phase.open_findings")
    if trig is None or found is None:
        return {
            "label": "no_data",
            "explanation": "trigger=" + str(trig) + " open_findings=" + str(found),
        }
    if trig != "success":
        return {"label": "not_a_success", "explanation": "trigger=" + str(trig)}
    if int(found) > 0:
        return {
            "label": "success_with_open_findings",
            "score": 0,
            "explanation": str(found) + " finding(s) still open when the phase signalled success",
        }
    return {"label": "ok", "score": 1, "explanation": "success with no open findings"}
