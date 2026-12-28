# Phoenix code evaluator: research-outcome
# Runs server-side in Phoenix's sandbox. Only the stdlib is available, and each
# function argument (metadata) is bound from the span by name. Phoenix flattens
# governor attributes into dotted keys, hence the tolerant _get helper.
#
# Scores the governor.workflow run span of a research run: did it finish with
# an answer at the target score (governor.example.*, mapped from the pack's
# domain_outcome by governor_example.telemetry).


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
    reason = _get(a, "governor.termination_reason")
    if reason is None:
        return {
            "label": "no_data",
            "explanation": "no termination_reason: the run did not finish recording",
        }
    target = _get(a, "governor.example.target_score")
    if target is None:
        # Every domain's run span matches the filter: only research runs carry this.
        return {"label": "no_data", "explanation": "not a research run (no governor.example.*)"}
    reached = _get(a, "governor.example.reached_target")
    score = _get(a, "governor.example.score")
    detail = "termination=" + str(reason) + " score=" + str(score) + " target=" + str(target)
    if reached is True:
        return {"label": "reached_target", "explanation": detail}
    if score is None:
        return {"label": "no_answer", "explanation": detail}
    return {"label": "below_target", "explanation": detail}
