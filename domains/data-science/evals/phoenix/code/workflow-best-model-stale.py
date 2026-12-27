# Phoenix code evaluator: workflow-best-model-stale
# Runs server-side in Phoenix's sandbox. Only the stdlib is available, and each
# function argument (metadata) is bound from the span by name. Phoenix flattens
# governor attributes into dotted keys, hence the tolerant _get helper.
#
# Scores the governor.workflow span: did the run end with a best_model that a
# later feature-engineering step invalidated? A stale best_model was fitted on
# columns the final dataset no longer has, so it cannot predict on it.
# The attribute is omitted when there is no stale reason, so its absence on a
# finished span means current.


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
    if _get(a, "governor.termination_reason") is None:
        return {
            "label": "no_data",
            "explanation": "no termination_reason: the run did not finish recording",
        }
    stale = _get(a, "governor.best_model_stale_reason")
    if stale:
        return {
            "label": "stale",
            "score": 0,
            "explanation": "best_model stale at run end: " + str(stale),
        }
    return {"label": "current", "score": 1, "explanation": "best_model was current at run end"}
