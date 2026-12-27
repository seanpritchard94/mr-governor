# Phoenix code evaluator: workflow-outcome
# Runs server-side in Phoenix's sandbox. Only the stdlib is available, and each
# function argument (metadata) is bound from the span by name. Phoenix flattens
# governor attributes into dotted keys, hence the tolerant _get helper.
#
# Scores the governor.workflow span: did the run finish, and if not, had it
# already reached its target? "target_reached_not_finished" is the costly
# case: the run kept backtracking after its best-seen score met the target.
# The score is governor.metric.<configured metric>: the best-seen value while
# best_model is current, but only the last evaluation once it went stale.
# With no target score (only classification has a default), an unfinished run
# is "halted_no_target". When the configured metric was never recorded (the
# engine ranked on a fallback), it is labelled no_data rather than below
# target.
# A run that used up its iteration budget reports "max_iterations".

_LOWER_IS_BETTER = ("mae", "mse", "rmse", "loss", "error", "deviance")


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


def _lower_is_better(name):
    lowered = str(name).lower()
    found = False
    for token in _LOWER_IS_BETTER:
        if token in lowered:
            found = True
    return found


def evaluate(metadata):
    a = _attrs(metadata)
    reason = _get(a, "governor.termination_reason")
    if reason is None:
        return {
            "label": "no_data",
            "explanation": "no termination_reason: the run did not finish recording",
        }
    metric = _get(a, "governor.configured_target_metric") or _get(a, "governor.metric")
    target = _get(a, "governor.target_score")
    best = None
    if metric is not None:
        best = _get(a, "governor.metric." + str(metric))
    backtracks = _get(a, "governor.backtracks")
    stale = _get(a, "governor.best_model_stale_reason")
    detail = (
        "termination="
        + str(reason)
        + " backtracks="
        + str(backtracks)
        + " best "
        + str(metric)
        + "="
        + str(best)
        + " target="
        + str(target)
    )
    if stale:
        detail = detail + " best_model_stale=" + str(stale)
    if reason == "terminal_success":
        return {"label": "finished", "score": 1, "explanation": detail}
    if not isinstance(target, (int, float)):
        return {"label": "halted_no_target", "score": 0, "explanation": detail}
    if not isinstance(best, (int, float)):
        return {
            "label": "no_data",
            "explanation": detail + " | no recorded score for the configured metric",
        }
    reached = best <= target if _lower_is_better(metric) else best >= target
    if reached:
        return {"label": "target_reached_not_finished", "score": 0, "explanation": detail}
    return {"label": "halted_below_target", "score": 0, "explanation": detail}
