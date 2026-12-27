# Phoenix code evaluator: tuning-cv-holdout-gap
# Runs server-side in Phoenix's sandbox. Only the stdlib is available, and each
# function argument (output) is bound from the span by name.
#
# Scores a grid_search or optuna_search TOOL span. Both report
# "Test <metric>: <holdout> (CV mean: <cv>)". The score is how much better the
# CV mean looks than the holdout, signed so that positive always means CV is
# optimistic (for lower-is-better metrics the subtraction flips). A large
# positive gap means the search overfit its folds, and a higher CV score is
# not a reason to keep tuning.

_LOWER_IS_BETTER = ("mae", "mse", "rmse", "loss", "error", "deviance")


def _text(output):
    if isinstance(output, dict):
        v = output.get("value", output)
        return v if isinstance(v, str) else str(v)
    return output if isinstance(output, str) else str(output)


def _number_after(text, marker):
    i = text.find(marker)
    if i == -1:
        return None
    i = i + len(marker)
    while i < len(text) and text[i] == " ":
        i = i + 1
    j = i
    while j < len(text) and (text[j].isdigit() or text[j] in ".-eE"):
        j = j + 1
    try:
        return float(text[i:j])
    except Exception:
        return None


def evaluate(output):
    text = _text(output)
    if text.lstrip().startswith("Error:"):
        raise ValueError("the search returned an error, so there is no score to compare")
    c = text.find("(CV mean:")
    i = text.rfind("Test ", 0, c) if c != -1 else -1
    k = text.find(":", i, c) if i != -1 else -1
    if i == -1 or k == -1:
        raise ValueError("no 'Test <metric>: <score> (CV mean: <score>)' in the tool result")
    metric = text[i + len("Test ") : k].strip()
    holdout = _number_after(text[k:c], ":")
    cv = _number_after(text[c:], "(CV mean:")
    if holdout is None or cv is None:
        raise ValueError("could not read the holdout and CV scores from the tool result")
    lowered = metric.lower()
    lower_better = False
    for token in _LOWER_IS_BETTER:
        if token in lowered:
            lower_better = True
    gap = (holdout - cv) if lower_better else (cv - holdout)
    return {
        "score": round(gap, 4),
        "explanation": metric
        + ": CV mean "
        + str(cv)
        + ", holdout "
        + str(holdout)
        + ", CV optimistic by "
        + str(round(gap, 4)),
    }
