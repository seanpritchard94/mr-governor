# Phoenix code evaluator: answer-score
# Runs server-side in Phoenix's sandbox. Only the stdlib is available, and each
# function argument (output) is bound from the span by name.
#
# Scores a check_answer TOOL span: the research domain's deterministic
# fitness measure, which the library reports as "Score <s>: coverage <c>,
# precision <p>; ...". A refused check (no answer yet) has no score.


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
    while j < len(text) and (text[j].isdigit() or text[j] == "."):
        j = j + 1
    try:
        return float(text[i:j])
    except Exception:
        return None


def evaluate(output):
    text = _text(output)
    if not text.lstrip().startswith("Score "):
        raise ValueError("the check returned no score (it was refused or failed)")
    score = _number_after(text, "Score ")
    coverage = _number_after(text, "coverage ")
    precision = _number_after(text, "precision ")
    if score is None:
        raise ValueError("could not read the score from the tool result")
    return {
        "score": score,
        "explanation": "coverage "
        + str(coverage)
        + " x precision "
        + str(precision)
        + " = "
        + str(score),
    }
