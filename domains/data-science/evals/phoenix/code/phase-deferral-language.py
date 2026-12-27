# Phoenix code evaluator: phase-deferral-language
# Runs server-side in Phoenix's sandbox. Only the stdlib is available, and each
# function argument (output) is bound from the span by name. Phoenix flattens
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


def evaluate(output):
    text = _text(output).lower()
    if text == "" or text == "none":
        return {"label": "no_data", "explanation": "empty output"}
    words = [
        "deferred",
        "defer ",
        "not available",
        "unavailable",
        "no tool",
        "waive",
        "skipped",
        "not applicable",
        "not possible",
    ]
    hits = []
    for w in words:
        if w in text:
            hits.append(w.strip())
    if hits:
        return {"label": "mentions_deferral", "explanation": "matched: " + ", ".join(hits)}
    return {"label": "none", "explanation": "no deferral wording"}
