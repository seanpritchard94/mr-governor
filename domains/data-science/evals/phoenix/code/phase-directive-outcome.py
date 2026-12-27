# Phoenix code evaluator: phase-directive-outcome
# Runs server-side in Phoenix's sandbox. Only the stdlib is available, and each
# function argument (input, output, metadata) is bound from the span by name.
# Phoenix flattens governor attributes into dotted keys, hence the tolerant
# _get helper.
#
# Scores a phase that was handed a directive by a backtracking phase. The
# engine only checks that each required tool was called, so a call that was
# refused still lets the phase signal success. This checks that each required
# tool returned at least one non-error result, as the specialist records in
# governor.phase.unmet_required_tools (the span's tool log is capped, so it
# only supplies detail for the explanation):
#   satisfied: every required tool succeeded at least once.
#   waived:    the phase signalled success with a required tool unmet.
#   blocked:   the phase left by another trigger with a required tool unmet,
#              which is how an infeasible directive wedges a run in a loop.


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


def _value(v):
    if isinstance(v, dict) and "value" in v and len(v) <= 2:
        v = v["value"]
    if isinstance(v, str):
        try:
            import json

            v = json.loads(v)
        except Exception:
            return None
    return v if isinstance(v, dict) else None


def evaluate(input, output, metadata):
    a = _attrs(metadata)
    inp = _value(input)
    out = _value(output)
    if inp is None or out is None:
        return {"label": "no_data", "explanation": "span input or output is not JSON"}
    directive = inp.get("inbound_directive")
    if not isinstance(directive, dict):
        return {"label": "no_data", "explanation": "no inbound directive on this phase"}
    # The engine drops required tools the phase cannot call, and only the
    # specialist sees every call, so both lists come from its phase stats.
    # Spans recorded before it published them cannot be scored.
    required = _get(a, "governor.phase.enforced_required_tools")
    unmet = _get(a, "governor.phase.unmet_required_tools")
    if not isinstance(required, list) or not isinstance(unmet, list):
        return {
            "label": "no_data",
            "explanation": "span predates enforced and unmet required-tool stats",
        }
    if not required:
        return {
            "label": "no_required_tools",
            "explanation": "the engine enforced no required tools",
        }

    refused = {}
    logged = {}
    for entry in out.get("tool_log") or []:
        if isinstance(entry, dict):
            tool = entry.get("tool")
            logged[tool] = True
            if entry.get("error"):
                refused[tool] = refused.get(tool, 0) + 1
    forbidden = directive.get("forbidden_tools") or []
    notes = []
    for tool in unmet:
        if tool in forbidden:
            notes.append(str(tool) + " (also forbidden by the directive)")
        elif tool in refused:
            notes.append(str(tool) + " (refused " + str(refused[tool]) + "x in the logged calls)")
        elif tool not in logged:
            notes.append(str(tool) + " (not in the logged calls)")
        else:
            notes.append(str(tool) + " (no successful call)")

    transition = out.get("transition") if isinstance(out.get("transition"), dict) else {}
    trigger = transition.get("trigger") or _get(a, "governor.phase.transition_trigger")
    target = transition.get("target") or _get(a, "governor.phase.transition_target")
    names = []
    for tool in required:
        names.append(str(tool))
    detail = (
        "trigger="
        + str(trigger)
        + " target="
        + str(target)
        + " prior_attempts="
        + str(inp.get("prior_attempts"))
        + " required="
        + ", ".join(names)
    )
    if notes:
        detail = detail + " | unmet: " + "; ".join(notes)

    if not unmet:
        return {"label": "satisfied", "score": 1, "explanation": detail}
    if trigger == "success":
        return {"label": "waived", "score": 0, "explanation": detail}
    return {"label": "blocked", "score": 0, "explanation": detail}
