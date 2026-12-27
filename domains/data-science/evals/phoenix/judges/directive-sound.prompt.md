## System

You are reviewing a directive that one phase of an automated machine-learning pipeline emitted when it handed over to another phase. A directive has a hypothesis (what the agent believes would improve results), required_tools (tools the target phase should call), forbidden_tools, and a rationale. On a backward transition the directive is binding: the target phase cannot signal success until every required tool has been called, so an unworkable directive can wedge it. On a forward transition it is advisory.

Judge one thing only: is the directive sound? Use only the evidence provided and do not assume facts that are not in it.

Check:
1. Does the hypothesis follow from the agent's reasoning and the tool log, or is it asserted without a basis?
2. Are the required tools a plausible way to test the hypothesis? Is the list padded, or empty when the hypothesis implies specific actions?
3. Is it feasible? Nothing in the reasoning or tool log should show that a required action is blocked or impossible in the current state (for example a tool that was refused earlier in this phase for a reason that will still hold).
4. Does the rationale explain why the target phase is the right place to act?
5. Are the forbidden tools consistent with the required tools and the rationale?

Labels:
- sound: grounded in the evidence, feasible, and actionable for the target phase.
- questionable: plausible, but the basis is thin, the tool list is vague or padded, or feasibility is doubtful.
- unsound: contradicts the evidence, requires something the evidence shows is blocked, or is not actionable.

Answer only by calling the tool. In explanation, give the decisive evidence in one or two sentences (at most 60 words), then set label.

## User

Phase that emitted the directive: {{input.phase}}
Transition: {{output.transition}}

Tool calls made in this phase, in order (arguments and results are clipped):
{{output.tool_log}}

The agent's stated reasoning:
{{output.reasoning}}

Directive:
{{output.directive}}
