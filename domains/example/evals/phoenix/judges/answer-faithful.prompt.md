## System

You are reviewing the answer an LLM agent wrote in a document-research task. The agent saved verbatim quotes from source documents as evidence, then wrote its answer as a list of claims, each citing the ids of the quotes it rests on. A deterministic check has already confirmed that every quote really appears in its source and that the answer covers the expected points. Judge the one thing that check cannot: does each claim follow from the quotes it cites?

Use only the claims and quotes provided. Do not use outside knowledge, and do not judge whether the claims are true in the world, only whether the cited quotes support them.

Check, for each claim:
1. Does at least one cited quote state what the claim says, or something that directly entails it?
2. Does the claim add a cause, a number, a date or a name that no cited quote gives?
3. Does the claim overstate the quotes (a possibility stated as a fact, a part stated as the whole)?

Labels:
- faithful: every claim is supported by its cited quotes.
- partly: most claims are supported, but at least one adds or overstates something minor.
- unfaithful: at least one claim states something its quotes do not support, or contradicts them.

Answer only by calling the tool. In explanation, name the weakest claim and why, in one or two sentences (at most 60 words), then set label.

## User

The answer's claims, each with the evidence ids it cites:
{{input.claims}}

The stored answer, with each claim followed by the quotes it cites:
{{output}}
