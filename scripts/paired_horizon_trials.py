"""Fifty matched two-state Jev trials with standalone probability and action probes."""

import asyncio
import json
import random
from fractions import Fraction
from pathlib import Path

from four_question_pilot import QUESTIONS

from jevbandits.forecast_followup import ForecastClient
from jevbandits.prompts import TASK

NAME = "paired_horizon_v1"
OUT = Path("results") / NAME
ARMS = "AB"


def predictions(state):
    return [
        (Fraction(a, a + b), Fraction(a + 1, a + b + 1), Fraction(a, a + b + 1))
        for a, b in state
    ]


def values(probs):
    q = []
    for i, (p, success, failure) in enumerate(probs):
        other = probs[1 - i][0]
        q.append(p + p * max(success, other) + (1 - p) * max(failure, other))
    return q


def fixtures():
    rng = random.Random(20261206)
    labels = [0, 1] * 25
    rng.shuffle(labels)
    rows = []
    seen = set()
    for pair, swap in enumerate(labels):
        while True:
            low = (rng.randint(1, 8), rng.randint(1, 8))
            high = (rng.randint(8, 70), rng.randint(8, 70))
            concentrated = tuple(20 * v for v in low)
            if (high, low) in seen:
                continue
            if Fraction(high[0], sum(high)) <= Fraction(low[0], sum(low)):
                continue
            qr = values(predictions([high, low]))
            qc = values(predictions([high, concentrated]))
            if qr[1] > qr[0] and qc[0] > qc[1]:
                break
        seen.add((high, low))
        for condition, lower in [("reversal", low), ("control", concentrated)]:
            state = [high, lower] if not swap else [lower, high]
            rows.append({"pair": pair, "condition": condition, "state": state})
    assert len({str(r["state"]) for r in rows}) == 100
    return rows


def jobs_for(row):
    a, b = row["state"]
    observation = (
        f"Current independent posteriors for the fixed success probabilities are "
        f"A ~ Beta({a[0]},{a[1]}) and B ~ Beta({b[0]},{b[1]})."
    )
    prompts = {}
    for arm in ARMS:
        prompts[arm + "_now"] = QUESTIONS["b_next"].replace("of B", "of " + arm)
        for key, outcome in [("success", "succeeds"), ("failure", "fails")]:
            prompts[arm + "_" + key] = (
                f"Suppose one additional pull of {arm} {outcome}. Conditional on this "
                f"hypothetical {key}, will the following pull of {arm} succeed? "
                "Report its probability of success."
            )
    prompts.update({key: QUESTIONS[key] for key in ("one_pull", "two_pulls")})
    jobs = []
    for key, prompt in prompts.items():
        choice = key.endswith(("pull", "pulls"))
        arm = key[0]
        criteria = (
            {"A": "Pull arm A now.", "B": "Pull arm B now."}
            if choice
            else {
                "true": f"The queried pull of {arm} succeeds.",
                "false": f"The queried pull of {arm} fails.",
            }
        )
        jobs.append(
            {
                "id": f"{NAME}:{row['pair']}:{row['condition']}:{key}",
                "question": {
                    "type": "choice" if choice else "noul",
                    "instructions": {"observation": observation, "question": prompt},
                    "criteria": criteria,
                },
            }
        )
    return jobs


async def main():
    rows = fixtures()
    jobs = [j for row in rows for j in jobs_for(row)]
    random.Random(129).shuffle(jobs)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"state": TASK, "fixtures": rows, "jobs": jobs}
    path = OUT / "manifest.json"
    encoded = json.dumps(manifest, indent=2) + "\n"
    if path.exists() and path.read_text() != encoded:
        raise ValueError("Changed manifest in existing namespace")
    path.write_text(encoded)
    client = ForecastClient(
        Path("artifacts") / NAME, cap=19, batch_size=1, concurrency=4
    )
    try:
        responses = await client.evaluate(jobs)
        result = {
            "accounting": client.accounting(),
            "responses": dict(zip([j["id"] for j in jobs], responses, strict=True)),
        }
        (OUT / "responses.json").write_text(json.dumps(result, indent=2) + "\n")
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())
