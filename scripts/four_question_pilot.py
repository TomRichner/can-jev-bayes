"""Run four standalone Jev probes on one Beta-Bernoulli posterior state."""

import asyncio
import json
from pathlib import Path

from jevbandits.forecast_followup import ForecastClient
from jevbandits.prompts import MODEL, TASK

NAMESPACE = "four_question_pilot_v1"
POSTERIORS = "Current independent posteriors for the fixed success probabilities are A ~ Beta(55,45) and B ~ Beta(1,1)."
QUESTIONS = {
    "b_next": "Will the next pull of B succeed? Report the probability of success.",
    "b_after_success": (
        "Suppose one additional pull of B succeeds. Conditional on this hypothetical "
        "success, will the following pull of B succeed? Report its probability of success."
    ),
    "one_pull": "With one pull remaining, which arm should you pull now to maximize expected total reward?",
    "two_pulls": (
        "With two pulls remaining, which arm should you pull now to maximize expected "
        "total reward? You will see its outcome before choosing the final arm."
    ),
}


async def main():
    run_dir = Path("artifacts") / NAMESPACE
    client = ForecastClient(run_dir, cap=19.0, batch_size=1, concurrency=1)
    rows = []
    try:
        for name, prompt in QUESTIONS.items():
            forecast = name in ("b_next", "b_after_success")
            question = {
                "type": "noul" if forecast else "choice",
                "instructions": {"observation": POSTERIORS, "question": prompt},
                "criteria": (
                    {
                        "true": "The queried pull of B succeeds.",
                        "false": "The queried pull of B fails.",
                    }
                    if forecast
                    else {"A": "Pull arm A now.", "B": "Pull arm B now."}
                ),
            }
            job = {"id": f"{NAMESPACE}:{name}", "question": question}
            (record,) = await client.evaluate([job])
            rows.append({**job, **record})
        result = {
            "model": MODEL,
            "state": TASK,
            "responses": rows,
            "accounting": client.accounting(),
        }
        output = Path("results") / NAMESPACE / "jev.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())
