"""Score the paired horizon trials offline, keeping each matched pair intact."""

import csv
import hashlib
import json
from fractions import Fraction

import numpy as np
from paired_horizon_trials import ARMS, NAME, OUT, predictions, values

from jevbandits.baselines import exact_q


def score(row, responses):
    prefix = f"{NAME}:{row['pair']}:{row['condition']}:"
    state = row["state"]
    exact = predictions(state)
    q = values(exact)
    dp = exact_q(tuple(a - 1 for a, b in state), tuple(b - 1 for a, b in state), 2)
    np.testing.assert_allclose([float(x) for x in q], dp, atol=1e-14, rtol=0)
    lower = int(exact[1][0] < exact[0][0])
    best = int(q[1] > q[0])
    assert (lower == best) == (row["condition"] == "reversal")
    pred = [
        [
            Fraction(str(responses[prefix + arm + "_" + branch]["raw_answer"]["noul"]))
            for branch in ("now", "success", "failure")
        ]
        for arm in ARMS
    ]
    implied_q = values(pred)
    implied = -1 if implied_q[1] == implied_q[0] else int(implied_q[1] > implied_q[0])
    one, two = [responses[prefix + key] for key in ("one_pull", "two_pulls")]
    direct = two["action"]
    assert ARMS[direct] == two["raw_answer"]["choice"]
    p, win, lose = pred[lower]
    e, ew, el = exact[lower]
    return {
        "pair": row["pair"],
        "condition": row["condition"],
        "lower_mean_arm": ARMS[lower],
        "one_pull_choice": ARMS[one["action"]],
        "two_pull_choice": ARMS[direct],
        "one_correct": int(one["action"] != lower),
        "two_correct": int(direct == best),
        "implied": "tie" if implied == -1 else ARMS[implied],
        "implied_correct": int(implied == best),
        "direct_loss": float(max(q) - q[direct]),
        "optimal_margin": float(abs(q[0] - q[1])),
        "two_lower": int(direct == lower),
        "one_lower_weight": one["probabilities"][lower],
        "two_lower_weight": two["probabilities"][lower],
        "forecast_success_update": float(win - p),
        "exact_success_update": float(ew - e),
        "forecast_failure_update": float(lose - p),
        "exact_failure_update": float(el - e),
        "q_a": float(q[0]),
        "q_b": float(q[1]),
        "implied_q_a": float(implied_q[0]),
        "implied_q_b": float(implied_q[1]),
    }


def main():
    with (OUT / "manifest.json").open() as f:
        manifest = json.load(f)
    with (OUT / "responses.json").open() as f:
        data = json.load(f)
    responses = data["responses"]
    assert len(responses) == len(manifest["jobs"]) == 800
    for job in manifest["jobs"]:
        digest = hashlib.sha256(
            json.dumps(job["question"], sort_keys=True).encode()
        ).hexdigest()
        assert digest == responses[job["id"]]["question_sha256"]
    rows = [score(r, responses) for r in manifest["fixtures"]]
    with (OUT / "state_scores.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    groups = {
        c: sorted([r for r in rows if r["condition"] == c], key=lambda r: r["pair"])
        for c in ("reversal", "control")
    }
    summary = {}
    for c, group in groups.items():
        summary[c] = {
            k: float(np.mean([r[k] for r in group]))
            for k in (
                "one_correct",
                "two_correct",
                "implied_correct",
                "direct_loss",
                "two_lower",
                "one_lower_weight",
                "two_lower_weight",
                "forecast_success_update",
                "exact_success_update",
                "forecast_failure_update",
                "exact_failure_update",
            )
        }
        summary[c]["implied_ties"] = sum(r["implied"] == "tie" for r in group)
        summary[c]["direct_wrong_implied_correct"] = sum(
            r["implied_correct"] and not r["two_correct"] for r in group
        )
    rev, ctl = groups.values()
    assert [r["pair"] for r in rev] == [r["pair"] for r in ctl] == list(range(50))
    diff = np.array(
        [r["two_lower"] - c["two_lower"] for r, c in zip(rev, ctl, strict=True)]
    )
    bootstrap = np.random.default_rng(126).choice(diff, (20000, len(diff))).mean(axis=1)
    summary["paired_exploration_rate_difference"] = {
        "estimate": float(diff.mean()),
        "bootstrap_95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        "both_actions_correct": sum(
            r["two_correct"] * c["two_correct"] for r, c in zip(rev, ctl, strict=True)
        ),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
