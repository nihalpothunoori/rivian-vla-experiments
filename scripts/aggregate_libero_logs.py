"""Sum the TASK_RESULT lines of a sharded LIBERO eval (scripts/run_parallel_libero_eval.sh).

  .venv/bin/python scripts/aggregate_libero_logs.py outputs/libero_evals/int8

Prints the total rate and the per-task solved histogram (2/2, 1/2, 0/2 at 2 trials) -- past
results were bimodal, so the histogram says more than the mean. Writes summary.json.
"""

import collections
import json
import pathlib
import sys


def main(out_dir: str) -> None:
    out = pathlib.Path(out_dir)
    tasks: dict[int, dict] = {}
    for log in sorted(out.glob("client_*.log")):
        for line in log.read_text(errors="replace").splitlines():
            if "TASK_RESULT " in line:
                r = json.loads(line.split("TASK_RESULT ", 1)[1])
                tasks[r["task_id"]] = r
    succ = sum(r["successes"] for r in tasks.values())
    eps = sum(r["episodes"] for r in tasks.values())
    hist = collections.Counter(f'{r["successes"]}/{r["episodes"]}' for r in tasks.values())
    summary = {
        "n_tasks": len(tasks),
        "successes": succ,
        "episodes": eps,
        "success_rate": succ / eps if eps else float("nan"),
        "per_task_histogram": dict(sorted(hist.items(), reverse=True)),
        "tasks": [tasks[k] for k in sorted(tasks)],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{out.name}: {succ}/{eps} = {summary['success_rate']:.1%} over {len(tasks)} tasks")
    print("per-task:", summary["per_task_histogram"])


if __name__ == "__main__":
    main(sys.argv[1])
