"""Compute-node analysis of Task 2 inputs and frozen predictions."""
import argparse
from cluster_pipeline import job_storage
from task2_gap_inputs import evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("evidence", "report"))
    parser.add_argument("--workers", type=int, default=40)
    parser.add_argument("--inputs", type=int)
    parser.add_argument("--test", type=int)
    parser.add_argument("--val", type=int)
    args = parser.parse_args()
    if args.action == "report" and not all((args.inputs, args.test, args.val)):
        parser.error("report requires --inputs, --test and --val job IDs")
    if args.workers < 1:
        parser.error("--workers must be positive")
    with job_storage() as (workspace, scratch):
        if args.action == "evidence":
            evidence(workspace, scratch, args.workers)
        else:
            from task2_gap_metrics import report
            annotated = report(workspace, args.inputs, args.test, args.val)
            from task2_gap_libraries import library_report
            library_report(workspace, scratch, args.workers, annotated)


if __name__ == "__main__":
    main()
