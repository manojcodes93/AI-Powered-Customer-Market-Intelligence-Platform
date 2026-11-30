import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.integration import application_coverage_summary, validate_suite
from src.data.synthetic import SyntheticScenario, generate_dataset_suite


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate and validate MarketMind synthetic datasets")
    parser.add_argument("--output-dir", default="data/integration")
    parser.add_argument("--artifact-dir", default="artifacts/integration_validation")
    parser.add_argument("--rows", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--skip-execution", action="store_true")
    parser.add_argument("--coverage", action="store_true")
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    if arguments.coverage:
        print(application_coverage_summary().to_string(index=False))
        return
    datasets = generate_dataset_suite(
        arguments.output_dir,
        rows=arguments.rows,
        seed=arguments.seed,
    )
    print(f"Generated {len(datasets)} datasets in {arguments.output_dir}")
    reports = validate_suite(
        [dataset.path for dataset in datasets],
        root=arguments.artifact_dir,
        execute_applications=not arguments.skip_execution,
    )
    issues = sum(len(report.issues) for report in reports)
    print(f"Validated {len(reports)} datasets with {issues} issue(s)")
    for report in reports:
        if report.issues:
            print(f"{report.dataset_path}: {report.issues}")


if __name__ == "__main__":
    main()
