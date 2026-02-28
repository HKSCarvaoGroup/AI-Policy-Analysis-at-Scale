"""
Run TF-IDF analysis on preprocessed bills.

Expects bill token files in <bills-dir>/<policy_area>/*_tokens.txt,
as produced by scripts/fetch_bills.py or the existing bills/ directory.

Usage examples:

    # Analyze a single policy area
    python scripts/run_tfidf.py --policy-area antitrust

    # Analyze all policy areas at once
    python scripts/run_tfidf.py --all

    # Use custom input / output directories
    python scripts/run_tfidf.py --all --bills-dir my_bills --output-dir my_results
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.analysis.tfidf_analysis import TFIDFAnalyzer


POLICY_AREAS = [
    "antitrust",
    "civil_human_rights",
    "industrial_policy",
    "national_security",
    "safety_security",
]


def run(policy_areas, bills_dir, output_dir):
    analyzer = TFIDFAnalyzer(max_features=1000, min_df=2, max_df=0.95)
    all_results = {}

    for area in policy_areas:
        try:
            results = analyzer.analyze_policy_area(
                policy_area=area,
                results_dir=bills_dir,
                output_dir=output_dir,
            )
            if results:
                all_results[area] = results
        except Exception as e:
            print(f"\n[ERROR] Error analyzing {area}: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 70)
    print("ANALYSIS SUMMARY")
    print("=" * 70)
    for area, results in all_results.items():
        print(f"\n{area.upper()}:")
        print(f"  Documents: {results['num_documents']}")
        print(f"  Vocabulary Size: {results['vocabulary_size']}")
        print(f"  Average Similarity: {results['average_similarity']:.4f}")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Run TF-IDF analysis on preprocessed bill tokens."
    )

    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--policy-area",
        type=str,
        choices=POLICY_AREAS,
        help="Single policy area to analyze",
    )
    target.add_argument(
        "--all",
        action="store_true",
        help="Run analysis on all policy areas",
    )

    parser.add_argument(
        "--bills-dir",
        type=str,
        default="bills",
        help="Directory containing policy-area subdirectories with *_tokens.txt files (default: bills/)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="tfidf_results",
        help="Directory to save TF-IDF results (default: tfidf_results/)",
    )

    args = parser.parse_args()

    areas = POLICY_AREAS if args.all else [args.policy_area]
    run(areas, args.bills_dir, args.output_dir)


if __name__ == "__main__":
    main()
