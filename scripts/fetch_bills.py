"""
Fetch bill text from the Congress API or a local PDF file, preprocess it,
and save the results to the bills directory.

Usage examples:

    # Fetch a single bill from the Congress API
    python scripts/fetch_bills.py --congress 118 --bill-type hr --bill-number 1 \
        --policy-area safety_security

    # Extract text from a local PDF
    python scripts/fetch_bills.py --pdf path/to/bill.pdf --name "My Bill" \
        --policy-area antitrust

    # Fetch a bill and save to a custom output directory
    python scripts/fetch_bills.py --congress 118 --bill-type s --bill-number 2 \
        --policy-area national_security --output-dir my_bills
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.bill_processor import process_bill, save_results
from src.core.congress_api import CongressAPI
from src.core.preprocess_bills import BillPreprocessor
from src.core.pdf_extractor import PDFExtractor


POLICY_AREAS = [
    "antitrust",
    "civil_human_rights",
    "industrial_policy",
    "national_security",
    "safety_security",
]


def fetch_from_api(args):
    """Fetch and process a bill from the Congress API."""
    api = CongressAPI()
    preprocessor = BillPreprocessor()

    bill_label = f"{args.bill_type}{args.bill_number}"
    result = process_bill(
        api=api,
        preprocessor=preprocessor,
        bill_number=bill_label,
        congress=args.congress,
        bill_type=args.bill_type,
        bill_number_num=args.bill_number,
        category=args.policy_area,
    )

    if result is None:
        print(f"Failed to fetch or process {bill_label}")
        return

    save_results(
        bill_number=result["bill_number"],
        congress=result["congress"],
        bill_type=result["bill_type"],
        bill_number_num=result["bill_number_num"],
        title=result["title"],
        bill_text=result["bill_text"],
        tokens=result["tokens"],
        phrases=result["phrases"],
        token_counts=result["token_counts"],
        metadata=result["metadata"],
        category=args.policy_area,
        output_dir=args.output_dir,
    )


def fetch_from_pdf(args):
    """Extract text from a local PDF, preprocess, and save results."""
    extractor = PDFExtractor(backend="pdfplumber")
    preprocessor = BillPreprocessor()

    print(f"Extracting text from {args.pdf} ...")
    text = extractor.extract_text(args.pdf)
    if not text or not text.strip():
        print("PDF extraction returned empty text.")
        return

    print(f"Extracted {len(text):,} characters. Preprocessing ...")
    tokens = preprocessor.preprocess(text)
    phrases = preprocessor.get_phrases(text, min_count=2, max_length=3)

    from collections import Counter
    token_counts = Counter(tokens)

    name = args.name or Path(args.pdf).stem
    save_results(
        bill_number=name,
        congress=0,
        bill_type="pdf",
        bill_number_num=0,
        title=name,
        bill_text=text,
        tokens=tokens,
        phrases=phrases,
        token_counts=token_counts,
        category=args.policy_area,
        output_dir=args.output_dir,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Fetch bill text from the Congress API or a local PDF, preprocess, and save."
    )

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pdf", type=str, help="Path to a local PDF file")
    source.add_argument(
        "--congress", type=int, help="Congress number (e.g. 118). Requires --bill-type and --bill-number."
    )

    parser.add_argument("--bill-type", type=str, help="Bill type (e.g. hr, s, hjres)")
    parser.add_argument("--bill-number", type=int, help="Bill number (e.g. 1)")
    parser.add_argument("--name", type=str, help="Human-readable bill name (used for PDF source)")
    parser.add_argument(
        "--policy-area",
        type=str,
        required=True,
        choices=POLICY_AREAS,
        help="Policy area subdirectory",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="bills",
        help="Base output directory (default: bills/)",
    )

    args = parser.parse_args()

    if args.congress is not None:
        if args.bill_type is None or args.bill_number is None:
            parser.error("--congress requires --bill-type and --bill-number")
        fetch_from_api(args)
    else:
        fetch_from_pdf(args)


if __name__ == "__main__":
    main()
