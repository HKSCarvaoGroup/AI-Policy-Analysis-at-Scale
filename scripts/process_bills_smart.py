"""
Complete workflow using smart bill fetcher (API first, PDF fallback).

This is the recommended approach for processing bills.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core import BillFetcher, BillPreprocessor
from typing import List, Dict, Optional


def process_bills_smart(bill_specs: List[Dict],
                       custom_stop_words: Optional[List[str]] = None,
                       **preprocess_kwargs) -> Dict[str, List[str]]:
    """
    Process bills using smart fetcher (API first, PDF fallback).
    
    Args:
        bill_specs: List of bill specifications. Each dict should contain:
            - Either: "pdf_path" (str) for local PDFs
            - Or: "congress" (int), "bill_type" (str), "bill_number" (int) for API
            - Or both (will try API first, then PDF)
        custom_stop_words: Optional custom stop words for preprocessing
        **preprocess_kwargs: Additional preprocessing options
    
    Returns:
        Dictionary mapping bill IDs to preprocessed token lists
    """
    print("=" * 70)
    print("SMART BILL PROCESSING (API First, PDF Fallback)")
    print("=" * 70)
    
    # Initialize components
    print("\nInitializing components...")
    fetcher = BillFetcher(prefer_api=True)
    preprocessor = BillPreprocessor(custom_stop_words=custom_stop_words)
    
    results = {}
    
    # Process each bill
    for i, spec in enumerate(bill_specs, 1):
        print(f"\n{'='*70}")
        print(f"Processing Bill {i}/{len(bill_specs)}")
        print(f"{'='*70}")
        
        # Determine bill ID
        if "pdf_path" in spec:
            bill_id = spec["pdf_path"].split("/")[-1].replace(".pdf", "")
        elif "bill_type" in spec and "bill_number" in spec:
            bill_id = f"{spec['bill_type']}{spec['bill_number']}"
        else:
            bill_id = f"bill_{i}"
        
        # Fetch and preprocess
        tokens = fetcher.fetch_and_preprocess(
            preprocessor=preprocessor,
            pdf_path=spec.get("pdf_path"),
            congress=spec.get("congress"),
            bill_type=spec.get("bill_type"),
            bill_number=spec.get("bill_number"),
            **preprocess_kwargs
        )
        
        if tokens:
            results[bill_id] = tokens
            print(f"✓ Successfully processed {bill_id}: {len(tokens)} tokens")
        else:
            results[bill_id] = []
            print(f"✗ Failed to process {bill_id}")
    
    print(f"\n{'='*70}")
    print(f"Processing complete: {len([r for r in results.values() if r])}/{len(results)} successful")
    print(f"{'='*70}")
    
    return results


def main():
    """Example usage."""
    # Common legal stop words
    legal_stop_words = [
        "section", "subsection", "paragraph", "subparagraph",
        "act", "amendment", "congress", "senate", "house",
        "representative", "senator", "bill", "resolution"
    ]
    
    # Example bill specifications
    # You can mix API and PDF sources - it will try API first for each
    
    example_bills = [
        # Example 1: Try API first (will fallback to PDF if API fails)
        {
            "congress": 118,
            "bill_type": "hr",
            "bill_number": 1,
            "pdf_path": "bills/hr1.pdf"  # Fallback option
        },
        # Example 2: API only
        {
            "congress": 118,
            "bill_type": "s",
            "bill_number": 1
        },
        # Example 3: PDF only
        {
            "pdf_path": "bills/local_bill.pdf"
        }
    ]
    
    print("Example bill processing workflow")
    print("\nTo use, uncomment the code below and provide your bill specs:")
    print("\n" + "-" * 70)
    
    # Uncomment to run:
    # results = process_bills_smart(
    #     bill_specs=example_bills,
    #     custom_stop_words=legal_stop_words,
    #     remove_stop_words=True,
    #     lemmatize=True
    # )
    # 
    # # Print summary
    # for bill_id, tokens in results.items():
    #     print(f"\n{bill_id}: {len(tokens)} tokens")
    #     if tokens:
    #         print(f"  Sample tokens: {tokens[:10]}")
    
    print("\n" + "-" * 70)
    print("Setup Instructions:")
    print("  1. For API: Set CONGRESS_API_KEY environment variable")
    print("     export CONGRESS_API_KEY='your-key'")
    print("  2. For PDFs: Place PDF files in a directory")
    print("  3. Update bill_specs with your actual bills")
    print("  4. Uncomment the processing code above")
    print("-" * 70)


if __name__ == "__main__":
    main()

