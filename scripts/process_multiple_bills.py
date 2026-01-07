"""
Process multiple bills: H.R. 3825, S. 2710, and H.R. 3826
"""

import sys
from pathlib import Path

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core import CongressAPI, BillPreprocessor, process_bill, save_results
import json
from collections import Counter
from datetime import datetime
import os

def main():
    """
    Process multiple bills from Congress API.
    """
    print("=" * 70)
    print("PROCESSING MULTIPLE BILLS")
    print("=" * 70)
    
    # Initialize API and preprocessor
    try:
        api = CongressAPI()
    except ValueError as e:
        print(f"Error: {e}")
        print("Please set CONGRESS_API_KEY environment variable")
        return
    
    preprocessor = BillPreprocessor()
    
    # Bills to process
    bills = [
        {"number": "H.R. 3825", "congress": 118, "type": "hr", "number_num": 3825},
        {"number": "S. 2710", "congress": 118, "type": "s", "number_num": 2710},
        {"number": "H.R. 3826", "congress": 118, "type": "hr", "number_num": 3826},
    ]
    
    results = []
    
    for bill in bills:
        result = process_bill(
            api=api,
            preprocessor=preprocessor,
            bill_number=bill["number"],
            congress=bill["congress"],
            bill_type=bill["type"],
            bill_number_num=bill["number_num"]
        )
        
        if result:
            # Save results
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
                metadata=result.get("metadata")
            )
            results.append(result)
    
    # Summary
    print("\n" + "=" * 70)
    print("PROCESSING SUMMARY")
    print("=" * 70)
    print(f"\nSuccessfully processed: {len(results)}/{len(bills)} bills")
    
    for result in results:
        print(f"\n{result['bill_number']}:")
        print(f"  Tokens: {len(result['tokens']):,}")
        print(f"  Unique tokens: {len(set(result['tokens'])):,}")
        print(f"  Phrases: {len(result['phrases']):,}")


if __name__ == "__main__":
    main()
