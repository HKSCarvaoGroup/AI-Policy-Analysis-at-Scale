"""
Add two new bills to the public interest policy area:
- H.R. 6881 from 118th Congress, 1st Session
- S. 2164 from 119th Congress, 1st Session
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core import CongressAPI, BillPreprocessor, process_bill, save_results


def main():
    """
    Process and add two bills to the public interest policy area.
    """
    print("=" * 70)
    print("ADDING BILLS TO PUBLIC INTEREST POLICY AREA")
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
        {
            "number": "H.R. 6881",
            "congress": 118,
            "type": "hr",
            "number_num": 6881,
            "category": "public_interest"
        },
        {
            "number": "S. 2164",
            "congress": 119,
            "type": "s",
            "number_num": 2164,
            "category": "public_interest"
        },
    ]
    
    results = []
    
    for bill in bills:
        print(f"\n{'='*70}")
        print(f"Processing: {bill['number']} ({bill['congress']}th Congress)")
        print(f"{'='*70}")
        
        result = process_bill(
            api=api,
            preprocessor=preprocessor,
            bill_number=bill["number"],
            congress=bill["congress"],
            bill_type=bill["type"],
            bill_number_num=bill["number_num"],
            category=bill["category"]
        )
        
        if result:
            # Save results to public_interest directory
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
                metadata=result.get("metadata"),
                category="public_interest"
            )
            results.append(result)
        else:
            print(f"  ✗ Failed to process {bill['number']}")
    
    # Summary
    print("\n" + "=" * 70)
    print("PROCESSING SUMMARY")
    print("=" * 70)
    print(f"\nSuccessfully processed: {len(results)}/{len(bills)} bills")
    
    for result in results:
        print(f"\n{result['bill_number']} ({result['congress']}th Congress):")
        print(f"  Title: {result['title'][:80]}...")
        print(f"  Tokens: {len(result['tokens']):,}")
        print(f"  Unique tokens: {len(set(result['tokens'])):,}")
        print(f"  Phrases: {len(result['phrases']):,}")
        print(f"  Saved to: results/public_interest/")
    
    print("\n" + "=" * 70)
    print("All bills saved to: results/public_interest/")
    print("=" * 70)


if __name__ == "__main__":
    main()

