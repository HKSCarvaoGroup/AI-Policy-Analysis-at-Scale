"""
Add two new bills to the industrial policy area:
- S. 4236 from 118th Congress, 2nd Session
- H.R. 2385 from 119th Congress, 1st Session
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core import CongressAPI, BillPreprocessor, process_bill, save_results


def main():
    """
    Process and add two bills to the industrial policy area.
    """
    print("=" * 70)
    print("ADDING BILLS TO INDUSTRIAL POLICY AREA")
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
            "number": "S. 4236",
            "congress": 118,
            "type": "s",
            "number_num": 4236,
            "category": "industrial_policy"
        },
        {
            "number": "H.R. 2385",
            "congress": 119,
            "type": "hr",
            "number_num": 2385,
            "category": "industrial_policy"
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
            # Save results to industrial_policy directory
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
                category="industrial_policy"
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
        print(f"  Saved to: results/industrial_policy/")
    
    print("\n" + "=" * 70)
    print("All bills saved to: results/industrial_policy/")
    print("=" * 70)


if __name__ == "__main__":
    main()

