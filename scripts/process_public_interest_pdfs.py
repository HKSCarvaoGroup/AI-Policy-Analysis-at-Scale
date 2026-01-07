"""
Process all PDF files in the root directory for public interest policy area.
"""

from process_pdf_bills import process_pdf_bill
from pathlib import Path
import os

def main():
    print("=" * 70)
    print("PROCESSING PUBLIC INTEREST POLICY PDFs")
    print("=" * 70)
    
    # Get the root directory
    root_dir = Path(__file__).parent
    
    # Find all PDF files in the root directory
    pdf_files = list(root_dir.glob("*.pdf"))
    
    # Filter out the industrial policy PDFs we already processed
    # (We'll process all PDFs, but you can filter if needed)
    
    if not pdf_files:
        print("\nNo PDF files found in the root directory.")
        return
    
    print(f"\nFound {len(pdf_files)} PDF file(s) to process:")
    for pdf_file in pdf_files:
        print(f"  - {pdf_file.name}")
    
    print("\n" + "=" * 70)
    print("NOTE: Processing all PDFs. If some were already processed,")
    print("they will be reprocessed and saved to public_interest category.")
    print("=" * 70)
    
    results = []
    
    # Process each PDF
    for i, pdf_file in enumerate(pdf_files, 1):
        print(f"\n[{i}/{len(pdf_files)}] Processing: {pdf_file.name}")
        
        result = process_pdf_bill(
            pdf_path=str(pdf_file),
            category="public_interest"
        )
        
        if result:
            results.append(result)
    
    # Summary
    print("\n" + "=" * 70)
    print("PROCESSING SUMMARY")
    print("=" * 70)
    print(f"\nSuccessfully processed: {len(results)}/{len(pdf_files)} PDFs")
    
    for result in results:
        print(f"\n  {result['bill_number']}:")
        print(f"    - Tokens: {len(result['tokens']):,}")
        print(f"    - Phrases: {len(result['phrases']):,}")
        print(f"    - Unique tokens: {len(set(result['tokens'])):,}")
    
    print("\n" + "=" * 70)
    print("Processing complete!")
    print(f"All files saved to: results/public_interest/")
    print("=" * 70)


if __name__ == "__main__":
    main()

