"""
Complete workflow: Extract bill text from PDFs or Congress API,
then preprocess with spaCy.

This script demonstrates both approaches:
1. Extract from local PDF files
2. Fetch from Congress API
3. Preprocess the extracted text
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core import BillPreprocessor, PDFExtractor, CongressAPI
from typing import List, Dict, Optional
import os


def process_pdf_bills(pdf_paths: List[str], 
                      custom_stop_words: Optional[List[str]] = None) -> Dict[str, List[str]]:
    """
    Process bills from PDF files.
    
    Args:
        pdf_paths: List of paths to PDF files
        custom_stop_words: Optional custom stop words
    
    Returns:
        Dictionary mapping filenames to preprocessed token lists
    """
    print("Initializing PDF extractor and preprocessor...")
    extractor = PDFExtractor(backend="pdfplumber")
    preprocessor = BillPreprocessor(custom_stop_words=custom_stop_words)
    
    results = {}
    
    for pdf_path in pdf_paths:
        print(f"\nProcessing: {pdf_path}")
        
        # Extract text from PDF
        try:
            text = extractor.extract_text(pdf_path)
            print(f"  Extracted {len(text)} characters")
            
            # Preprocess the text
            tokens = preprocessor.preprocess(text)
            print(f"  Generated {len(tokens)} tokens")
            
            results[os.path.basename(pdf_path)] = tokens
            
        except Exception as e:
            print(f"  Error processing {pdf_path}: {e}")
            results[os.path.basename(pdf_path)] = []
    
    return results


def process_congress_api_bills(congress: int, 
                               bills: List[Dict[str, any]],
                               custom_stop_words: Optional[List[str]] = None) -> Dict[str, List[str]]:
    """
    Process bills fetched from Congress API.
    
    Args:
        congress: Congress number
        bills: List of bill dictionaries with 'type' and 'number' keys
        custom_stop_words: Optional custom stop words
    
    Returns:
        Dictionary mapping bill identifiers to preprocessed token lists
    """
    print("Initializing Congress API client and preprocessor...")
    
    try:
        api = CongressAPI()
    except ValueError as e:
        print(f"Error: {e}")
        return {}
    
    preprocessor = BillPreprocessor(custom_stop_words=custom_stop_words)
    results = {}
    
    for bill in bills:
        bill_type = bill.get("type")
        bill_number = bill.get("number")
        bill_id = f"{bill_type}{bill_number}"
        
        print(f"\nProcessing: {bill_id}")
        
        # Fetch bill text from API
        try:
            text = api.get_bill_text(congress, bill_type, bill_number)
            
            if text:
                print(f"  Fetched {len(text)} characters")
                
                # Preprocess the text
                tokens = preprocessor.preprocess(text)
                print(f"  Generated {len(tokens)} tokens")
                
                results[bill_id] = tokens
            else:
                print(f"  No text found for {bill_id}")
                results[bill_id] = []
                
        except Exception as e:
            print(f"  Error processing {bill_id}: {e}")
            results[bill_id] = []
    
    return results


def main():
    """
    Example usage showing both PDF and API approaches.
    """
    # Common legal stop words for bills
    legal_stop_words = [
        "section", "subsection", "paragraph", "subparagraph",
        "act", "amendment", "congress", "senate", "house",
        "representative", "senator", "bill", "resolution"
    ]
    
    print("=" * 60)
    print("BILL PREPROCESSING WORKFLOW")
    print("=" * 60)
    
    # Example 1: Process PDFs
    print("\n[OPTION 1] Processing bills from PDF files:")
    print("-" * 60)
    
    # Uncomment and provide actual PDF paths:
    # pdf_files = ["bills/bill1.pdf", "bills/bill2.pdf"]
    # pdf_results = process_pdf_bills(pdf_files, custom_stop_words=legal_stop_words)
    # print(f"\nProcessed {len(pdf_results)} PDF bills")
    
    print("\n(Uncomment PDF paths in code to use this option)")
    
    # Example 2: Process from Congress API
    print("\n[OPTION 2] Processing bills from Congress API:")
    print("-" * 60)
    
    # Uncomment and provide API key:
    # bills_to_fetch = [
    #     {"type": "hr", "number": 1},
    #     {"type": "s", "number": 1}
    # ]
    # api_results = process_congress_api_bills(
    #     congress=118, 
    #     bills=bills_to_fetch,
    #     custom_stop_words=legal_stop_words
    # )
    # print(f"\nProcessed {len(api_results)} bills from API")
    
    print("\n(Set CONGRESS_API_KEY env var and uncomment code to use this option)")
    
    print("\n" + "=" * 60)
    print("Setup complete! Choose your approach:")
    print("  1. PDF files: Use process_pdf_bills()")
    print("  2. Congress API: Use process_congress_api_bills()")
    print("=" * 60)


if __name__ == "__main__":
    main()

