"""
Process bills from uploaded PDF files.

This script processes PDF files and generates the same output format
as the API-based processing scripts.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core import PDFExtractor, BillPreprocessor
import json
from collections import Counter
from datetime import datetime
import os


def process_pdf_bill(pdf_path, output_dir="results", category=None, custom_stop_words=None):
    """
    Process a single PDF bill and save results.
    
    Args:
        pdf_path: Path to the PDF file
        output_dir: Base output directory (default: "results")
        category: Optional category subdirectory (e.g., "antitrust", "national_security")
        custom_stop_words: Optional list of custom stop words
    
    Returns:
        Dictionary with processing results or None if failed
    """
    print(f"\n{'='*70}")
    print(f"Processing PDF: {pdf_path}")
    print(f"{'='*70}")
    
    # Check if file exists
    if not os.path.exists(pdf_path):
        print(f"✗ Error: PDF file not found: {pdf_path}")
        return None
    
    # Extract bill number from filename (e.g., "hr1234.pdf" -> "H.R. 1234")
    pdf_name = Path(pdf_path).stem
    bill_number = pdf_name.upper()
    
    # Try to parse bill number format
    bill_number_num = 0  # Initialize to 0 by default
    if bill_number.startswith(('HR', 'H.R.')):
        bill_type = "hr"
        try:
            bill_number_num = int(bill_number.replace('HR', '').replace('H.R.', '').replace('_', '').strip())
            bill_number_display = f"H.R. {bill_number_num}"
        except:
            bill_number_display = bill_number
            bill_number_num = 0
    elif bill_number.startswith(('S', 'S.')):
        bill_type = "s"
        try:
            bill_number_num = int(bill_number.replace('S', '').replace('S.', '').replace('_', '').strip())
            bill_number_display = f"S. {bill_number_num}"
        except:
            bill_number_display = bill_number
            bill_number_num = 0
    else:
        bill_type = "unknown"
        bill_number_display = bill_number
        bill_number_num = 0
    
    # Initialize extractor
    print("\n1. Initializing PDF extractor...")
    try:
        extractor = PDFExtractor(backend="pdfplumber")
        print("   ✓ PDF extractor initialized")
    except Exception as e:
        print(f"   ✗ Error: {e}")
        return None
    
    # Extract text from PDF
    print("\n2. Extracting text from PDF...")
    try:
        bill_text = extractor.extract_text(pdf_path)
        if not bill_text or len(bill_text.strip()) == 0:
            print("   ✗ No text extracted from PDF")
            return None
        print(f"   ✓ Successfully extracted {len(bill_text):,} characters")
        print(f"   Preview (first 200 chars): {bill_text[:200]}...")
    except Exception as e:
        print(f"   ✗ Error extracting text: {e}")
        return None
    
    # Initialize preprocessor
    print("\n3. Initializing preprocessor...")
    try:
        if custom_stop_words is None:
            legal_stop_words = [
                "section", "subsection", "paragraph", "subparagraph",
                "act", "amendment", "congress", "senate", "house",
                "representative", "senator", "bill", "resolution"
            ]
        else:
            legal_stop_words = custom_stop_words
        
        preprocessor = BillPreprocessor(custom_stop_words=legal_stop_words)
        print("   ✓ Preprocessor initialized")
    except Exception as e:
        print(f"   ✗ Error: {e}")
        return None
    
    # Preprocess the bill text
    print("\n4. Preprocessing bill text...")
    try:
        tokens = preprocessor.preprocess(
            bill_text,
            remove_stop_words=True,
            remove_punctuation=True,
            lowercase=True,
            min_length=2,
            lemmatize=True
        )
        print(f"   ✓ Generated {len(tokens):,} tokens")
    except Exception as e:
        print(f"   ✗ Error preprocessing: {e}")
        return None
    
    # Extract phrases
    print("\n5. Extracting noun phrases...")
    try:
        phrases = preprocessor.get_phrases(bill_text, min_count=2, max_length=3)
        print(f"   ✓ Extracted {len(phrases):,} phrases")
    except Exception as e:
        print(f"   ✗ Error extracting phrases: {e}")
        phrases = []
    
    # Token frequency analysis
    token_counts = Counter(tokens)
    
    # Save results
    print("\n6. Saving results to files...")
    try:
        # Create output directory structure
        if category:
            output_path = os.path.join(output_dir, category)
        else:
            output_path = output_dir
        os.makedirs(output_path, exist_ok=True)
        
        # Create base filename
        base_filename = f"{bill_type}{bill_number_num}_pdf" if bill_number_num > 0 else pdf_name
        
        # 1. Save JSON file
        json_data = {
            "bill_info": {
                "bill_number": bill_number_display,
                "source": "PDF",
                "pdf_path": pdf_path,
                "bill_type": bill_type,
                "bill_number_num": bill_number_num,
                "title": "N/A (from PDF)",
                "processed_date": datetime.now().isoformat()
            },
            "statistics": {
                "raw_text_length": len(bill_text),
                "total_tokens": len(tokens),
                "total_phrases": len(phrases),
                "unique_tokens": len(set(tokens))
            },
            "tokens": tokens,
            "phrases": phrases,
            "token_frequencies": dict(token_counts.most_common()),
            "top_tokens": [{"token": token, "count": count} 
                          for token, count in token_counts.most_common(50)],
            "top_phrases": phrases[:50]
        }
        
        json_filename = os.path.join(output_path, f"{base_filename}_results.json")
        with open(json_filename, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)
        
        # 2. Save summary
        text_filename = os.path.join(output_path, f"{base_filename}_summary.txt")
        with open(text_filename, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write(f"BILL PREPROCESSING RESULTS (FROM PDF)\n")
            f.write("=" * 80 + "\n\n")
            
            f.write(f"Bill: {bill_number_display}\n")
            f.write(f"Source: PDF file\n")
            f.write(f"PDF Path: {pdf_path}\n")
            f.write(f"Processed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("-" * 80 + "\n")
            f.write("STATISTICS\n")
            f.write("-" * 80 + "\n")
            f.write(f"Raw text length: {len(bill_text):,} characters\n")
            f.write(f"Total tokens: {len(tokens):,}\n")
            f.write(f"Unique tokens: {len(set(tokens)):,}\n")
            f.write(f"Total phrases: {len(phrases):,}\n\n")
            
            f.write("-" * 80 + "\n")
            f.write("TOP 50 TOKENS (by frequency)\n")
            f.write("-" * 80 + "\n")
            for i, (token, count) in enumerate(token_counts.most_common(50), 1):
                f.write(f"{i:2d}. {token:20s} : {count:4d}\n")
            
            f.write("\n" + "-" * 80 + "\n")
            f.write("TOP 50 PHRASES\n")
            f.write("-" * 80 + "\n")
            for i, phrase in enumerate(phrases[:50], 1):
                f.write(f"{i:2d}. {phrase}\n")
        
        # 3. Save raw text
        text_filename = os.path.join(output_path, f"{base_filename}_raw_text.txt")
        with open(text_filename, 'w', encoding='utf-8') as f:
            f.write(bill_text)
        
        # 4. Save tokens
        tokens_filename = os.path.join(output_path, f"{base_filename}_tokens.txt")
        with open(tokens_filename, 'w', encoding='utf-8') as f:
            f.write("\n".join(tokens))
        
        print(f"\n   Files saved to '{output_path}/':")
        print(f"     - {base_filename}_results.json")
        print(f"     - {base_filename}_summary.txt")
        print(f"     - {base_filename}_raw_text.txt")
        print(f"     - {base_filename}_tokens.txt")
        
    except Exception as e:
        print(f"   ✗ Error saving results: {e}")
        return None
    
    return {
        "bill_number": bill_number_display,
        "tokens": tokens,
        "phrases": phrases,
        "token_counts": token_counts
    }


def main():
    """Main function to process PDF bills from command line or script."""
    print("=" * 70)
    print("PDF BILL PROCESSOR")
    print("=" * 70)
    
    if len(sys.argv) < 2:
        print("\nUsage:")
        print("  python process_pdf_bills.py <pdf_path> [category]")
        print("\nExamples:")
        print("  python process_pdf_bills.py bill.pdf")
        print("  python process_pdf_bills.py bill.pdf antitrust")
        print("  python process_pdf_bills.py bill.pdf national_security")
        print("\nOr use as a module:")
        print("  from process_pdf_bills import process_pdf_bill")
        print("  result = process_pdf_bill('bill.pdf', category='antitrust')")
        return
    
    pdf_path = sys.argv[1]
    category = sys.argv[2] if len(sys.argv) > 2 else None
    
    result = process_pdf_bill(pdf_path, category=category)
    
    if result:
        print("\n" + "=" * 70)
        print("PROCESSING COMPLETE")
        print("=" * 70)
        print(f"\nBill: {result['bill_number']}")
        print(f"  - Tokens: {len(result['tokens']):,}")
        print(f"  - Phrases: {len(result['phrases']):,}")
        print(f"  - Unique tokens: {len(set(result['tokens'])):,}")
    else:
        print("\n" + "=" * 70)
        print("PROCESSING FAILED")
        print("=" * 70)


if __name__ == "__main__":
    main()

