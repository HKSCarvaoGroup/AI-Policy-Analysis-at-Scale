"""
Process safety and security bills: H.R. 3447, H.R. 5885, H.R. 2683, and S. 2938
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core import CongressAPI, BillPreprocessor
import json
from collections import Counter
from datetime import datetime
import os

def process_bill(api, preprocessor, bill_number, congress, bill_type, bill_number_num, category="safety_security"):
    """
    Process a single bill and return results.
    
    Args:
        api: CongressAPI instance
        preprocessor: BillPreprocessor instance
        bill_number: Bill identifier string (e.g., "H.R. 3447")
        congress: Congress number
        bill_type: Bill type (e.g., "hr", "s")
        bill_number_num: Bill number (e.g., 3447)
        category: Category directory name (default: "safety_security")
    
    Returns:
        Dictionary with results or None if failed
    """
    print(f"\n{'='*70}")
    print(f"Processing: {bill_number} ({congress}th Congress)")
    print(f"{'='*70}")
    
    # Fetch bill text
    print(f"\n1. Fetching bill text from Congress API...")
    try:
        bill_text = api.get_bill_text(congress=congress, bill_type=bill_type, bill_number=bill_number_num)
        
        if not bill_text:
            print(f"   ✗ No text returned from API")
            return None
        
        print(f"   ✓ Successfully fetched {len(bill_text):,} characters")
        print(f"   Preview (first 200 chars): {bill_text[:200]}...")
        
    except Exception as e:
        print(f"   ✗ Error fetching bill: {e}")
        return None
    
    # Get bill metadata for context
    print(f"\n2. Fetching bill metadata...")
    title = "N/A"
    metadata = None
    try:
        metadata = api.get_bill_metadata(congress=congress, bill_type=bill_type, bill_number=bill_number_num)
        if metadata:
            bill_info = metadata.get("bill", {})
            title = bill_info.get("title", "N/A")
            print(f"   Title: {title[:100]}...")
    except Exception as e:
        print(f"   (Metadata fetch failed: {e})")
    
    # Preprocess the bill text
    print(f"\n3. Preprocessing bill text...")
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
    print(f"\n4. Extracting noun phrases...")
    try:
        phrases = preprocessor.get_phrases(bill_text, min_count=2, max_length=3)
        print(f"   ✓ Extracted {len(phrases):,} phrases")
    except Exception as e:
        print(f"   ✗ Error extracting phrases: {e}")
        phrases = []
    
    # Token frequency analysis
    token_counts = Counter(tokens)
    
    # Save results
    print(f"\n5. Saving results to files...")
    try:
        save_results(
            bill_number=bill_number,
            congress=congress,
            bill_type=bill_type,
            bill_number_num=bill_number_num,
            title=title,
            bill_text=bill_text,
            tokens=tokens,
            phrases=phrases,
            token_counts=token_counts,
            metadata=metadata,
            category=category
        )
        print(f"   ✓ Results saved successfully")
    except Exception as e:
        print(f"   ✗ Error saving results: {e}")
        return None
    
    return {
        "bill_number": bill_number,
        "tokens": tokens,
        "phrases": phrases,
        "token_counts": token_counts
    }


def save_results(bill_number, congress, bill_type, bill_number_num, title, 
                 bill_text, tokens, phrases, token_counts, metadata=None, category=None):
    """
    Save preprocessing results to files.
    
    Args:
        bill_number: Bill identifier (e.g., "H.R. 3447")
        congress: Congress number
        bill_type: Bill type (e.g., "hr")
        bill_number_num: Bill number
        title: Bill title
        bill_text: Raw bill text
        tokens: List of preprocessed tokens
        phrases: List of extracted phrases
        token_counts: Counter object with token frequencies
        metadata: Optional bill metadata
        category: Optional category subdirectory (e.g., "safety_security")
    """
    # Create output directory structure
    if category:
        output_dir = os.path.join("results", category)
    else:
        output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)
    
    # Create base filename
    base_filename = f"{bill_type}{bill_number_num}_{congress}th_congress"
    
    # 1. Save JSON file with structured data
    json_data = {
        "bill_info": {
            "bill_number": bill_number,
            "congress": congress,
            "bill_type": bill_type,
            "bill_number_num": bill_number_num,
            "title": title,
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
        "top_phrases": phrases[:50]  # Top 50 phrases
    }
    
    if metadata:
        json_data["metadata"] = metadata
    
    json_filename = os.path.join(output_dir, f"{base_filename}_results.json")
    with open(json_filename, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)
    
    # 2. Save human-readable text summary
    text_filename = os.path.join(output_dir, f"{base_filename}_summary.txt")
    with open(text_filename, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write(f"BILL PREPROCESSING RESULTS\n")
        f.write("=" * 80 + "\n\n")
        
        f.write(f"Bill: {bill_number} ({congress}th Congress)\n")
        f.write(f"Title: {title}\n")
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
        
        f.write("\n" + "-" * 80 + "\n")
        f.write("SAMPLE TOKENS (first 100)\n")
        f.write("-" * 80 + "\n")
        f.write(", ".join(tokens[:100]) + "\n")
    
    # 3. Save raw bill text
    text_filename = os.path.join(output_dir, f"{base_filename}_raw_text.txt")
    with open(text_filename, 'w', encoding='utf-8') as f:
        f.write(bill_text)
    
    # 4. Save tokens list (one per line)
    tokens_filename = os.path.join(output_dir, f"{base_filename}_tokens.txt")
    with open(tokens_filename, 'w', encoding='utf-8') as f:
        f.write("\n".join(tokens))
    
    print(f"\n   Files saved to '{output_dir}/':")
    print(f"     - {base_filename}_results.json")
    print(f"     - {base_filename}_summary.txt")
    print(f"     - {base_filename}_raw_text.txt")
    print(f"     - {base_filename}_tokens.txt")


def main():
    print("=" * 70)
    print("Processing Safety and Security Bills: H.R. 3447, H.R. 5885, H.R. 2683, and S. 2938")
    print("=" * 70)
    
    # Initialize API client
    print("\nInitializing Congress API client...")
    try:
        api = CongressAPI()
        print("   ✓ API client initialized")
    except Exception as e:
        print(f"   ✗ Error: {e}")
        return
    
    # Initialize preprocessor
    print("\nInitializing preprocessor...")
    try:
        # Common legal stop words
        legal_stop_words = [
            "section", "subsection", "paragraph", "subparagraph",
            "act", "amendment", "congress", "senate", "house",
            "representative", "senator", "bill", "resolution"
        ]
        preprocessor = BillPreprocessor(custom_stop_words=legal_stop_words)
        print("   ✓ Preprocessor initialized")
    except Exception as e:
        print(f"   ✗ Error: {e}")
        return
    
    # Define bills to process (all from 119th Congress, 1st Session)
    bills_to_process = [
        {"bill_number": "H.R. 3447", "congress": 119, "bill_type": "hr", "bill_number_num": 3447},
        {"bill_number": "H.R. 5885", "congress": 119, "bill_type": "hr", "bill_number_num": 5885},
        {"bill_number": "H.R. 2683", "congress": 119, "bill_type": "hr", "bill_number_num": 2683},
        {"bill_number": "S. 2938", "congress": 119, "bill_type": "s", "bill_number_num": 2938},
    ]
    
    results = []
    
    # Process each bill
    for bill_spec in bills_to_process:
        result = process_bill(
            api=api,
            preprocessor=preprocessor,
            category="safety_security",
            **bill_spec
        )
        
        if result:
            results.append(result)
    
    # Summary
    print("\n" + "=" * 70)
    print("PROCESSING SUMMARY")
    print("=" * 70)
    print(f"\nSuccessfully processed: {len(results)}/{len(bills_to_process)} bills")
    
    for result in results:
        print(f"\n  {result['bill_number']}:")
        print(f"    - Tokens: {len(result['tokens']):,}")
        print(f"    - Phrases: {len(result['phrases']):,}")
        print(f"    - Unique tokens: {len(set(result['tokens'])):,}")
    
    print("\n" + "=" * 70)
    print("Processing complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()

