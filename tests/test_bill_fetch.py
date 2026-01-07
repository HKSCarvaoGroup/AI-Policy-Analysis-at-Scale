"""
Test script to fetch S. 2992 from 117th Congress and preprocess it.
"""

from congress_api import CongressAPI
from preprocess_bills import BillPreprocessor
import json
from collections import Counter
from datetime import datetime
import os

def main():
    print("=" * 70)
    print("Fetching and Preprocessing S. 2992 (117th Congress)")
    print("=" * 70)
    
    # Initialize API client
    print("\n1. Initializing Congress API client...")
    try:
        api = CongressAPI()
        print("   ✓ API client initialized")
    except Exception as e:
        print(f"   ✗ Error: {e}")
        return
    
    # Fetch bill text
    print("\n2. Fetching bill text from Congress API...")
    print("   Bill: S. 2992, 117th Congress")
    try:
        bill_text = api.get_bill_text(congress=117, bill_type="s", bill_number=2992)
        
        if not bill_text:
            print("   ✗ No text returned from API")
            return
        
        print(f"   ✓ Successfully fetched {len(bill_text):,} characters")
        print(f"   Preview (first 200 chars): {bill_text[:200]}...")
        
    except Exception as e:
        print(f"   ✗ Error fetching bill: {e}")
        return
    
    # Get bill metadata for context
    print("\n3. Fetching bill metadata...")
    try:
        metadata = api.get_bill_metadata(congress=117, bill_type="s", bill_number=2992)
        if metadata:
            bill_info = metadata.get("bill", {})
            title = bill_info.get("title", "N/A")
            print(f"   Title: {title[:100]}...")
    except Exception as e:
        print(f"   (Metadata fetch failed: {e})")
    
    # Initialize preprocessor
    print("\n4. Initializing preprocessor...")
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
    
    # Preprocess the bill text
    print("\n5. Preprocessing bill text...")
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
        return
    
    # Extract phrases
    print("\n6. Extracting noun phrases...")
    try:
        phrases = preprocessor.get_phrases(bill_text, min_count=2, max_length=3)
        print(f"   ✓ Extracted {len(phrases):,} phrases")
    except Exception as e:
        print(f"   ✗ Error extracting phrases: {e}")
        phrases = []
    
    # Display results
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    
    print(f"\nTotal tokens: {len(tokens):,}")
    print(f"Total phrases: {len(phrases):,}")
    
    print("\nSample tokens (first 30):")
    print("  " + ", ".join(tokens[:30]))
    
    print("\nSample phrases (first 20):")
    for phrase in phrases[:20]:
        print(f"  - {phrase}")
    
    # Token frequency analysis
    print("\nMost common tokens (top 20):")
    token_counts = Counter(tokens)
    for token, count in token_counts.most_common(20):
        print(f"  {token}: {count}")
    
    # Save results to files
    print("\n7. Saving results to files...")
    try:
        save_results(
            bill_number="S. 2992",
            congress=117,
            bill_type="s",
            bill_number_num=2992,
            title=title if 'title' in locals() else "N/A",
            bill_text=bill_text,
            tokens=tokens,
            phrases=phrases,
            token_counts=token_counts,
            metadata=metadata if 'metadata' in locals() else None
        )
        print("   ✓ Results saved successfully")
    except Exception as e:
        print(f"   ✗ Error saving results: {e}")
    
    print("\n" + "=" * 70)
    print("Processing complete!")
    print("=" * 70)
    
    return tokens, phrases


def save_results(bill_number, congress, bill_type, bill_number_num, title, 
                 bill_text, tokens, phrases, token_counts, metadata=None):
    """
    Save preprocessing results to files.
    
    Args:
        bill_number: Bill identifier (e.g., "S. 2992")
        congress: Congress number
        bill_type: Bill type (e.g., "s")
        bill_number_num: Bill number
        title: Bill title
        bill_text: Raw bill text
        tokens: List of preprocessed tokens
        phrases: List of extracted phrases
        token_counts: Counter object with token frequencies
        metadata: Optional bill metadata
    """
    # Create output directory if it doesn't exist
    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)
    
    # Create base filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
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
    
    # 3. Save raw bill text (optional, but useful)
    text_filename = os.path.join(output_dir, f"{base_filename}_raw_text.txt")
    with open(text_filename, 'w', encoding='utf-8') as f:
        f.write(bill_text)
    
    # 4. Save tokens list (one per line, for easy processing)
    tokens_filename = os.path.join(output_dir, f"{base_filename}_tokens.txt")
    with open(tokens_filename, 'w', encoding='utf-8') as f:
        f.write("\n".join(tokens))
    
    print(f"\n   Files saved to '{output_dir}/':")
    print(f"     - {base_filename}_results.json (structured data)")
    print(f"     - {base_filename}_summary.txt (human-readable summary)")
    print(f"     - {base_filename}_raw_text.txt (original bill text)")
    print(f"     - {base_filename}_tokens.txt (tokens, one per line)")

if __name__ == "__main__":
    main()

