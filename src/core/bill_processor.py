"""
Shared bill processing utilities to reduce code duplication.

This module provides common functions for processing bills that are used
across multiple processing scripts.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import Counter
from datetime import datetime

from src.core.congress_api import CongressAPI
from src.core.preprocess_bills import BillPreprocessor


def process_bill(
    api: CongressAPI,
    preprocessor: BillPreprocessor,
    bill_number: str,
    congress: int,
    bill_type: str,
    bill_number_num: int,
    category: Optional[str] = None
) -> Optional[Dict]:
    """
    Process a single bill and return results.
    
    This is a shared function used by multiple processing scripts to avoid duplication.
    
    Args:
        api: CongressAPI instance
        preprocessor: BillPreprocessor instance
        bill_number: Bill identifier string (e.g., "H.R. 3825")
        congress: Congress number
        bill_type: Bill type (e.g., "hr", "s")
        bill_number_num: Bill number (e.g., 3825)
        category: Optional category subdirectory (e.g., "antitrust", "national_security")
    
    Returns:
        Dictionary with results or None if failed
    """
    print(f"\n{'='*70}")
    print(f"Processing: {bill_number} ({congress}th Congress)")
    print(f"{'='*70}")
    
    # Fetch bill text
    print(f"\n1. Fetching bill text from Congress API...")
    try:
        bill_text = api.get_bill_text(
            congress=congress,
            bill_type=bill_type,
            bill_number=bill_number_num
        )
        
        if not bill_text:
            print(f"   [ERROR] No text returned from API")
            return None
        
        print(f"   [OK] Successfully fetched {len(bill_text):,} characters")
        print(f"   Preview (first 200 chars): {bill_text[:200]}...")
        
    except Exception as e:
        print(f"   [ERROR] Error fetching bill: {e}")
        return None
    
    # Get bill metadata for context
    print(f"\n2. Fetching bill metadata...")
    title = "N/A"
    metadata = None
    try:
        metadata = api.get_bill_metadata(
            congress=congress,
            bill_type=bill_type,
            bill_number=bill_number_num
        )
        if metadata:
            bill_info = metadata.get("bill", {})
            title = bill_info.get("title", "N/A")
            print(f"   Title: {title[:100]}...")
    except Exception as e:
        print(f"   (Metadata fetch failed: {e})")
    
    # Preprocess the bill text
    print(f"\n3. Preprocessing bill text...")
    try:
        tokens = preprocessor.preprocess(bill_text)
        print(f"   [OK] Generated {len(tokens):,} tokens")
        
        # Extract phrases
        phrases = preprocessor.get_phrases(bill_text, min_count=2, max_length=3)
        print(f"   [OK] Extracted {len(phrases):,} phrases")
        
        # Count token frequencies
        token_counts = Counter(tokens)
        print(f"   [OK] Found {len(token_counts):,} unique tokens")
        
    except Exception as e:
        print(f"   [ERROR] Error preprocessing: {e}")
        return None
    
    # Return results dictionary
    return {
        "bill_number": bill_number,
        "congress": congress,
        "bill_type": bill_type,
        "bill_number_num": bill_number_num,
        "title": title,
        "bill_text": bill_text,
        "tokens": tokens,
        "phrases": phrases,
        "token_counts": token_counts,
        "metadata": metadata,
        "category": category
    }


def save_results(
    bill_number: str,
    congress: int,
    bill_type: str,
    bill_number_num: int,
    title: str,
    bill_text: str,
    tokens: List[str],
    phrases: List[str],
    token_counts: Counter,
    metadata: Optional[Dict] = None,
    category: Optional[str] = None,
    output_dir: str = "results"
) -> Tuple[str, str]:
    """
    Save preprocessing results to files.
    
    This is a shared function used by multiple processing scripts to avoid duplication.
    
    Args:
        bill_number: Bill identifier (e.g., "H.R. 3825")
        congress: Congress number
        bill_type: Bill type (e.g., "hr")
        bill_number_num: Bill number
        title: Bill title
        bill_text: Raw bill text
        tokens: List of preprocessed tokens
        phrases: List of extracted phrases
        token_counts: Counter object with token frequencies
        metadata: Optional bill metadata
        category: Optional category subdirectory
        output_dir: Base output directory
    
    Returns:
        Tuple of (json_file_path, summary_file_path)
    """
    # Create output directory
    if category:
        output_path = Path(output_dir) / category
    else:
        output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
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
        "top_tokens": [
            {"token": token, "count": count}
            for token, count in token_counts.most_common(50)
        ],
        "top_phrases": phrases[:50]  # Top 50 phrases
    }
    
    if metadata:
        json_data["metadata"] = metadata
    
    json_file_path = output_path / f"{base_filename}_results.json"
    with open(json_file_path, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)
    
    # 2. Save raw text file
    raw_text_file = output_path / f"{base_filename}_raw_text.txt"
    with open(raw_text_file, 'w', encoding='utf-8') as f:
        f.write(bill_text)
    
    # 3. Save human-readable text summary
    summary_file = output_path / f"{base_filename}_summary.txt"
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write(f"BILL PROCESSING SUMMARY: {bill_number}\n")
        f.write("=" * 80 + "\n\n")
        
        f.write(f"Bill Information:\n")
        f.write(f"  Number: {bill_number}\n")
        f.write(f"  Congress: {congress}th\n")
        f.write(f"  Type: {bill_type.upper()}\n")
        f.write(f"  Title: {title}\n")
        f.write(f"  Processed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("-" * 80 + "\n")
        f.write("STATISTICS\n")
        f.write("-" * 80 + "\n\n")
        f.write(f"Raw text length: {len(bill_text):,} characters\n")
        f.write(f"Total tokens: {len(tokens):,}\n")
        f.write(f"Unique tokens: {len(set(tokens)):,}\n")
        f.write(f"Total phrases: {len(phrases):,}\n\n")
        
        f.write("-" * 80 + "\n")
        f.write("TOP 50 TOKENS\n")
        f.write("-" * 80 + "\n\n")
        for i, (token, count) in enumerate(token_counts.most_common(50), 1):
            f.write(f"{i:2d}. {token:30s} ({count:,} occurrences)\n")
        
        f.write("\n" + "-" * 80 + "\n")
        f.write("TOP 50 PHRASES\n")
        f.write("-" * 80 + "\n\n")
        for i, phrase in enumerate(phrases[:50], 1):
            f.write(f"{i:2d}. {phrase}\n")
    
    print(f"   [OK] Results saved:")
    print(f"     - {json_file_path}")
    print(f"     - {raw_text_file}")
    print(f"     - {summary_file}")
    
    return str(json_file_path), str(summary_file)

