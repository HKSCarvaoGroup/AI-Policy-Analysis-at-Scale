"""
Reprocess all bills and run complete analysis pipeline.
"""

import sys
import os
from pathlib import Path
import json
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.congress_api import CongressAPI
from src.core.preprocess_bills import BillPreprocessor

def reprocess_all_bills():
    """Reprocess all bills in all policy areas with updated preprocessing rules."""
    
    policy_areas = ["antitrust", "national_security", "safety_security", "industrial_policy", "public_interest"]
    
    print("=" * 80)
    print("REPROCESSING ALL BILLS WITH UPDATED PREPROCESSING RULES")
    print("=" * 80)
    print()
    
    api = CongressAPI()
    preprocessor = BillPreprocessor()
    
    total_processed = 0
    
    for policy_area in policy_areas:
        print(f"\n📂 Processing policy area: {policy_area.upper()}")
        print("-" * 80)
        
        bills_dir = Path(f"output/bills/{policy_area}")
        if not bills_dir.exists():
            print(f"⚠️  Directory not found: {bills_dir}")
            continue
        
        # Find all raw text files
        raw_files = list(bills_dir.glob("*_raw_text.txt"))
        print(f"Found {len(raw_files)} bills to reprocess")
        
        for raw_file in raw_files:
            bill_name = raw_file.stem.replace("_raw_text", "")
            print(f"  Processing: {bill_name}...")
            
            try:
                # Read raw text
                with open(raw_file, 'r', encoding='utf-8') as f:
                    raw_text = f.read()
                
                # Preprocess
                tokens = preprocessor.preprocess(
                    raw_text,
                    remove_stop_words=True,
                    lemmatize=True,
                    lowercase=True
                )
                
                # Save tokens
                tokens_file = bills_dir / f"{bill_name}_tokens.txt"
                with open(tokens_file, 'w', encoding='utf-8') as f:
                    f.write('\n'.join(tokens))
                
                print(f"    ✅ Saved {len(tokens)} tokens")
                total_processed += 1
                
            except Exception as e:
                print(f"    ❌ Error: {str(e)}")
                continue
    
    print("\n" + "=" * 80)
    print(f"✅ REPROCESSING COMPLETE: {total_processed} bills processed")
    print("=" * 80)
    print()

if __name__ == "__main__":
    start_time = datetime.now()
    print(f"Pipeline started at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    reprocess_all_bills()
    
    end_time = datetime.now()
    duration = end_time - start_time
    print(f"\nPipeline completed at: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total duration: {duration}")

