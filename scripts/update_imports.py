"""
Script to update imports in all processing scripts to use the new src/ structure.

Run this script to automatically update all import statements.
"""

import re
from pathlib import Path

# Patterns to replace
REPLACEMENTS = [
    (r'^from congress_api import', 'from src.core import'),
    (r'^from pdf_extractor import', 'from src.core import'),
    (r'^from preprocess_bills import', 'from src.core import'),
    (r'^from bill_fetcher import', 'from src.core import'),
    (r'^import congress_api', 'from src.core import CongressAPI'),
    (r'^import pdf_extractor', 'from src.core import PDFExtractor'),
    (r'^import preprocess_bills', 'from src.core import BillPreprocessor'),
    (r'^import bill_fetcher', 'from src.core import BillFetcher'),
]

# Scripts directory
SCRIPTS_DIR = Path(__file__).parent

def update_script(script_path: Path):
    """Update imports in a single script file."""
    try:
        with open(script_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        original_content = content
        
        # Add path setup if not present
        if 'sys.path.insert' not in content and 'from src.' in content:
            # Find the first import line
            lines = content.split('\n')
            insert_idx = 0
            for i, line in enumerate(lines):
                if line.strip().startswith('import ') or line.strip().startswith('from '):
                    insert_idx = i
                    break
            
            # Insert path setup
            path_setup = """import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))
"""
            lines.insert(insert_idx, path_setup)
            content = '\n'.join(lines)
        
        # Apply replacements
        for pattern, replacement in REPLACEMENTS:
            content = re.sub(pattern, replacement, content, flags=re.MULTILINE)
        
        # Only write if changed
        if content != original_content:
            with open(script_path, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"  ✓ Updated {script_path.name}")
            return True
        else:
            print(f"  - No changes needed for {script_path.name}")
            return False
            
    except Exception as e:
        print(f"  ✗ Error updating {script_path.name}: {e}")
        return False

def main():
    """Update all scripts in the scripts directory."""
    print("=" * 70)
    print("UPDATING SCRIPT IMPORTS")
    print("=" * 70)
    
    script_files = list(SCRIPTS_DIR.glob("*.py"))
    updated_count = 0
    
    for script_file in script_files:
        if script_file.name == "update_imports.py":
            continue  # Skip this script itself
        
        print(f"\nProcessing {script_file.name}...")
        if update_script(script_file):
            updated_count += 1
    
    print("\n" + "=" * 70)
    print(f"Updated {updated_count}/{len(script_files) - 1} scripts")
    print("=" * 70)
    print("\nNote: You may need to manually review and adjust imports.")
    print("Some scripts may need additional updates to use shared utilities.")

if __name__ == "__main__":
    main()

