"""
Debug script to see what the Congress API actually returns.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core import CongressAPI
import json

def main():
    print("Testing Congress API response format...")
    
    api = CongressAPI()
    
    # Try to get bill text
    print("\n1. Testing get_bill_text...")
    try:
        response = api.get_bill_text(congress=117, bill_type="s", bill_number=2992, format_type="text")
        print(f"Response type: {type(response)}")
        print(f"Response length: {len(response) if response else 0}")
        if response:
            print(f"First 500 chars: {response[:500]}")
        else:
            print("Response is None or empty")
    except Exception as e:
        print(f"Error: {e}")
    
    # Check the raw API response
    print("\n2. Checking raw API response...")
    import requests
    url = f"{api.BASE_URL}/bill/117/s/2992/text"
    params = {
        "format": "text",
        "api_key": api.api_key
    }
    
    try:
        response = requests.get(url, headers=api.headers, params=params)
        print(f"Status code: {response.status_code}")
        print(f"Response headers: {dict(response.headers)}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"\nResponse keys: {list(data.keys()) if isinstance(data, dict) else 'Not a dict'}")
            print(f"\nFull response (first 2000 chars):")
            print(json.dumps(data, indent=2)[:2000])
        else:
            print(f"Error response: {response.text[:500]}")
    except Exception as e:
        print(f"Error: {e}")
    
    # Check metadata
    print("\n3. Checking bill metadata...")
    try:
        metadata = api.get_bill_metadata(congress=117, bill_type="s", bill_number=2992)
        if metadata:
            print(f"Metadata keys: {list(metadata.keys())}")
            print(f"Bill info: {json.dumps(metadata.get('bill', {}), indent=2)[:1000]}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()

