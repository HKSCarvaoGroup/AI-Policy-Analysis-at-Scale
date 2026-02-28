"""
Smart bill fetcher that tries Congress API first, falls back to PDF extraction.

This provides a unified interface for getting bill text from multiple sources.
"""

from typing import Optional, Dict, List, Union
from src.core.pdf_extractor import PDFExtractor
from src.core.congress_api import CongressAPI
import os


class BillFetcher:
    """
    Unified bill fetcher that tries Congress API first, then falls back to PDFs.
    """
    
    def __init__(self, api_key: Optional[str] = None, prefer_api: bool = True):
        """
        Initialize bill fetcher.
        
        Args:
            api_key: Congress API key (optional, will check env var)
            prefer_api: If True, try API first; if False, prefer PDFs
        """
        self.prefer_api = prefer_api
        self.api_client = None
        self.pdf_extractor = None
        
        # Initialize API client if possible
        if prefer_api:
            try:
                self.api_client = CongressAPI(api_key=api_key)
                print("Congress API client initialized successfully")
            except (ValueError, Exception) as e:
                print(f"Congress API not available: {e}")
                print("Will use PDF extraction only")
        
        # Initialize PDF extractor (always available)
        try:
            self.pdf_extractor = PDFExtractor(backend="pdfplumber")
        except Exception as e:
            print(f"Warning: PDF extraction not available: {e}")
    
    def fetch_bill(self, 
                   pdf_path: Optional[str] = None,
                   congress: Optional[int] = None,
                   bill_type: Optional[str] = None,
                   bill_number: Optional[int] = None) -> Optional[str]:
        """
        Fetch bill text, trying API first if available, then PDF.
        
        Args:
            pdf_path: Path to PDF file (optional)
            congress: Congress number (e.g., 118)
            bill_type: Bill type (e.g., "hr", "s")
            bill_number: Bill number (e.g., 1)
        
        Returns:
            Bill text as string, or None if not found
        """
        # Try API first if we have API parameters and prefer API
        if self.prefer_api and self.api_client and congress and bill_type and bill_number:
            try:
                print(f"Attempting to fetch from Congress API: {bill_type}{bill_number} (Congress {congress})")
                text = self.api_client.get_bill_text(congress, bill_type, bill_number)
                if text and len(text.strip()) > 0:
                    print(f"[OK] Successfully fetched from Congress API ({len(text)} characters)")
                    return text
                else:
                    print("[ERROR] No text returned from API, falling back to PDF...")
            except Exception as e:
                print(f"[ERROR] API fetch failed: {e}")
                print("Falling back to PDF extraction...")
        
        # Fall back to PDF if provided
        if pdf_path and self.pdf_extractor:
            try:
                print(f"Extracting text from PDF: {pdf_path}")
                text = self.pdf_extractor.extract_text(pdf_path)
                if text and len(text.strip()) > 0:
                    print(f"[OK] Successfully extracted from PDF ({len(text)} characters)")
                    return text
                else:
                    print("[ERROR] PDF extraction returned empty text")
            except Exception as e:
                print(f"[ERROR] PDF extraction failed: {e}")
        
        # If we have API params but API failed, try PDF as last resort
        if not pdf_path and self.pdf_extractor:
            print("No PDF path provided and API unavailable/failed")
        
        return None
    
    def fetch_bills_batch(self, 
                         bill_specs: List[Dict[str, Union[str, int]]]) -> Dict[str, Optional[str]]:
        """
        Fetch multiple bills in batch.
        
        Args:
            bill_specs: List of dictionaries, each containing:
                - Either: "pdf_path" (str)
                - Or: "congress" (int), "bill_type" (str), "bill_number" (int)
                - Or both (will try API first, then PDF)
        
        Returns:
            Dictionary mapping bill identifiers to text (or None if failed)
        """
        results = {}
        
        for i, spec in enumerate(bill_specs, 1):
            print(f"\n[{i}/{len(bill_specs)}] Processing bill...")
            
            # Determine bill identifier
            if "pdf_path" in spec:
                bill_id = os.path.basename(spec["pdf_path"])
            elif "bill_type" in spec and "bill_number" in spec:
                bill_id = f"{spec['bill_type']}{spec['bill_number']}"
            else:
                bill_id = f"bill_{i}"
            
            # Fetch the bill
            text = self.fetch_bill(
                pdf_path=spec.get("pdf_path"),
                congress=spec.get("congress"),
                bill_type=spec.get("bill_type"),
                bill_number=spec.get("bill_number")
            )
            
            results[bill_id] = text
        
        return results
    
    def fetch_and_preprocess(self,
                            preprocessor,
                            pdf_path: Optional[str] = None,
                            congress: Optional[int] = None,
                            bill_type: Optional[str] = None,
                            bill_number: Optional[int] = None,
                            **preprocess_kwargs) -> Optional[List[str]]:
        """
        Fetch bill and preprocess in one step.
        
        Args:
            preprocessor: BillPreprocessor instance
            pdf_path: Path to PDF file (optional)
            congress: Congress number (optional)
            bill_type: Bill type (optional)
            bill_number: Bill number (optional)
            **preprocess_kwargs: Additional arguments for preprocessor.preprocess()
        
        Returns:
            List of preprocessed tokens, or None if fetch failed
        """
        text = self.fetch_bill(pdf_path, congress, bill_type, bill_number)
        
        if text:
            print("Preprocessing text...")
            tokens = preprocessor.preprocess(text, **preprocess_kwargs)
            print(f"[OK] Generated {len(tokens)} tokens")
            return tokens
        
        return None


def main():
    """Example usage of BillFetcher."""
    print("BillFetcher - Smart bill fetching with API-first approach")
    print("=" * 60)
    
    # Initialize fetcher (will try API first if key is available)
    fetcher = BillFetcher(prefer_api=True)
    
    print("\nExample 1: Fetch from Congress API")
    print("-" * 60)
    # Uncomment when you have an API key:
    # text = fetcher.fetch_bill(congress=118, bill_type="hr", bill_number=1)
    # print(f"Fetched {len(text) if text else 0} characters")
    
    print("\nExample 2: Fetch from PDF (fallback)")
    print("-" * 60)
    # Uncomment when you have a PDF:
    # text = fetcher.fetch_bill(pdf_path="bills/bill1.pdf")
    # print(f"Fetched {len(text) if text else 0} characters")
    
    print("\nExample 3: Try API first, fallback to PDF")
    print("-" * 60)
    # Uncomment when you have both:
    # text = fetcher.fetch_bill(
    #     pdf_path="bills/bill1.pdf",
    #     congress=118,
    #     bill_type="hr",
    #     bill_number=1
    # )
    
    print("\n" + "=" * 60)
    print("Setup complete! The fetcher will:")
    print("  1. Try Congress API first (if available)")
    print("  2. Fall back to PDF extraction if API fails/unavailable")
    print("=" * 60)


if __name__ == "__main__":
    main()

