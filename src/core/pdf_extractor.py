"""
PDF extraction utility for government bill documents.

Supports multiple PDF extraction libraries for flexibility.
"""

from typing import Optional, List
import os
from pathlib import Path


class PDFExtractor:
    """
    Extract text from PDF files using various backends.
    """
    
    def __init__(self, backend: str = "pdfplumber"):
        """
        Initialize PDF extractor with specified backend.
        
        Args:
            backend: Extraction library to use ("pdfplumber" or "pymupdf")
        """
        self.backend = backend
        self._check_backend()
    
    def _check_backend(self):
        """Check if the specified backend is available."""
        if self.backend == "pdfplumber":
            try:
                import pdfplumber
                self.extractor = pdfplumber
            except ImportError:
                raise ImportError(
                    "pdfplumber not installed. Install with: pip install pdfplumber"
                )
        elif self.backend == "pymupdf":
            try:
                import fitz  # PyMuPDF
                self.extractor = fitz
            except ImportError:
                raise ImportError(
                    "PyMuPDF not installed. Install with: pip install pymupdf"
                )
        else:
            raise ValueError(f"Unknown backend: {self.backend}. Use 'pdfplumber' or 'pymupdf'")
    
    def extract_text(self, pdf_path: str, pages: Optional[List[int]] = None) -> str:
        """
        Extract text from a PDF file.
        
        Args:
            pdf_path: Path to the PDF file
            pages: Optional list of page numbers to extract (1-indexed). 
                   If None, extracts all pages.
        
        Returns:
            Extracted text as a string
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        if self.backend == "pdfplumber":
            return self._extract_with_pdfplumber(pdf_path, pages)
        elif self.backend == "pymupdf":
            return self._extract_with_pymupdf(pdf_path, pages)
    
    def _extract_with_pdfplumber(self, pdf_path: str, pages: Optional[List[int]]) -> str:
        """Extract text using pdfplumber."""
        text_parts = []
        
        with self.extractor.open(pdf_path) as pdf:
            total_pages = len(pdf.pages)
            
            if pages is None:
                pages_to_extract = range(total_pages)
            else:
                # Convert 1-indexed to 0-indexed
                pages_to_extract = [p - 1 for p in pages if 1 <= p <= total_pages]
            
            for page_num in pages_to_extract:
                page = pdf.pages[page_num]
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
        
        return "\n\n".join(text_parts)
    
    def _extract_with_pymupdf(self, pdf_path: str, pages: Optional[List[int]]) -> str:
        """Extract text using PyMuPDF (fitz)."""
        doc = self.extractor.open(pdf_path)
        text_parts = []
        
        if pages is None:
            pages_to_extract = range(len(doc))
        else:
            # Convert 1-indexed to 0-indexed
            pages_to_extract = [p - 1 for p in pages if 1 <= p <= len(doc)]
        
        for page_num in pages_to_extract:
            page = doc[page_num]
            page_text = page.get_text()
            if page_text:
                text_parts.append(page_text)
        
        doc.close()
        return "\n\n".join(text_parts)
    
    def extract_from_directory(self, directory: str, pattern: str = "*.pdf") -> dict:
        """
        Extract text from all PDFs in a directory.
        
        Args:
            directory: Directory containing PDF files
            pattern: File pattern to match (default: "*.pdf")
        
        Returns:
            Dictionary mapping filenames to extracted text
        """
        directory_path = Path(directory)
        if not directory_path.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")
        
        results = {}
        pdf_files = list(directory_path.glob(pattern))
        
        for pdf_file in pdf_files:
            try:
                text = self.extract_text(str(pdf_file))
                results[pdf_file.name] = text
                print(f"Extracted text from: {pdf_file.name}")
            except Exception as e:
                print(f"Error extracting {pdf_file.name}: {e}")
                results[pdf_file.name] = None
        
        return results


def main():
    """Example usage of PDFExtractor."""
    # Example: Extract from a single PDF
    # extractor = PDFExtractor(backend="pdfplumber")
    # text = extractor.extract_text("path/to/bill.pdf")
    # print(f"Extracted {len(text)} characters")
    
    print("PDFExtractor initialized. Use extract_text() to extract from PDFs.")
    print("\nExample:")
    print("  extractor = PDFExtractor()")
    print("  text = extractor.extract_text('bill.pdf')")


if __name__ == "__main__":
    main()

