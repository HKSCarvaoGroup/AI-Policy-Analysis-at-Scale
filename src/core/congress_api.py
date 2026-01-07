"""
Congress API utility for fetching bill data.

The Congress API (https://api.congress.gov/) provides structured access
to congressional data including bill text, metadata, and more.
"""

from typing import Optional, Dict, List
import requests
from urllib.parse import urljoin
import os

# Try to load .env file if python-dotenv is available
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed, will use environment variables only


class CongressAPI:
    """
    Client for the Congress API (api.congress.gov).
    
    Note: The Congress API requires an API key. Get one at:
    https://api.congress.gov/sign-up
    """
    
    BASE_URL = "https://api.congress.gov/v3"
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize Congress API client.
        
        Args:
            api_key: Your Congress API key. If None, will check CONGRESS_API_KEY env var
                     or .env file (if python-dotenv is installed).
        """
        self.api_key = api_key or os.getenv("CONGRESS_API_KEY")
        
        if not self.api_key:
            raise ValueError(
                "API key required. Provide it as argument or set CONGRESS_API_KEY env var.\n"
                "Get an API key at: https://api.congress.gov/sign-up"
            )
        
        self.headers = {
            "X-API-Key": self.api_key
        }
    
    def get_bill_text(self, congress: int, bill_type: str, bill_number: int, 
                     format_type: str = "text", version: str = "latest") -> Optional[str]:
        """
        Get bill text from Congress API.
        
        Args:
            congress: Congress number (e.g., 118 for 118th Congress)
            bill_type: Type of bill (e.g., "hr", "s", "hjres", "sjres")
            bill_number: Bill number (e.g., 1, 2, 3)
            format_type: Format to retrieve ("text", "pdf", "xml")
            version: Which version to get ("latest", "introduced", or specific type)
        
        Returns:
            Bill text as string, or None if not found
        """
        url = f"{self.BASE_URL}/bill/{congress}/{bill_type}/{bill_number}/text"
        
        params = {
            "format": "json",
            "api_key": self.api_key
        }
        
        try:
            response = requests.get(url, headers=self.headers, params=params)
            response.raise_for_status()
            
            data = response.json()
            
            # The API returns textVersions array with URLs
            if "textVersions" in data and len(data["textVersions"]) > 0:
                # Get the appropriate version
                if version == "latest":
                    text_version = data["textVersions"][0]  # First is usually latest
                elif version == "introduced":
                    # Find introduced version
                    text_version = next(
                        (tv for tv in data["textVersions"] if "Introduced" in tv.get("type", "")),
                        data["textVersions"][0]
                    )
                else:
                    # Find by type
                    text_version = next(
                        (tv for tv in data["textVersions"] if version.lower() in tv.get("type", "").lower()),
                        data["textVersions"][0]
                    )
                
                # Get the URL for the requested format
                formats = text_version.get("formats", [])
                
                if format_type == "text":
                    # Prefer "Formatted Text" (HTML), fallback to XML
                    text_format = next(
                        (f for f in formats if f.get("type") == "Formatted Text"),
                        next((f for f in formats if "XML" in f.get("type", "")), None)
                    )
                elif format_type == "xml":
                    text_format = next(
                        (f for f in formats if "XML" in f.get("type", "")),
                        None
                    )
                elif format_type == "pdf":
                    text_format = next(
                        (f for f in formats if f.get("type") == "PDF"),
                        None
                    )
                else:
                    text_format = formats[0] if formats else None
                
                if text_format and "url" in text_format:
                    text_url = text_format["url"]
                    return self._fetch_text_from_url(text_url, format_type)
            
            return None
            
        except requests.exceptions.RequestException as e:
            print(f"Error fetching bill text: {e}")
            return None
    
    def _fetch_text_from_url(self, url: str, format_type: str = "text") -> Optional[str]:
        """
        Fetch text content from a URL.
        
        Args:
            url: URL to fetch from
            format_type: Format type ("text", "xml", "pdf")
        
        Returns:
            Text content as string, or None if error
        """
        try:
            response = requests.get(url)
            response.raise_for_status()
            
            if format_type == "pdf":
                # For PDF, we'd need to extract text, but for now return None
                # User should use PDF extractor for PDFs
                print("PDF format detected. Consider using PDFExtractor for PDF files.")
                return None
            
            # For HTML and XML, extract text content
            content = response.text
            
            # If it's HTML, try to extract text from HTML tags
            if format_type == "text" and ("<html" in content.lower() or "<body" in content.lower()):
                try:
                    from bs4 import BeautifulSoup
                    soup = BeautifulSoup(content, 'html.parser')
                    # Remove script and style elements
                    for script in soup(["script", "style"]):
                        script.decompose()
                    # Get text and clean up whitespace
                    text = soup.get_text()
                    # Clean up excessive whitespace
                    lines = (line.strip() for line in text.splitlines())
                    chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
                    text = '\n'.join(chunk for chunk in chunks if chunk)
                    return text
                except ImportError:
                    # BeautifulSoup not available, return raw HTML
                    # spaCy can handle HTML but it's not ideal
                    pass
            
            return content
            
        except Exception as e:
            print(f"Error fetching text from URL: {e}")
            return None
    
    def search_bills(self, congress: int, query: Optional[str] = None, 
                    limit: int = 20) -> List[Dict]:
        """
        Search for bills.
        
        Args:
            congress: Congress number
            query: Optional search query
            limit: Maximum number of results
        
        Returns:
            List of bill dictionaries
        """
        url = f"{self.BASE_URL}/bill/{congress}"
        
        params = {
            "api_key": self.api_key,
            "limit": limit
        }
        
        if query:
            params["q"] = query
        
        try:
            response = requests.get(url, headers=self.headers, params=params)
            response.raise_for_status()
            
            data = response.json()
            return data.get("bills", [])
            
        except requests.exceptions.RequestException as e:
            print(f"Error searching bills: {e}")
            return []
    
    def get_bill_metadata(self, congress: int, bill_type: str, bill_number: int) -> Optional[Dict]:
        """
        Get bill metadata (title, summary, sponsors, etc.).
        
        Args:
            congress: Congress number
            bill_type: Type of bill (e.g., "hr", "s")
            bill_number: Bill number
        
        Returns:
            Bill metadata dictionary, or None if not found
        """
        url = f"{self.BASE_URL}/bill/{congress}/{bill_type}/{bill_number}"
        
        params = {
            "api_key": self.api_key
        }
        
        try:
            response = requests.get(url, headers=self.headers, params=params)
            response.raise_for_status()
            
            return response.json()
            
        except requests.exceptions.RequestException as e:
            print(f"Error fetching bill metadata: {e}")
            return None


def main():
    """Example usage of CongressAPI."""
    print("Congress API client initialized.")
    print("\nTo use:")
    print("  1. Get an API key from https://api.congress.gov/sign-up")
    print("  2. Set it as environment variable: export CONGRESS_API_KEY='your-key'")
    print("  3. Or pass it directly: api = CongressAPI(api_key='your-key')")
    print("\nExample:")
    print("  api = CongressAPI()")
    print("  text = api.get_bill_text(congress=118, bill_type='hr', bill_number=1)")


if __name__ == "__main__":
    main()

