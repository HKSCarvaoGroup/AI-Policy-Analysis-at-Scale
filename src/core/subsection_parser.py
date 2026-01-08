"""
Subsection Parser for Legislative Bills

This module parses bills into subsections and sections, following the approach
from "Learning Bill Similarity with Annotated and Augmented Corpora" paper.

Subsections are the smallest semantic unit in bills - self-contained policy ideas
that are grammatically complete.
"""

import re
from typing import List, Dict, Tuple, Optional
from pathlib import Path


class SubsectionParser:
    """
    Parser for extracting subsections and sections from legislative bills.
    
    Based on the paper's approach where subsections are:
    - At least a sentence and grammatically complete
    - Self-sufficient units in bills
    - The smallest common unit of legislation
    """
    
    def __init__(self, min_subsection_length: int = 30, filter_boilerplate: bool = True):
        """
        Initialize subsection parser.
        
        Args:
            min_subsection_length: Minimum words in a subsection (default: 30)
                                   Subsections shorter than this are excluded
            filter_boilerplate: Whether to filter out boilerplate subsections (default: True)
                               Filters common administrative sections like "Effective Date", "Definitions", etc.
        """
        self.min_subsection_length = min_subsection_length
        self.filter_boilerplate = filter_boilerplate
        
        # Patterns for identifying subsections and sections
        # Common patterns: (a), (b), (1), (2), (A), (B), etc.
        self.subsection_patterns = [
            # Letter subsections: (a), (b), (c), etc.
            r'^\([a-z]\)\s+',
            # Number subsections: (1), (2), (3), etc.
            r'^\(\d+\)\s+',
            # Letter subsections: (A), (B), (C), etc.
            r'^\([A-Z]\)\s+',
            # Roman numeral subsections: (i), (ii), (iii), etc.
            r'^\([ivxlcdm]+\)\s+',
            # Number-letter combinations: (1)(A), (2)(B), etc.
            r'^\(\d+\)\([A-Z]\)\s+',
        ]
        
        # Patterns for section headers
        self.section_patterns = [
            # Section headers: "SEC. 1.", "Section 1.", "§ 1."
            r'^(?:SEC\.|Section|§)\s+\d+[A-Z]?\.?\s+',
            # Title headers: "TITLE I", "TITLE 1"
            r'^TITLE\s+[IVX\d]+\s*',
            # Chapter headers: "CHAPTER 1", "Chapter 1"
            r'^CHAPTER\s+\d+\s*',
        ]
        
        # Compile patterns
        self.subsection_regex = re.compile('|'.join(self.subsection_patterns), re.IGNORECASE | re.MULTILINE)
        self.section_regex = re.compile('|'.join(self.section_patterns), re.IGNORECASE | re.MULTILINE)
    
    def parse_bill(self, bill_text: str) -> Dict[str, List[Dict[str, str]]]:
        """
        Parse a bill into sections and subsections.
        
        Args:
            bill_text: Raw bill text
        
        Returns:
            Dictionary with:
            - 'sections': List of section dicts with 'title', 'text', 'subsections'
            - 'subsections': List of all subsections with 'section_title', 'subsection_id', 'text'
        """
        # Split into lines for processing
        lines = bill_text.split('\n')
        
        sections = []
        all_subsections = []
        current_section = None
        current_subsection = None
        current_text = []
        
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            
            # Check if this is a section header
            section_match = self.section_regex.match(line)
            if section_match:
                # Save previous section if exists
                if current_section:
                    if current_subsection:
                        # Save current subsection
                        subsection_text = '\n'.join(current_text).strip()
                        if self._is_valid_subsection(subsection_text):
                            current_section['subsections'].append({
                                'id': current_subsection,
                                'text': subsection_text
                            })
                            all_subsections.append({
                                'section_title': current_section['title'],
                                'subsection_id': current_subsection,
                                'text': subsection_text
                            })
                        current_text = []
                        current_subsection = None
                    
                    sections.append(current_section)
                
                # Start new section
                current_section = {
                    'title': line,
                    'text': '',
                    'subsections': []
                }
                current_text = []
                i += 1
                continue
            
            # Check if this is a subsection marker
            subsection_match = self.subsection_regex.match(line)
            if subsection_match:
                # Save previous subsection if exists
                if current_subsection:
                    subsection_text = '\n'.join(current_text).strip()
                    if self._is_valid_subsection(subsection_text):
                        if current_section:
                            current_section['subsections'].append({
                                'id': current_subsection,
                                'text': subsection_text
                            })
                            all_subsections.append({
                                'section_title': current_section['title'] if current_section else 'No Section',
                                'subsection_id': current_subsection,
                                'text': subsection_text
                            })
                
                # Extract subsection ID
                subsection_id = subsection_match.group(0).strip()
                current_subsection = subsection_id
                # Get text after the marker
                remaining_text = line[len(subsection_match.group(0)):].strip()
                current_text = [remaining_text] if remaining_text else []
                i += 1
                continue
            
            # Regular text line
            if line:
                current_text.append(line)
                if current_section:
                    current_section['text'] += line + '\n'
            
            i += 1
        
        # Save final section and subsection
        if current_subsection:
            subsection_text = '\n'.join(current_text).strip()
            if self._is_valid_subsection(subsection_text):
                if current_section:
                    current_section['subsections'].append({
                        'id': current_subsection,
                        'text': subsection_text
                    })
                    all_subsections.append({
                        'section_title': current_section['title'] if current_section else 'No Section',
                        'subsection_id': current_subsection,
                        'text': subsection_text
                    })
        
        if current_section:
            sections.append(current_section)
        
        # If no sections found, treat entire bill as one section
        if not sections:
            # Try to split by paragraphs as fallback
            paragraphs = self._split_by_paragraphs(bill_text)
            sections = [{
                'title': 'Entire Bill',
                'text': bill_text,
                'subsections': [{'id': f'para_{i}', 'text': para} for i, para in enumerate(paragraphs) if self._is_valid_subsection(para)]
            }]
            all_subsections = [
                {
                    'section_title': 'Entire Bill',
                    'subsection_id': f'para_{i}',
                    'text': para
                }
                for i, para in enumerate(paragraphs) if self._is_valid_subsection(para)
            ]
        
        return {
            'sections': sections,
            'subsections': all_subsections
        }
    
    def _is_valid_subsection(self, text: str) -> bool:
        """
        Check if a subsection text is valid (not too short, not boilerplate).
        
        Args:
            text: Subsection text
        
        Returns:
            True if valid, False otherwise
        """
        if not text or not text.strip():
            return False
        
        # Check minimum length (word count)
        words = text.split()
        if len(words) < self.min_subsection_length:
            return False
        
        # Filter out common boilerplate patterns (if enabled)
        # Based on Table 13: Common boilerplate subsection titles
        if self.filter_boilerplate:
            boilerplate_patterns = [
                r'^Effective Date',
                r'^Authorization of Appropriations',
                r'^Vacancies',
                r'^Termination',
                r'^Table of Contents',
                r'^Short Title',
                r'^Reference',
                r'^Sunset',
                r'^Appropriation',
                r'^Severability',
                r'^Matching Requirement',
                r'^Definitions',
                # Additional common boilerplate
                r'^Conforming Amendment',
                r'^Clerical Amendment',
                r'^Applicability',
                r'^Rule of Construction',
                r'^Savings Provision',
                r'^Funding',
                r'^Budget',
                r'^Authorization',
                r'^Repeal',
            ]
            
            first_line = text.split('\n')[0].strip()
            for pattern in boilerplate_patterns:
                if re.match(pattern, first_line, re.IGNORECASE):
                    return False
        
        return True
    
    def _split_by_paragraphs(self, text: str) -> List[str]:
        """
        Fallback: Split text by paragraphs (double newlines).
        
        Args:
            text: Bill text
        
        Returns:
            List of paragraph texts
        """
        paragraphs = re.split(r'\n\s*\n+', text)
        return [p.strip() for p in paragraphs if p.strip()]
    
    def get_subsections_only(self, bill_text: str) -> List[str]:
        """
        Get just the subsection texts (simplified interface).
        
        Args:
            bill_text: Raw bill text
        
        Returns:
            List of subsection text strings
        """
        parsed = self.parse_bill(bill_text)
        return [sub['text'] for sub in parsed['subsections']]


def parse_bill_file(file_path: Path) -> Dict[str, List[Dict[str, str]]]:
    """
    Convenience function to parse a bill from a file.
    
    Args:
        file_path: Path to bill text file
    
    Returns:
        Parsed bill structure
    """
    parser = SubsectionParser()
    with open(file_path, 'r', encoding='utf-8') as f:
        bill_text = f.read()
    return parser.parse_bill(bill_text)


if __name__ == "__main__":
    # Test the parser
    parser = SubsectionParser()
    
    # Example bill text
    test_text = """
    SEC. 1. SHORT TITLE.
    
    This Act may be cited as the "Test Act".
    
    SEC. 2. DEFINITIONS.
    
    (a) In this Act, the term "test" means a test.
    
    (b) The term "example" means an example.
    
    SEC. 3. PROVISIONS.
    
    (a) General Rule. This is a general rule.
    
    (b) Exceptions. There are exceptions to this rule.
    
    (1) First exception
    (2) Second exception
    """
    
    result = parser.parse_bill(test_text)
    print(f"Found {len(result['sections'])} sections")
    print(f"Found {len(result['subsections'])} subsections")
    
    for i, sub in enumerate(result['subsections'][:3]):
        print(f"\nSubsection {i+1}:")
        print(f"  Section: {sub['section_title']}")
        print(f"  ID: {sub['subsection_id']}")
        print(f"  Text: {sub['text'][:100]}...")






