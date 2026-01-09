"""
Preprocessing script for government bill data using spaCy.

This script tokenizes bill text, removes stop words, and provides
cleaned tokens ready for further analysis.
"""

import spacy
from typing import List, Optional
import re

# Legal boilerplate and filler words to filter out
LEGAL_STOP_WORDS = {
    'shall', 'include', 'includes', 'including', 'included',
    'section', 'sections', 'subsection', 'subsections', 'sec', 'secs',
    'paragraph', 'paragraphs', 'subparagraph', 'subparagraphs', 'para', 'paras',
    'clause', 'clauses', 'subclause', 'subclauses',
    'act', 'acts', 'amendment', 'amendments', 'amend', 'insert', 'delete', 'strike', 'redesignate',
    'congress', 'senate', 'house', 'representative', 'representatives',
    'senator', 'senators', 'bill', 'bills', 'resolution', 'resolutions',
    'title', 'titles', 'chapter', 'chapters', 'article', 'articles', 'art',
    'part', 'parts', 'division', 'divisions',
    'may', 'must', 'will', 'would', 'should', 'could',
    'herein', 'hereof', 'hereto', 'hereunder', 'thereof', 'thereto',
    'pursuant', 'according', 'provided', 'provide', 'provides', 
    'provision', 'provisions', 'notwithstanding', 'therefor', 'therefore',
    'person', 'united', 'states', 'end',
    'core', 'amended', 'document', 'undertaking',
    'cover', 'user',
    'feb', 'far', 'ii', 'and/or', 'appendix',
    'notification', 'preliminary', 'finding', 'findings', 'request', 'submission',
    'confidential', 'decision', 'notice', 'order', 'mandate', 'report', 'opinion',
    'assessment', 'review', 'investigation', 'inquiry', 'proceeding', 'proceedings',
    'enforcement', 'compliance', 'determination', 'consultation',
    'commission', 'union', 'european', 'member', 'state', 'recital', 'en',
    'addressee', 'implementing', 'delegated', 'annex', 'regulation',
    'deem', 'lay', 'ensure', 'time',
    'mean', 'concern', 'submit', 'file', 'files', 'submitted', 'submission',
    'appropriate', 'date', 'head', 'day', 'days', 'u.s.', 'us', 'new', 'newly',
    # Month names (full and abbreviated)
    'january', 'february', 'march', 'april', 'may', 'june',
    'july', 'august', 'september', 'october', 'november', 'december',
    'jan', 'mar', 'apr', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec',
    # AI-specific terms (not distinctive across AI policy bills)
    'ai', 'artificial', 'intelligence', 'machine', 'learning',
    'algorithm', 'algorithmic', 'algorithms',
    # Common generic terms that appear everywhere
    'system', 'systems', 'technology', 'technologies',
    'model', 'models', 'datum', 'data',
    # Administrative/organizational terms (not distinctive)
    'eu', 'secretary', 'director', 'department', 'grand',
    # Generic terms (not distinctive)
    'force', 'element'
}


class BillPreprocessor:
    """
    Preprocessor for government bill text using spaCy.
    
    Handles tokenization, stop word removal, and text cleaning.
    """
    
    def __init__(self, model_name: str = "en_core_web_sm", custom_stop_words: Optional[List[str]] = None, max_length: int = 10_000_000):
        """
        Initialize the preprocessor with a spaCy model.
        
        Args:
            model_name: Name of the spaCy model to use (default: "en_core_web_sm")
            custom_stop_words: Additional stop words to remove (e.g., legal terms)
            max_length: Maximum text length for spaCy (default: 10M characters)
        """
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            raise OSError(
                f"spaCy model '{model_name}' not found. "
                f"Install it with: python -m spacy download {model_name}"
            )
        
        # Increase max_length to handle very long bills
        self.nlp.max_length = max_length
        
        # Add custom stop words if provided
        if custom_stop_words:
            for word in custom_stop_words:
                self.nlp.vocab[word.lower()].is_stop = True
    
    def preprocess(self, text: str, 
                   remove_stop_words: bool = True,
                   remove_punctuation: bool = True,
                   lowercase: bool = True,
                   min_length: int = 2,
                   lemmatize: bool = True) -> List[str]:
        """
        Preprocess a single bill's text.
        
        Args:
            text: Raw bill text to preprocess
            remove_stop_words: Whether to remove stop words
            remove_punctuation: Whether to remove punctuation-only tokens
            lowercase: Whether to convert tokens to lowercase
            min_length: Minimum token length to keep
            lemmatize: Whether to lemmatize tokens (convert to base form)
        
        Returns:
            List of preprocessed tokens
        """
        if not text or not text.strip():
            return []
        
        # Process text with spaCy
        # For very long texts, process in chunks if needed
        if len(text) > self.nlp.max_length:
            # Process in chunks and combine results
            chunk_size = self.nlp.max_length - 1000  # Leave some buffer
            tokens = []
            for i in range(0, len(text), chunk_size):
                chunk = text[i:i + chunk_size]
                doc = self.nlp(chunk)
                chunk_tokens = self._extract_tokens_from_doc(
                    doc, remove_stop_words, remove_punctuation, 
                    lowercase, min_length, lemmatize
                )
                tokens.extend(chunk_tokens)
            return tokens
        
        doc = self.nlp(text)
        return self._extract_tokens_from_doc(
            doc, remove_stop_words, remove_punctuation,
            lowercase, min_length, lemmatize
        )
    
    def _extract_tokens_from_doc(self, doc, remove_stop_words, remove_punctuation,
                                  lowercase, min_length, lemmatize):
        """Helper method to extract tokens from a spaCy doc."""
        tokens = []
        for token in doc:
            # Skip if it's a stop word and we're removing them
            if remove_stop_words and token.is_stop:
                continue
            
            # Skip if it's punctuation and we're removing it
            if remove_punctuation and token.is_punct:
                continue
            
            # Skip if it's whitespace
            if token.is_space:
                continue
            
            # Skip if token is too short
            if len(token.text) < min_length:
                continue
            
            # Get the processed token
            if lemmatize:
                processed_token = token.lemma_.strip()
            else:
                processed_token = token.text.strip()
            
            # Apply lowercase if requested
            if lowercase:
                processed_token = processed_token.lower()
            
            # Skip if empty after processing
            if not processed_token:
                continue
            
            # Filter out legal stop words
            if processed_token in LEGAL_STOP_WORDS:
                continue
            
            # Filter out pure numbers and dates (e.g., "2022", "2022/1925", "09/12/2022")
            if re.match(r'^[\d./\-]+$', processed_token):
                continue
            
            # Filter out tokens with parentheses and numbers (e.g., "8(3", "ares(2022)8573176")
            if '(' in processed_token or ')' in processed_token:
                continue
            
            # Filter out placeholder tokens (e.g., "xxx", "yyy", "zzz")
            if re.match(r'^([xyz])\1+$', processed_token, re.IGNORECASE):
                continue
            
            # Filter out tokens that are mostly numbers with few letters
            # (e.g., "2022a", "14th", but keep meaningful words like "section2")
            if re.match(r'^\d+[a-z]{0,2}$', processed_token):
                continue
            
            # Filter out tokens starting with letters but dominated by numbers
            # (e.g., "ares8573176") - if >50% digits, likely a code
            if len(processed_token) > 3:
                digit_ratio = sum(c.isdigit() for c in processed_token) / len(processed_token)
                if digit_ratio > 0.5:
                    continue
            
            # Filter out single characters and very short tokens (unless they're common words)
            if len(processed_token) < 2:
                continue
            
            # Only keep tokens that are purely alphabetic at this point
            if not processed_token.isalpha():
                continue
            
            tokens.append(processed_token)
        
        return tokens
    
    def preprocess_batch(self, texts: List[str], **kwargs) -> List[List[str]]:
        """
        Preprocess multiple bills in batch.
        
        Args:
            texts: List of bill texts to preprocess
            **kwargs: Additional arguments passed to preprocess()
        
        Returns:
            List of token lists, one per bill
        """
        return [self.preprocess(text, **kwargs) for text in texts]
    
    def get_phrases(self, text: str, min_count: int = 2, max_length: int = 3) -> List[str]:
        """
        Extract noun phrases from bill text.
        
        Args:
            text: Raw bill text
            min_count: Minimum number of words in a phrase
            max_length: Maximum number of words in a phrase
        
        Returns:
            List of noun phrases
        """
        if not text or not text.strip():
            return []
        
        # For very long texts, process in chunks
        if len(text) > self.nlp.max_length:
            chunk_size = self.nlp.max_length - 1000
            phrases = []
            for i in range(0, len(text), chunk_size):
                chunk = text[i:i + chunk_size]
                doc = self.nlp(chunk)
                chunk_phrases = self._extract_phrases_from_doc(doc, min_count, max_length)
                phrases.extend(chunk_phrases)
            return phrases
        
        doc = self.nlp(text)
        return self._extract_phrases_from_doc(doc, min_count, max_length)
    
    def _extract_phrases_from_doc(self, doc, min_count: int, max_length: int) -> List[str]:
        """Helper method to extract phrases from a spaCy doc."""
        phrases = []
        for chunk in doc.noun_chunks:
            # Filter out stop words from phrases
            phrase_tokens = [
                token.lemma_.lower() 
                for token in chunk 
                if not token.is_stop and not token.is_punct
            ]
            
            if min_count <= len(phrase_tokens) <= max_length:
                phrase = " ".join(phrase_tokens)
                if phrase:
                    phrases.append(phrase)
        
        return phrases


def main():
    """
    Example usage of the BillPreprocessor.
    """
    # Example bill text
    sample_bill_text = """
    AN ACT to amend the Public Health Service Act to establish a program 
    of grants to States for the development and implementation of 
    comprehensive tobacco control programs to reduce youth use of tobacco 
    products and to reduce the incidence of diseases associated with 
    tobacco use, and for other purposes.
    
    Be it enacted by the Senate and House of Representatives of the 
    United States of America in Congress assembled,
    
    SECTION 1. SHORT TITLE.
    This Act may be cited as the "Tobacco Control Act of 2024".
    """
    
    print("Initializing preprocessor...")
    preprocessor = BillPreprocessor()
    
    print("\nPreprocessing bill text...")
    tokens = preprocessor.preprocess(sample_bill_text)
    
    print(f"\nTokens ({len(tokens)} total):")
    print(tokens[:20])  # Show first 20 tokens
    
    print("\n\nExtracting phrases...")
    phrases = preprocessor.get_phrases(sample_bill_text)
    print(f"\nPhrases ({len(phrases)} total):")
    print(phrases[:10])  # Show first 10 phrases


if __name__ == "__main__":
    main()

