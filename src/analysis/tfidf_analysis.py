"""
TF-IDF (Term Frequency-Inverse Document Frequency) Analysis

This module performs TF-IDF analysis on preprocessed bill documents
to identify important terms and measure document similarity.
"""

import json
import os
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import numpy as np
import re

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    print("Warning: Required libraries not installed. Install with: pip install scikit-learn")
    raise

# Legal boilerplate and filler words to filter out
LEGAL_STOP_WORDS = {
    'shall', 'include', 'includes', 'including', 'included',
    'section', 'sections', 'subsection', 'subsections',
    'paragraph', 'paragraphs', 'subparagraph', 'subparagraphs',
    'clause', 'clauses', 'subclause', 'subclauses',
    'act', 'acts', 'amendment', 'amendments',
    'congress', 'senate', 'house', 'representative', 'representatives',
    'senator', 'senators', 'bill', 'bills', 'resolution', 'resolutions',
    'title', 'titles', 'chapter', 'chapters', 'article', 'articles',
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
    'appropriate', 'date', 'head', 'day', 'days', 'u.s.', 'us', 'new', 'newly'
}


def filter_tokens_for_tfidf(tokens: List[str]) -> List[str]:
    """
    Filter out numbers, legal boilerplate words, and formatting artifacts from tokens for TF-IDF.
    
    Args:
        tokens: List of token strings
    
    Returns:
        Filtered list of tokens
    """
    filtered = []
    for token in tokens:
        # Skip if token is empty or whitespace
        if not token or not token.strip():
            continue
        
        # Remove leading/trailing whitespace
        token = token.strip()
        
        # Skip pure numbers (e.g., "2025", "123", "1.5")
        if re.match(r'^[\d.,]+$', token):
            continue
        
        # Skip numbers with slashes, dashes, or periods (e.g., "2022/1925", "2022-2025", "2022.1925")
        if re.match(r'^[\d./\-]+$', token):
            continue
        
        # Skip single letter tokens (e.g., "s", "a", "i")
        if len(token) == 1 and token.isalpha():
            continue
        
        # Skip single letter with period (e.g., "s.", "a.", "i.")
        if re.match(r'^[a-z]\.$', token.lower()):
            continue
        
        # Skip tokens that are just punctuation or special characters
        if re.match(r'^[^\w\s]+$', token):
            continue
        
        # Skip tokens with special Unicode characters and numbers (e.g., "ø15", "§1", "¶2")
        # This catches formatting artifacts
        if re.search(r'[^\w\s./\-]', token) and re.search(r'\d', token):
            # If it has both special chars and numbers, it's likely a formatting artifact
            continue
        
        # Skip if it's a legal boilerplate word
        if token.lower() in LEGAL_STOP_WORDS:
            continue
        
        # Skip very short tokens (less than 2 characters after filtering)
        if len(token) < 2:
            continue
        
        # Skip tokens that are mostly numbers with some letters (e.g., "2022a", "section2022")
        # But be more lenient - only filter obvious date patterns
        if re.match(r'^(19|20)\d{2}[a-z]*$', token.lower()):
            continue
        
        # Skip tokens that are mostly special characters (e.g., "u.s.c." might be okay, but "..." is not)
        # Allow some abbreviations with periods, but filter if it's mostly punctuation
        alpha_count = sum(1 for c in token if c.isalpha())
        if len(token) > 2 and alpha_count < len(token) * 0.5:
            # If less than 50% of characters are alphabetic, likely formatting
            continue
        
        filtered.append(token)
    
    return filtered


class TFIDFAnalyzer:
    """
    Performs TF-IDF analysis on preprocessed documents.
    """
    
    def __init__(self, max_features: int = 1000, min_df: int = 2, max_df: float = 0.95):
        """
        Initialize TF-IDF analyzer.
        
        Args:
            max_features: Maximum number of features (terms) to consider
            min_df: Minimum document frequency (ignore terms that appear in fewer documents)
            max_df: Maximum document frequency (ignore terms that appear in more than this fraction)
        """
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.vectorizer = None
        self.tfidf_matrix = None
        self.feature_names = None
    
    def load_documents_from_policy_area(self, policy_area: str, results_dir: str = "results") -> List[Tuple[str, str]]:
        """
        Load all documents (as token lists converted to strings) from a policy area directory.
        
        Args:
            policy_area: Name of the policy area directory
            results_dir: Base results directory
        
        Returns:
            List of tuples: (document_name, token_string)
        """
        policy_path = Path(results_dir) / policy_area
        
        if not policy_path.exists():
            print(f"Warning: Policy area directory not found: {policy_path}")
            return []
        
        documents = []
        
        # Find all JSON result files
        json_files = list(policy_path.glob("*_results.json"))
        
        for json_file in json_files:
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # Get document identifier
                bill_info = data.get("bill_info", {})
                doc_name = bill_info.get("bill_number", json_file.stem)
                
                # Get tokens from the results
                tokens = data.get("tokens", [])
                
                if tokens and len(tokens) > 0:
                    # Filter out legal stop words and numbers
                    filtered_tokens = filter_tokens_for_tfidf(tokens)
                    # Convert tokens list to space-separated string for TF-IDF
                    token_string = " ".join(filtered_tokens)
                    documents.append((doc_name, token_string))
                    print(f"  Loaded {doc_name}: {len(tokens):,} tokens (filtered to {len(filtered_tokens):,})")
                else:
                    print(f"  Warning: No tokens found in {json_file.name}")
            
            except Exception as e:
                print(f"  Error loading {json_file.name}: {e}")
        
        return documents
    
    def analyze_policy_area(self, policy_area: str, results_dir: str = "results",
                           output_dir: str = "tfidf_results") -> Dict:
        """
        Perform TF-IDF analysis on a policy area.
        
        Args:
            policy_area: Name of the policy area
            results_dir: Base results directory
            output_dir: Directory to save TF-IDF results
        
        Returns:
            Dictionary with analysis results
        """
        print(f"\n{'='*70}")
        print(f"TF-IDF Analysis: {policy_area.upper()}")
        print(f"{'='*70}")
        
        # Load documents
        print(f"\n1. Loading documents from {policy_area}...")
        documents = self.load_documents_from_policy_area(policy_area, results_dir)
        
        if len(documents) < 1:
            print(f"  Warning: No documents found in {policy_area}")
            return None
        
        print(f"  ✓ Loaded {len(documents)} documents")
        
        # Prepare texts for TF-IDF
        print(f"\n2. Preparing texts for TF-IDF...")
        doc_names = [name for name, _ in documents]
        doc_texts = [text for _, text in documents]
        
        # Initialize and fit TF-IDF vectorizer
        print(f"\n3. Computing TF-IDF matrix...")
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            min_df=self.min_df,
            max_df=self.max_df,
            lowercase=False,  # Tokens are already lowercase
            token_pattern=r'\S+',  # Match any non-whitespace sequence
            ngram_range=(1, 1)  # Unigrams only (tokens are already processed)
        )
        
        try:
            self.tfidf_matrix = self.vectorizer.fit_transform(doc_texts)
            self.feature_names = self.vectorizer.get_feature_names_out()
            print(f"  ✓ TF-IDF matrix computed: {self.tfidf_matrix.shape[0]} documents × {self.tfidf_matrix.shape[1]} features")
        except Exception as e:
            print(f"  ✗ Error computing TF-IDF: {e}")
            return None
        
        # Get top terms for each document
        print(f"\n4. Extracting top terms for each document...")
        document_top_terms = self._get_top_terms_per_document(doc_names, top_n=20)
        
        # Calculate document similarities
        print(f"\n5. Calculating document similarities...")
        similarity_matrix = cosine_similarity(self.tfidf_matrix)
        
        # Get most similar documents for each document
        most_similar = self._get_most_similar_documents(doc_names, similarity_matrix, top_n=5)
        
        # Save results
        print(f"\n6. Saving results...")
        results = self._save_results(
            policy_area, doc_names, document_top_terms, 
            most_similar, similarity_matrix, output_dir
        )
        
        print(f"\n✓ Analysis complete for {policy_area}")
        
        return results
    
    def _get_top_terms_per_document(self, doc_names: List[str], top_n: int = 20) -> List[Dict]:
        """
        Get top TF-IDF terms for each document.
        
        Args:
            doc_names: List of document names
            top_n: Number of top terms to return per document
        
        Returns:
            List of dictionaries with document name and top terms
        """
        document_top_terms = []
        
        for i, doc_name in enumerate(doc_names):
            # Get TF-IDF scores for this document
            doc_scores = self.tfidf_matrix[i].toarray()[0]
            
            # Get indices of top terms
            top_indices = doc_scores.argsort()[-top_n:][::-1]
            
            # Get top terms with scores
            top_terms = []
            for idx in top_indices:
                if doc_scores[idx] > 0:  # Only include terms with non-zero scores
                    top_terms.append({
                        "term": self.feature_names[idx],
                        "tfidf_score": float(doc_scores[idx])
                    })
            
            document_top_terms.append({
                "document": doc_name,
                "top_terms": top_terms
            })
        
        return document_top_terms
    
    def _get_most_similar_documents(self, doc_names: List[str], 
                                   similarity_matrix: np.ndarray,
                                   top_n: int = 5) -> Dict[str, List[Dict]]:
        """
        Get most similar documents for each document.
        
        Args:
            doc_names: List of document names
            similarity_matrix: Cosine similarity matrix
            top_n: Number of most similar documents to return
        
        Returns:
            Dictionary mapping document names to list of similar documents
        """
        most_similar = {}
        
        for i, doc_name in enumerate(doc_names):
            # Get similarities for this document (excluding self)
            similarities = []
            for j, other_doc in enumerate(doc_names):
                if i != j:
                    similarities.append((other_doc, float(similarity_matrix[i, j])))
            
            # Sort by similarity (descending) and take top N
            similarities.sort(key=lambda x: x[1], reverse=True)
            
            most_similar[doc_name] = [
                {"document": sim_doc, "similarity": sim_score}
                for sim_doc, sim_score in similarities[:top_n]
            ]
        
        return most_similar
    
    def _save_results(self, policy_area: str, doc_names: List[str],
                     document_top_terms: List[Dict],
                     most_similar: Dict[str, List[Dict]],
                     similarity_matrix: np.ndarray,
                     output_dir: str) -> Dict:
        """
        Save TF-IDF analysis results to files.
        
        Args:
            policy_area: Policy area name
            doc_names: List of document names
            document_top_terms: Top terms for each document
            most_similar: Most similar documents for each document
            similarity_matrix: Similarity matrix
            output_dir: Output directory
        
        Returns:
            Results dictionary
        """
        # Create output directory
        output_path = Path(output_dir) / policy_area
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Create results dictionary
        results = {
            "policy_area": policy_area,
            "num_documents": len(doc_names),
            "vocabulary_size": len(self.feature_names),
            "document_top_terms": document_top_terms,
            "most_similar_documents": most_similar,
            "average_similarity": float(np.mean(similarity_matrix[similarity_matrix != 1.0]))
        }
        
        # Save JSON
        json_path = output_path / "tfidf_results.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        # Save matrix info
        matrix_info_path = output_path / "tfidf_matrix_info.txt"
        with open(matrix_info_path, 'w', encoding='utf-8') as f:
            f.write("TF-IDF Matrix Information\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Policy Area: {policy_area}\n")
            f.write(f"Number of Documents: {len(doc_names)}\n")
            f.write(f"Vocabulary Size: {len(self.feature_names)}\n")
            f.write(f"Matrix Shape: {self.tfidf_matrix.shape}\n")
            f.write(f"Average Similarity: {results['average_similarity']:.4f}\n")
        
        # Save human-readable summary
        summary_path = output_path / "tfidf_summary.txt"
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write(f"TF-IDF ANALYSIS RESULTS: {policy_area.upper()}\n")
            f.write("=" * 80 + "\n\n")
            
            f.write(f"Number of Documents: {len(doc_names)}\n")
            f.write(f"Vocabulary Size: {len(self.feature_names)}\n")
            f.write(f"Average Similarity: {results['average_similarity']:.4f}\n\n")
            
            f.write("-" * 80 + "\n")
            f.write("TOP TERMS FOR EACH DOCUMENT\n")
            f.write("-" * 80 + "\n\n")
            
            for doc_info in document_top_terms:
                f.write(f"{doc_info['document']}:\n")
                for term_info in doc_info['top_terms'][:10]:  # Top 10 terms
                    f.write(f"  {term_info['term']:30s} (TF-IDF: {term_info['tfidf_score']:.4f})\n")
                f.write("\n")
            
            f.write("-" * 80 + "\n")
            f.write("MOST SIMILAR DOCUMENTS\n")
            f.write("-" * 80 + "\n\n")
            
            for doc_name, similar_docs in most_similar.items():
                f.write(f"{doc_name}:\n")
                for i, sim_info in enumerate(similar_docs, 1):
                    f.write(f"  {i}. {sim_info['document']:60s} (similarity: {sim_info['similarity']:.4f})\n")
                f.write("\n")
        
        print(f"  ✓ Results saved to: {output_path}/")
        print(f"    - tfidf_results.json")
        print(f"    - tfidf_summary.txt")
        print(f"    - tfidf_matrix_info.txt")
        
        return results


def main():
    """Run TF-IDF analysis on all policy areas."""
    print("=" * 70)
    print("TF-IDF ANALYSIS")
    print("=" * 70)
    
    # Policy areas to analyze
    policy_areas = [
        "antitrust",
        "national_security",
        "safety_security",
        "industrial_policy",
        "public_interest"
    ]
    
    # Initialize analyzer
    analyzer = TFIDFAnalyzer(max_features=1000, min_df=2, max_df=0.95)
    
    all_results = {}
    
    # Analyze each policy area
    for policy_area in policy_areas:
        try:
            results = analyzer.analyze_policy_area(
                policy_area=policy_area,
                results_dir="results",
                output_dir="tfidf_results"
            )
            if results:
                all_results[policy_area] = results
        except Exception as e:
            print(f"\n✗ Error analyzing {policy_area}: {e}")
            import traceback
            traceback.print_exc()
    
    # Summary
    print("\n" + "=" * 70)
    print("ANALYSIS SUMMARY")
    print("=" * 70)
    
    for policy_area, results in all_results.items():
        print(f"\n{policy_area.upper()}:")
        print(f"  Documents: {results['num_documents']}")
        print(f"  Vocabulary Size: {results['vocabulary_size']}")
        print(f"  Average Similarity: {results['average_similarity']:.4f}")
    
    print("\n" + "=" * 70)
    print("All results saved to: tfidf_results/<policy_area>/")
    print("=" * 70)


if __name__ == "__main__":
    main()
