"""
LDA (Latent Dirichlet Allocation) Topic Modeling Analysis

This module performs LDA topic modeling on preprocessed bill documents
organized by policy area.
"""

import json
import os
import re
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import numpy as np

try:
    from gensim import corpora, models
    from gensim.models import CoherenceModel
    import pyLDAvis
    import pyLDAvis.gensim_models as gensimvis
except ImportError as e:
    print(f"Warning: Required libraries not installed. Install with: pip install gensim pyldavis")
    print(f"Error: {e}")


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
    'pursuant', 'pursuant to', 'according', 'according to',
    'provided', 'provide', 'provides', 'provision', 'provisions',
    'pursuant', 'notwithstanding', 'therefor', 'therefore',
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


def filter_tokens(tokens: List[str]) -> List[str]:
    """
    Filter out numbers, legal boilerplate words, and formatting artifacts from tokens.
    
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


class LDAAnalyzer:
    """
    Performs LDA topic modeling analysis on preprocessed documents.
    """
    
    def __init__(self, num_topics: int = 5, passes: int = 10, random_state: int = 42):
        """
        Initialize LDA analyzer.
        
        Args:
            num_topics: Number of topics to extract (default: 5)
            passes: Number of passes through the corpus during training (default: 10)
            random_state: Random seed for reproducibility (default: 42)
        """
        self.num_topics = num_topics
        self.passes = passes
        self.random_state = random_state
        self.models = {}
        self.corpora = {}
        self.dictionaries = {}
        self.documents = {}
    
    def load_documents_from_policy_area(self, policy_area: str, results_dir: str = "results") -> List[Tuple[str, List[str]]]:
        """
        Load all documents (tokens) from a policy area directory.
        
        Args:
            policy_area: Name of the policy area directory (e.g., "antitrust")
            results_dir: Base results directory (default: "results")
        
        Returns:
            List of tuples: (document_name, tokens)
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
                
                # Get tokens
                tokens = data.get("tokens", [])
                
                if tokens:
                    # Filter out numbers and legal boilerplate words
                    filtered_tokens = filter_tokens(tokens)
                    documents.append((doc_name, filtered_tokens))
                    print(f"  Loaded {doc_name}: {len(tokens)} tokens (filtered to {len(filtered_tokens)})")
                else:
                    print(f"  Warning: No tokens found in {json_file.name}")
            
            except Exception as e:
                print(f"  Error loading {json_file.name}: {e}")
        
        return documents
    
    def prepare_corpus(self, documents: List[Tuple[str, List[str]]]) -> Tuple[List[List[str]], corpora.Dictionary, List[List[Tuple[int, int]]]]:
        """
        Prepare corpus for LDA analysis.
        
        Args:
            documents: List of (document_name, tokens) tuples
        
        Returns:
            Tuple of (tokenized_docs, dictionary, corpus)
        """
        # Extract just the token lists
        tokenized_docs = [tokens for _, tokens in documents]
        
        # Create dictionary
        dictionary = corpora.Dictionary(tokenized_docs)
        
        # Filter extremes (remove very rare and very common words)
        # Adjust parameters based on number of documents
        num_docs = len(documents)
        if num_docs <= 2:
            # For very few documents, be less aggressive with filtering
            dictionary.filter_extremes(no_below=1, no_above=0.95)
        else:
            dictionary.filter_extremes(no_below=2, no_above=0.8)
        
        # Create corpus (bag of words)
        corpus = [dictionary.doc2bow(doc) for doc in tokenized_docs]
        
        return tokenized_docs, dictionary, corpus
    
    def train_lda_model(self, corpus: List[List[Tuple[int, int]]], 
                       dictionary: corpora.Dictionary,
                       policy_area: str) -> models.LdaModel:
        """
        Train an LDA model on the corpus.
        
        Args:
            corpus: Bag of words corpus
            dictionary: Gensim dictionary
            policy_area: Name of policy area (for logging)
        
        Returns:
            Trained LDA model
        """
        print(f"\nTraining LDA model for {policy_area}...")
        print(f"  Corpus size: {len(corpus)} documents")
        print(f"  Vocabulary size: {len(dictionary)}")
        print(f"  Number of topics: {self.num_topics}")
        print(f"  Passes: {self.passes}")
        
        # Train LDA model
        lda_model = models.LdaModel(
            corpus=corpus,
            id2word=dictionary,
            num_topics=self.num_topics,
            random_state=self.random_state,
            passes=self.passes,
            alpha='auto',
            per_word_topics=True
        )
        
        return lda_model
    
    def calculate_coherence(self, lda_model: models.LdaModel,
                          tokenized_docs: List[List[str]],
                          dictionary: corpora.Dictionary) -> float:
        """
        Calculate coherence score for the LDA model.
        
        Args:
            lda_model: Trained LDA model
            tokenized_docs: Tokenized documents
            dictionary: Gensim dictionary
        
        Returns:
            Coherence score
        """
        coherence_model = CoherenceModel(
            model=lda_model,
            texts=tokenized_docs,
            dictionary=dictionary,
            coherence='c_v'
        )
        return coherence_model.get_coherence()
    
    def analyze_policy_area(self, policy_area: str, results_dir: str = "results",
                           output_dir: str = "lda_results") -> Dict:
        """
        Perform complete LDA analysis on a policy area.
        
        Args:
            policy_area: Name of the policy area
            results_dir: Base results directory
            output_dir: Directory to save LDA results
        
        Returns:
            Dictionary with analysis results
        """
        print(f"\n{'='*70}")
        print(f"LDA Analysis: {policy_area.upper()}")
        print(f"{'='*70}")
        
        # Load documents
        print(f"\n1. Loading documents from {policy_area}...")
        documents = self.load_documents_from_policy_area(policy_area, results_dir)
        
        if len(documents) < 2:
            print(f"  Warning: Need at least 2 documents for LDA. Found {len(documents)}")
            return None
        
        print(f"  ✓ Loaded {len(documents)} documents")
        
        # Prepare corpus
        print(f"\n2. Preparing corpus...")
        tokenized_docs, dictionary, corpus = self.prepare_corpus(documents)
        
        if len(dictionary) == 0:
            print(f"  ✗ No common terms found after filtering. Skipping {policy_area}.")
            return None
        
        print(f"  ✓ Corpus prepared: {len(corpus)} documents, {len(dictionary)} unique terms")
        
        # Train model
        print(f"\n3. Training LDA model...")
        lda_model = self.train_lda_model(corpus, dictionary, policy_area)
        
        # Calculate coherence
        print(f"\n4. Calculating coherence score...")
        coherence = self.calculate_coherence(lda_model, tokenized_docs, dictionary)
        print(f"  ✓ Coherence score: {coherence:.4f}")
        
        # Extract topics
        print(f"\n5. Extracting topics...")
        topics = lda_model.print_topics(num_words=10)
        
        # Get document-topic distributions
        doc_topic_distributions = []
        for i, doc_bow in enumerate(corpus):
            doc_topics = lda_model.get_document_topics(doc_bow)
            # Convert numpy float32 to Python float for JSON serialization
            doc_topic_distributions.append({
                "document": documents[i][0],
                "topic_distribution": {int(topic_id): float(prob) for topic_id, prob in doc_topics}
            })
        
        # Store for later use
        self.models[policy_area] = lda_model
        self.corpora[policy_area] = corpus
        self.dictionaries[policy_area] = dictionary
        self.documents[policy_area] = documents
        
        # Save results
        print(f"\n6. Saving results...")
        results = self._save_results(
            policy_area, lda_model, topics, coherence,
            doc_topic_distributions, dictionary, output_dir
        )
        
        print(f"\n✓ Analysis complete for {policy_area}")
        
        return results
    
    def _save_results(self, policy_area: str, lda_model: models.LdaModel,
                     topics: List[Tuple[int, str]], coherence: float,
                     doc_topic_distributions: List[Dict],
                     dictionary: corpora.Dictionary,
                     output_dir: str) -> Dict:
        """
        Save LDA analysis results to files.
        
        Args:
            policy_area: Policy area name
            lda_model: Trained LDA model
            topics: List of topics
            coherence: Coherence score
            doc_topic_distributions: Document-topic distributions
            dictionary: Gensim dictionary
            output_dir: Output directory
        
        Returns:
            Results dictionary
        """
        # Create output directory
        output_path = Path(output_dir) / policy_area
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Prepare topics data
        topics_data = []
        for topic_num, topic_words in topics:
            # Parse topic words (format: "0.123*word1 + 0.456*word2 + ...")
            words = []
            for word_weight in topic_words.split(" + "):
                try:
                    weight, word = word_weight.split("*")
                    words.append({
                        "word": word.strip('"'),
                        "weight": float(weight.strip())
                    })
                except:
                    pass
            
            topics_data.append({
                "topic_id": int(topic_num),
                "words": words,
                "raw": topic_words
            })
        
        # Create results dictionary
        results = {
            "policy_area": policy_area,
            "num_topics": self.num_topics,
            "num_documents": len(doc_topic_distributions),
            "vocabulary_size": len(dictionary),
            "coherence_score": coherence,
            "topics": topics_data,
            "document_topic_distributions": doc_topic_distributions
        }
        
        # Save JSON
        json_path = output_path / "lda_results.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        # Save human-readable summary
        summary_path = output_path / "lda_summary.txt"
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write(f"LDA TOPIC MODELING RESULTS: {policy_area.upper()}\n")
            f.write("=" * 80 + "\n\n")
            
            f.write(f"Number of Topics: {self.num_topics}\n")
            f.write(f"Number of Documents: {len(doc_topic_distributions)}\n")
            f.write(f"Vocabulary Size: {len(dictionary)}\n")
            f.write(f"Coherence Score: {coherence:.4f}\n\n")
            
            f.write("-" * 80 + "\n")
            f.write("TOPICS\n")
            f.write("-" * 80 + "\n\n")
            
            for topic in topics_data:
                f.write(f"Topic {topic['topic_id']}:\n")
                for word_info in topic['words'][:10]:  # Top 10 words
                    f.write(f"  {word_info['word']:20s} (weight: {word_info['weight']:.4f})\n")
                f.write("\n")
            
            f.write("-" * 80 + "\n")
            f.write("DOCUMENT-TOPIC DISTRIBUTIONS\n")
            f.write("-" * 80 + "\n\n")
            
            for doc_dist in doc_topic_distributions:
                f.write(f"{doc_dist['document']}:\n")
                # Sort by topic probability
                sorted_topics = sorted(
                    doc_dist['topic_distribution'].items(),
                    key=lambda x: x[1],
                    reverse=True
                )
                for topic_id, prob in sorted_topics[:3]:  # Top 3 topics
                    f.write(f"  Topic {topic_id}: {prob:.4f}\n")
                f.write("\n")
        
        # Save model
        model_path = output_path / "lda_model"
        lda_model.save(str(model_path))
        
        # Save dictionary
        dict_path = output_path / "dictionary"
        dictionary.save(str(dict_path))
        
        print(f"  ✓ Results saved to: {output_path}/")
        print(f"    - lda_results.json")
        print(f"    - lda_summary.txt")
        print(f"    - lda_model (gensim model)")
        print(f"    - dictionary (gensim dictionary)")
        
        return results


def main():
    """Run LDA analysis on all policy areas."""
    print("=" * 70)
    print("LDA TOPIC MODELING ANALYSIS")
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
    # Using 3 topics for more focused, concrete topics
    # Fewer topics = more documents per topic = more concrete results
    analyzer = LDAAnalyzer(num_topics=3, passes=20, random_state=42)
    
    all_results = {}
    
    # Analyze each policy area
    for policy_area in policy_areas:
        try:
            results = analyzer.analyze_policy_area(
                policy_area=policy_area,
                results_dir="results",
                output_dir="lda_results"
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
        print(f"  Topics: {results['num_topics']}")
        print(f"  Coherence: {results['coherence_score']:.4f}")
    
    print("\n" + "=" * 70)
    print("All results saved to: lda_results/<policy_area>/")
    print("=" * 70)


if __name__ == "__main__":
    main()

