"""
BERTopic Analysis for Legislative Documents

This module performs BERTopic-based topic modeling, which uses:
- Sentence embeddings (semantic understanding)
- HDBSCAN clustering (density-based clustering)
- c-TF-IDF (class-based TF-IDF for topic representation)

Advantages over traditional LDA:
- Preserves semantic structure (not just bag-of-words)
- Better coherence scores
- Can use pre-trained embeddings
- Supports guided topic modeling with seed words
"""

import json
import os
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import numpy as np
import sys

# Disable numba caching to avoid issues
os.environ['NUMBA_CACHE_DIR'] = '/tmp'
os.environ['NUMBA_DISABLE_JIT'] = '0'

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

try:
    from bertopic import BERTopic
    from bertopic.representation import KeyBERTInspired
    from sentence_transformers import SentenceTransformer
    from umap import UMAP
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer
except ImportError as e:
    print(f"Warning: Required libraries not installed. Install with: pip install bertopic")
    print(f"Error: {e}")
    raise


# Seed topics based on your policy areas
SEED_TOPICS = {
    "antitrust": [
        ["competition", "monopoly", "market", "antitrust", "merger", "acquisition"],
        ["platform", "gatekeeper", "dominance", "market power", "concentration"],
        ["data access", "interoperability", "portability", "open standards"],
        ["enforcement", "ftc", "doj", "anticompetitive", "investigation"],
        ["essential facilities", "potential competition"]
    ],
    "national_security": [
        ["defense", "military", "national security", "armed forces", "warfare"],
        ["infrastructure", "critical", "protection", "resilience", "threat"],
        ["export control", "dual-use", "technology transfer", "sovereignty"],
        ["intelligence", "espionage", "counterintelligence", "surveillance"],
        ["cyber defense", "cyberattack", "cybersecurity", "threat detection"]
    ],
    "safety_security": [
        ["testing", "evaluation", "validation", "red team", "benchmark"],
        ["incident", "reporting", "disclosure", "transparency", "accountability"],
        ["oversight", "human-in-the-loop", "supervision", "monitoring"],
        ["cybersecurity", "encryption", "protection", "vulnerability", "secure"],
        ["risk", "assessment", "categorization", "high-risk", "tiered"],
        ["audit", "certification", "compliance", "third-party", "verification"],
        ["safety", "harm", "protection", "consumer", "fraud"],
        ["mandates", "pre-deployment testing", "red teaming", "safety benchmark"],
        ["liability", "pre-deployment", "evaluation", "benchmark", "transparency", "export controls", "AI chips", "semiconductor"]
    ],
    "public_interest": [
        ["consumer", "protection", "rights", "privacy", "data"],
        ["bias", "fairness", "discrimination", "equity", "algorithmic"],
        ["accessibility", "inclusion", "digital divide", "underrepresented"],
        ["transparency", "explainability", "interpretability", "documentation"],
        ["civil liberties", "due process", "freedom", "human rights"],
        ["human flourishing", "safety", "trustworthy", "building human capital", "public goods", "dignity", "human dignity", "protection", "safeguard", "neural rights"]
    ],
    "industrial_policy": [
        ["research", "development", "innovation", "funding", "grant"],
        ["manufacturing", "supply chain", "domestic", "production"],
        ["workforce", "training", "education", "skills", "retraining"],
        ["compute", "infrastructure", "capacity", "resources", "public"],
        ["small business", "sme", "startup", "entrepreneur", "access"],
        ["partnership", "public-private", "collaboration", "industry"],
        ["competitiveness", "leadership", "global", "international"],
        ["public private", "incentives", "spillovers", "subsidy"]
    ]
}


class BERTopicAnalyzer:
    """
    Performs BERTopic analysis on preprocessed documents.
    """
    
    def __init__(self, 
                 nr_topics: Optional[int] = None,
                 min_topic_size: int = 2,
                 use_guided: bool = True,
                 embedding_model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize BERTopic analyzer.
        
        Args:
            nr_topics: Number of topics (None = auto-detect)
            min_topic_size: Minimum documents per topic
            use_guided: Whether to use guided topic modeling with seed topics
            embedding_model_name: Sentence transformer model to use
        """
        self.nr_topics = nr_topics
        self.min_topic_size = min_topic_size
        self.use_guided = use_guided
        self.embedding_model_name = embedding_model_name
        
        # Initialize embedding model
        print(f"Loading embedding model: {embedding_model_name}")
        self.embedding_model = SentenceTransformer(embedding_model_name)
        
        self.models = {}
        self.documents = {}
        self.topic_info = {}
    
    def load_documents_from_policy_area(self, policy_area: str, 
                                       results_dir: str = "results") -> List[Tuple[str, str]]:
        """
        Load all documents (as raw text) from a policy area directory.
        
        Args:
            policy_area: Name of the policy area directory
            results_dir: Base results directory
        
        Returns:
            List of tuples: (document_name, raw_text)
        """
        policy_path = Path(results_dir) / policy_area
        
        if not policy_path.exists():
            print(f"Warning: Policy area directory not found: {policy_path}")
            return []
        
        documents = []
        
        # Find all raw text files
        text_files = list(policy_path.glob("*_raw_text.txt"))
        
        for text_file in text_files:
            try:
                # Get document name from filename
                doc_name = text_file.stem.replace("_raw_text", "")
                
                # Read raw text
                with open(text_file, 'r', encoding='utf-8') as f:
                    raw_text = f.read()
                
                if raw_text and len(raw_text.strip()) > 0:
                    documents.append((doc_name, raw_text))
                    print(f"  Loaded {doc_name}: {len(raw_text):,} characters")
                else:
                    print(f"  Warning: No text found in {text_file.name}")
            
            except Exception as e:
                print(f"  Error loading {text_file.name}: {e}")
        
        return documents
    
    def create_bertopic_model(self, policy_area: str) -> BERTopic:
        """
        Create BERTopic model with custom configuration.
        
        Args:
            policy_area: Policy area name for guided topics
        
        Returns:
            Configured BERTopic model
        """
        # UMAP for dimensionality reduction
        umap_model = UMAP(
            n_neighbors=15,
            n_components=5,
            min_dist=0.0,
            metric='cosine',
            random_state=42
        )
        
        # HDBSCAN for clustering
        hdbscan_model = HDBSCAN(
            min_cluster_size=self.min_topic_size,
            min_samples=1,
            metric='euclidean',
            cluster_selection_method='eom',
            prediction_data=True
        )
        
        # Custom stop words: AI-specific, years, legal boilerplate
        custom_stop_words = [
            # AI-specific (we already know everything is about AI)
            'ai', 'artificial', 'intelligence', 'artificial intelligence',
            'ai systems', 'ai system', 'ai technologies', 'ai technology',
            'machine learning', 'ml', 'deep learning',
            
            # Years and temporal markers (not substantive)
            '2020', '2021', '2022', '2023', '2024', '2025', '2026',
            '118th', '119th', '117th', '116th',
            
            # Months (full and abbreviated)
            'january', 'february', 'march', 'april', 'may', 'june',
            'july', 'august', 'september', 'october', 'november', 'december',
            'jan', 'feb', 'mar', 'apr', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec',
            
            # Generic legal/administrative terms
            'section', 'subsection', 'paragraph', 'subparagraph',
            'sec', 'secs', 'para', 'paras',  # Section/paragraph abbreviations
            'act', 'chapter', 'title', 'part', 'division', 'art',  # Structural terms
            'shall', 'may', 'must', 'will', 'would', 'should',
            'pursuant', 'accordance', 'respect', 'regard',
            'provision', 'provisions', 'requirement', 'requirements',
            'verdate', 'enacted', 'amended',  # Legal document versioning terms
            'amend', 'insert', 'delete', 'strike', 'redesignate',  # Legislative action terms
            
            # Administrative/organizational terms (not distinctive)
            'eu', 'secretary', 'director', 'department', 'grand',
            
            # Generic terms (not distinctive)
            'force', 'element'
            
            # Generic verbs/nouns that don't add meaning
            'use', 'uses', 'using', 'used',
            'include', 'includes', 'including', 'included',
            'provide', 'provides', 'providing', 'provided',
            'make', 'makes', 'making', 'made',
            'ensure', 'ensures', 'ensuring', 'ensured',
            'establish', 'establishes', 'establishing', 'established',
            
            # Common but uninformative
            'means', 'term', 'terms', 'new', 'order', 'way',
            'number', 'set', 'time', 'day', 'days', 'year', 'years'
        ]
        
        # Vectorizer for c-TF-IDF with custom stop words
        vectorizer_model = CountVectorizer(
            stop_words=list(set(list(CountVectorizer(stop_words="english").get_stop_words()) + custom_stop_words)),
            ngram_range=(1, 3),  # Allow up to trigrams for better phrases
            min_df=1,
            max_df=0.95,  # Ignore terms in >95% of documents
            token_pattern=r'\b[a-zA-Z][a-zA-Z]+\b'  # Only alphabetic tokens (2+ letters, no numbers)
        )
        
        # KeyBERT-inspired representation for better topic words
        representation_model = KeyBERTInspired()
        
        # Get seed topics for this policy area if using guided mode
        seed_topic_list = None
        if self.use_guided and policy_area in SEED_TOPICS:
            seed_topic_list = SEED_TOPICS[policy_area]
            print(f"  Using guided topics with {len(seed_topic_list)} seed topic clusters")
        
        # Create BERTopic model
        topic_model = BERTopic(
            embedding_model=self.embedding_model,
            umap_model=umap_model,
            hdbscan_model=hdbscan_model,
            vectorizer_model=vectorizer_model,
            representation_model=representation_model,
            nr_topics=self.nr_topics,
            seed_topic_list=seed_topic_list,  # Guided topics
            verbose=True
        )
        
        return topic_model
    
    def analyze_policy_area(self, policy_area: str, 
                           results_dir: str = "results",
                           output_dir: str = "bertopic_results") -> Dict:
        """
        Perform complete BERTopic analysis on a policy area.
        
        Args:
            policy_area: Name of the policy area
            results_dir: Base results directory
            output_dir: Directory to save results
        
        Returns:
            Dictionary with analysis results
        """
        print(f"\n{'='*70}")
        print(f"BERTopic Analysis: {policy_area.upper()}")
        print(f"{'='*70}")
        
        # Load documents
        print(f"\n1. Loading documents from {policy_area}...")
        documents = self.load_documents_from_policy_area(policy_area, results_dir)
        
        if len(documents) < 2:
            print(f"  Warning: Need at least 2 documents for BERTopic. Found {len(documents)}")
            return None
        
        print(f"  ✓ Loaded {len(documents)} documents")
        
        # Extract texts and names
        doc_names = [name for name, _ in documents]
        doc_texts = [text for _, text in documents]
        
        # Create and fit model
        print(f"\n2. Creating BERTopic model...")
        topic_model = self.create_bertopic_model(policy_area)
        
        print(f"\n3. Fitting model and extracting topics...")
        topics, probs = topic_model.fit_transform(doc_texts)
        
        # Get topic info
        topic_info = topic_model.get_topic_info()
        print(f"  ✓ Discovered {len(topic_info) - 1} topics (excluding outliers)")
        
        # Get document info
        doc_info = topic_model.get_document_info(doc_texts)
        
        # Store model
        self.models[policy_area] = topic_model
        self.documents[policy_area] = documents
        self.topic_info[policy_area] = topic_info
        
        # Save results
        print(f"\n4. Saving results...")
        results = self._save_results(
            policy_area, topic_model, topics, probs, 
            doc_names, doc_texts, topic_info, doc_info, output_dir
        )
        
        print(f"\n✓ Analysis complete for {policy_area}")
        
        return results
    
    def _save_results(self, policy_area: str, topic_model: BERTopic,
                     topics: List[int], probs: np.ndarray,
                     doc_names: List[str], doc_texts: List[str],
                     topic_info, doc_info,
                     output_dir: str) -> Dict:
        """
        Save BERTopic analysis results to files.
        
        Args:
            policy_area: Policy area name
            topic_model: Trained BERTopic model
            topics: Topic assignments
            probs: Topic probabilities
            doc_names: Document names
            doc_texts: Document texts
            topic_info: Topic information DataFrame
            doc_info: Document information DataFrame
            output_dir: Output directory
        
        Returns:
            Results dictionary
        """
        # Create output directory
        output_path = Path(output_dir) / policy_area
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Prepare topics data
        topics_data = []
        for idx, row in topic_info.iterrows():
            if row['Topic'] == -1:
                continue  # Skip outlier topic
            
            topic_words = topic_model.get_topic(row['Topic'])
            topics_data.append({
                "topic_id": int(row['Topic']),
                "count": int(row['Count']),
                "name": row['Name'],
                "words": [{"word": word, "score": float(score)} for word, score in topic_words[:10]],
                "representation": row.get('Representation', row['Name'])
            })
        
        # Calculate full topic distributions for all documents
        print("  Calculating full topic probability distributions...")
        topic_distributions, _ = topic_model.approximate_distribution(doc_texts, min_similarity=0.0)
        
        # Get list of valid topic IDs (excluding outliers)
        valid_topics = [int(t) for t in topic_info['Topic'].values if t != -1]
        
        # Prepare document-topic assignments with full distributions
        doc_topics = []
        for i, doc_name in enumerate(doc_names):
            # Get primary topic assignment
            primary_topic = int(topics[i])
            primary_prob = float(probs[i]) if probs is not None else None
            primary_name = topic_info[topic_info['Topic'] == primary_topic]['Name'].values[0] if primary_topic != -1 else "Outlier"
            
            # Get full distribution across all topics for this document
            full_dist = topic_distributions[i]
            
            # Identify secondary topics (probability > 0.15 threshold)
            secondary_topics = []
            topic_dist_dict = {}
            
            for topic_id in valid_topics:
                prob = float(full_dist[topic_id])
                topic_name = topic_info[topic_info['Topic'] == topic_id]['Name'].values[0]
                
                # Add to distribution dict if probability > 1%
                if prob > 0.01:
                    topic_dist_dict[int(topic_id)] = {
                        "probability": prob,
                        "topic_name": topic_name
                    }
                
                # Add as secondary topic if not primary and above threshold
                if topic_id != primary_topic and prob > 0.15:
                    secondary_topics.append({
                        "topic": int(topic_id),
                        "probability": prob,
                        "topic_name": topic_name
                    })
            
            # Sort secondary topics by probability
            secondary_topics = sorted(secondary_topics, key=lambda x: x['probability'], reverse=True)
            
            doc_topics.append({
                "document": doc_name,
                "primary_topic": primary_topic,
                "primary_probability": primary_prob,
                "primary_topic_name": primary_name,
                "secondary_topics": secondary_topics,
                "topic_distribution": topic_dist_dict,
                "has_mixed_topics": len(secondary_topics) > 0
            })
        
        # Create results dictionary
        results = {
            "policy_area": policy_area,
            "embedding_model": self.embedding_model_name,
            "num_documents": len(doc_names),
            "num_topics": len(topics_data),
            "guided": self.use_guided,
            "topics": topics_data,
            "document_topics": doc_topics
        }
        
        # Save JSON
        json_path = output_path / "bertopic_results.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        # Save human-readable summary
        summary_path = output_path / "bertopic_summary.txt"
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write(f"BERTOPIC ANALYSIS RESULTS: {policy_area.upper()}\n")
            f.write("=" * 80 + "\n\n")
            
            f.write(f"Embedding Model: {self.embedding_model_name}\n")
            f.write(f"Number of Documents: {len(doc_names)}\n")
            f.write(f"Number of Topics: {len(topics_data)} (excluding outliers)\n")
            f.write(f"Guided Topics: {'Yes' if self.use_guided else 'No'}\n")
            if self.use_guided and policy_area in SEED_TOPICS:
                f.write(f"Seed Topics Used: {len(SEED_TOPICS[policy_area])}\n")
            f.write("\n")
            
            f.write("-" * 80 + "\n")
            f.write("DISCOVERED TOPICS\n")
            f.write("-" * 80 + "\n\n")
            
            for topic_data in topics_data:
                f.write(f"Topic {topic_data['topic_id']}: {topic_data['name']}\n")
                f.write(f"  Documents: {topic_data['count']}\n")
                f.write(f"  Top words:\n")
                for word_info in topic_data['words']:
                    f.write(f"    {word_info['word']:20s} (score: {word_info['score']:.4f})\n")
                f.write("\n")
            
            f.write("-" * 80 + "\n")
            f.write("DOCUMENT-TOPIC ASSIGNMENTS\n")
            f.write("-" * 80 + "\n\n")
            
            # Count documents with multiple topics
            multi_topic_docs = [d for d in doc_topics if d['has_mixed_topics']]
            f.write(f"Documents with mixed topics: {len(multi_topic_docs)}/{len(doc_topics)}\n")
            f.write(f"(Secondary topic threshold: >0.15 probability)\n\n")
            
            for doc_topic in doc_topics:
                # Primary topic
                prob_str = f" (prob: {doc_topic['primary_probability']:.4f})" if doc_topic['primary_probability'] is not None else ""
                f.write(f"{doc_topic['document']:60s} | Topic {doc_topic['primary_topic']:2d}: {doc_topic['primary_topic_name']}{prob_str}\n")
                
                # Secondary topics if present
                if doc_topic['has_mixed_topics']:
                    for sec_topic in doc_topic['secondary_topics']:
                        f.write(f"{'':60s} |   + Topic {sec_topic['topic']:2d}: {sec_topic['topic_name']} (prob: {sec_topic['probability']:.4f})\n")
        
        # Save model
        model_path = output_path / "bertopic_model"
        topic_model.save(str(model_path), serialization="safetensors", save_ctfidf=True)
        
        print(f"  ✓ Results saved to: {output_path}/")
        print(f"    - bertopic_results.json")
        print(f"    - bertopic_summary.txt")
        print(f"    - bertopic_model (saved model)")
        
        return results


def main():
    """Run BERTopic analysis on all policy areas."""
    print("=" * 70)
    print("BERTOPIC ANALYSIS")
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
    # Using guided topics based on our policy knowledge
    analyzer = BERTopicAnalyzer(
        nr_topics=None,  # Auto-detect
        min_topic_size=2,
        use_guided=True,  # Use seed topics!
        embedding_model_name="all-MiniLM-L6-v2"  # Fast, good quality
    )
    
    all_results = {}
    
    # Analyze each policy area
    for policy_area in policy_areas:
        try:
            results = analyzer.analyze_policy_area(
                policy_area=policy_area,
                results_dir="output/bills",
                output_dir="output/bertopic"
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
        print(f"  Guided: {results['guided']}")
    
    print("\n" + "=" * 70)
    print("All results saved to: output/bertopic/<policy_area>/")
    print("=" * 70)


if __name__ == "__main__":
    main()

