"""
Cross-Policy BERTopic Analysis

Runs guided BERTopic analysis where the 5 policy attributes are the topics.
Calculates topic-document distributions to determine the probability of each
policy attribute occurring in each document.

Outputs a policy-attribute-per-document table.
"""

import json
import os
import csv
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np

# Disable Numba JIT caching to prevent RuntimeError with UMAP
import numba
numba.config.DISABLE_JIT = True

from bertopic import BERTopic
from bertopic.representation import KeyBERTInspired
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP
from hdbscan import HDBSCAN


# Define the 5 policy attributes as seed topics using keywords discovered from initial BERTopic runs
POLICY_ATTRIBUTE_SEEDS = {
    "antitrust": [
        "trade commerce",
        "regulation",
        "acts practices agreements",
        "digital sector",
        "applications",
        "platform services",
        "business users",
        "market investigation",
        "business covered platform",
        "covered platform designation",
        "unlawful",
        "materially harm competition"
    ],
    "national_security": [
        "national defense authorization",
        "defense authorization",
        "congressional defense",
        "armed services",
        "protecting technology",
        "technology advantage",
        "sensitive technologies",
        "policy levers",
        "capabilities based"
    ],
    "safety_security": [
        "regulation",
        "obligations",
        "competent authorities",
        "general purpose models",
        "fundamental rights",
        "high risk systems",
        "oversight",
        "technological",
        "regulatory",
        "critical infrastructure",
        "export control reform",
        "industry security",
        "government operations",
        "federal law",
        "critical safety"
    ],
    "industrial_policy": [
        "infrastructure federal",
        "procurement",
        "technologies",
        "permitting",
        "trump administration",
        "industry",
        "manufacturing",
        "chip",
        "economic national security",
        "strategic",
        "tech",
        "national science",
        "national research",
        "prize competition",
        "computational"
    ],
    "public_interest": [
        "applicable law",
        "agencies",
        "national security",
        "federal government",
        "discrimination",
        "federal data strategy",
        "data management",
        "automated decision augmented",
        "automated employment",
        "critical decision",
        "national institute",
        "institute standards technology",
        "federal trade commission",
        "risks algorithmic discrimination",
        "algorithmic discrimination",
        "unbiased"
    ]
}


class CrossPolicyBERTopicAnalyzer:
    """
    Analyzes all documents across policy areas to determine their
    relationship to each of the 5 main policy attributes.
    """
    
    def __init__(self, embedding_model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the analyzer.
        
        Args:
            embedding_model_name: Name of sentence transformer model to use
        """
        self.embedding_model_name = embedding_model_name
        self.embedding_model = SentenceTransformer(embedding_model_name)
        print(f"Loading embedding model: {embedding_model_name}")
        
    def load_all_documents(self, results_dir: str = "output/bills") -> List[Tuple[str, str, str]]:
        """
        Load all documents from all policy areas.
        
        Args:
            results_dir: Base directory containing policy area folders
            
        Returns:
            List of tuples: (document_name, policy_area, text_content)
        """
        results_path = Path(results_dir)
        documents = []
        
        policy_areas = ["antitrust", "national_security", "safety_security", 
                       "industrial_policy", "public_interest"]
        
        print("\nLoading all documents from all policy areas...")
        print("=" * 80)
        
        for policy_area in policy_areas:
            policy_path = results_path / policy_area
            if not policy_path.exists():
                print(f"⚠️  Policy area not found: {policy_path}")
                continue
            
            # Load raw text files
            raw_files = list(policy_path.glob("*_raw_text.txt"))
            
            for raw_file in raw_files:
                doc_name = raw_file.stem.replace("_raw_text", "")
                
                try:
                    with open(raw_file, 'r', encoding='utf-8') as f:
                        text = f.read().strip()
                    
                    if text:
                        documents.append((doc_name, policy_area, text))
                        print(f"  ✓ {policy_area}/{doc_name}: {len(text):,} characters")
                except Exception as e:
                    print(f"  ✗ Error loading {doc_name}: {e}")
        
        print(f"\n✅ Loaded {len(documents)} total documents")
        return documents
    
    def create_bertopic_model(self) -> BERTopic:
        """
        Create BERTopic model with policy attributes as guided topics.
        
        Returns:
            Configured BERTopic model
        """
        # UMAP for dimensionality reduction - more components to preserve structure
        umap_model = UMAP(
            n_neighbors=10,  # Smaller for finer structure
            n_components=10,  # More dimensions to preserve policy distinctions
            min_dist=0.0,
            metric='cosine',
            random_state=42
        )
        
        # HDBSCAN for clustering - more aggressive to find 5 clusters
        hdbscan_model = HDBSCAN(
            min_cluster_size=3,  # Slightly larger minimum
            min_samples=2,  # Allow smaller local neighborhoods
            metric='euclidean',
            cluster_selection_method='eom',
            prediction_data=True,
            cluster_selection_epsilon=0.0  # No epsilon smoothing
        )
        
        # Custom stop words
        custom_stop_words = [
            'ai', 'artificial', 'intelligence', 'machine', 'learning',
            'algorithm', 'system', 'technology', 'model', 'data',
            '2020', '2021', '2022', '2023', '2024', '2025', '2026',
            'section', 'subsection', 'paragraph', 'act', 'shall',
            'january', 'february', 'march', 'april', 'may', 'june',
            'july', 'august', 'september', 'october', 'november', 'december',
            'sec', 'para', 'insert', 'delete', 'strike', 'amend',
            'eu', 'secretary', 'director', 'department', 'force', 'element'
        ]
        
        vectorizer_model = CountVectorizer(
            stop_words=list(set(list(CountVectorizer(stop_words="english").get_stop_words()) + custom_stop_words)),
            ngram_range=(1, 3),
            min_df=1,
            max_df=0.95,
            token_pattern=r'\b[a-zA-Z][a-zA-Z]+\b'
        )
        
        representation_model = KeyBERTInspired()
        
        # Flatten seed topics for guided BERTopic
        seed_topic_list = list(POLICY_ATTRIBUTE_SEEDS.values())
        
        print(f"\n🎯 Using guided topics with {len(seed_topic_list)} policy attribute seeds")
        
        topic_model = BERTopic(
            embedding_model=self.embedding_model,
            umap_model=umap_model,
            hdbscan_model=hdbscan_model,
            vectorizer_model=vectorizer_model,
            representation_model=representation_model,
            nr_topics=5,  # Force exactly 5 topics (one per policy attribute)
            seed_topic_list=seed_topic_list,
            verbose=True,
            calculate_probabilities=True  # Enable probability calculation
        )
        
        return topic_model
    
    def analyze(self, results_dir: str = "output/bills", 
                output_dir: str = "cross_policy_analysis") -> Dict:
        """
        Run complete cross-policy analysis.
        
        Args:
            results_dir: Directory containing bill documents
            output_dir: Directory to save results
            
        Returns:
            Dictionary with analysis results
        """
        print("\n" + "=" * 80)
        print("CROSS-POLICY BERTOPIC ANALYSIS")
        print("=" * 80)
        
        # Load all documents
        documents = self.load_all_documents(results_dir)
        doc_names = [name for name, _, _ in documents]
        doc_policy_areas = [area for _, area, _ in documents]
        doc_texts = [text for _, _, text in documents]
        
        # Create and fit model
        print("\n" + "=" * 80)
        print("CREATING BERTOPIC MODEL")
        print("=" * 80)
        topic_model = self.create_bertopic_model()
        
        print("\n" + "=" * 80)
        print("FITTING MODEL")
        print("=" * 80)
        topics, probs = topic_model.fit_transform(doc_texts)
        
        # Get topic info
        topic_info = topic_model.get_topic_info()
        print(f"\n✓ Discovered {len(topic_info) - 1} topics (excluding outliers)")
        
        # Calculate full topic distributions
        print("\n" + "=" * 80)
        print("CALCULATING TOPIC DISTRIBUTIONS")
        print("=" * 80)
        print("Computing probability of each policy attribute for each document...")
        
        topic_distributions, _ = topic_model.approximate_distribution(doc_texts, min_similarity=0.0)
        
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save results
        print("\n" + "=" * 80)
        print("SAVING RESULTS")
        print("=" * 80)
        
        results = self._save_results(
            topic_model, topics, probs, topic_distributions,
            doc_names, doc_policy_areas, topic_info, output_path
        )
        
        print("\n" + "=" * 80)
        print("✅ CROSS-POLICY ANALYSIS COMPLETE")
        print("=" * 80)
        
        return results
    
    def _save_results(self, topic_model: BERTopic, topics: List[int], 
                     probs: np.ndarray, topic_distributions: np.ndarray,
                     doc_names: List[str], doc_policy_areas: List[str],
                     topic_info, output_path: Path) -> Dict:
        """
        Save analysis results to files.
        
        Args:
            topic_model: Trained BERTopic model
            topics: Primary topic assignments
            probs: Topic probabilities
            topic_distributions: Full distribution matrix
            doc_names: Document names
            doc_policy_areas: Original policy area classifications
            topic_info: Topic information
            output_path: Output directory
            
        Returns:
            Results dictionary
        """
        # Map discovered topics to policy attribute names
        policy_names = list(POLICY_ATTRIBUTE_SEEDS.keys())
        
        # Get actual topics discovered (excluding outliers)
        discovered_topics = sorted([int(t) for t in topic_info['Topic'].values if t != -1])
        num_topics = len(discovered_topics)
        
        print(f"  Discovered {num_topics} topics from clustering")
        print(f"  Topic distributions shape: {topic_distributions.shape}")
        print(f"  Expected 5 policy attributes")
        
        # Create topic to policy mapping
        # Map topics to policy attributes in order
        topic_to_policy = {}
        for i, topic_id in enumerate(discovered_topics):
            if i < len(policy_names):
                topic_to_policy[topic_id] = policy_names[i]
                print(f"    Topic {topic_id} → {policy_names[i]}")
            else:
                topic_to_policy[topic_id] = f"extra_topic_{topic_id}"
        
        # Create policy-attribute-per-document table
        table_data = []
        for i, doc_name in enumerate(doc_names):
            row = {
                'Document': doc_name,
                'Original_Policy_Area': doc_policy_areas[i],
                'Primary_Topic_ID': int(topics[i]),
                'Primary_Attribute': topic_to_policy.get(topics[i], 'outlier'),
                'Primary_Probability': float(probs[i]) if probs is not None else None
            }
            
            # Add probability for each policy attribute
            # Initialize all policy attributes with 0.0
            for policy_name in policy_names:
                row[f'{policy_name}_probability'] = 0.0
            
            # Fill in actual probabilities for discovered topics
            for topic_id in range(topic_distributions.shape[1]):
                if topic_id in topic_to_policy:
                    prob = float(topic_distributions[i][topic_id])
                    policy_name = topic_to_policy[topic_id]
                    row[f'{policy_name}_probability'] = prob
            
            table_data.append(row)
        
        # Save as CSV
        csv_file = output_path / "policy_attribute_document_table.csv"
        
        # Ensure we have all 5 policy attribute probability columns
        prob_columns = [f'{p}_probability' for p in policy_names]
        fieldnames = ['Document', 'Original_Policy_Area', 'Primary_Topic_ID', 'Primary_Attribute', 'Primary_Probability'] + prob_columns
        
        with open(csv_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(table_data)
        
        print(f"✅ Saved policy-attribute table: {csv_file}")
        
        # Save detailed JSON
        results = {
            "total_documents": len(doc_names),
            "policy_attributes": policy_names,
            "topic_mapping": topic_to_policy,
            "documents": table_data,
            "topic_info": {
                "topics": []
            }
        }
        
        # Add topic details
        for idx, row in topic_info.iterrows():
            if row['Topic'] != -1:
                topic_words = topic_model.get_topic(row['Topic'])
                results["topic_info"]["topics"].append({
                    "topic_id": int(row['Topic']),
                    "policy_attribute": topic_to_policy.get(row['Topic'], 'unknown'),
                    "count": int(row['Count']),
                    "name": row['Name'],
                    "top_words": [{"word": word, "score": float(score)} for word, score in topic_words[:10]]
                })
        
        json_file = output_path / "cross_policy_analysis_results.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Saved detailed results: {json_file}")
        
        # Save summary
        summary_file = output_path / "analysis_summary.txt"
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("CROSS-POLICY BERTOPIC ANALYSIS SUMMARY\n")
            f.write("=" * 80 + "\n\n")
            
            f.write(f"Total Documents: {len(doc_names)}\n")
            f.write(f"Policy Attributes: {len(policy_names)}\n")
            f.write(f"Embedding Model: {self.embedding_model_name}\n\n")
            
            f.write("-" * 80 + "\n")
            f.write("POLICY ATTRIBUTE MAPPING\n")
            f.write("-" * 80 + "\n\n")
            
            for topic_id, policy_name in topic_to_policy.items():
                f.write(f"Topic {topic_id}: {policy_name.replace('_', ' ').title()}\n")
            
            f.write("\n" + "-" * 80 + "\n")
            f.write("DOCUMENT CLASSIFICATIONS\n")
            f.write("-" * 80 + "\n\n")
            
            # Group by primary attribute
            by_primary = {}
            for row in table_data:
                primary = row['Primary_Attribute']
                if primary not in by_primary:
                    by_primary[primary] = []
                by_primary[primary].append(row['Document'])
            
            for policy, docs in sorted(by_primary.items()):
                f.write(f"\n{policy.replace('_', ' ').title()} ({len(docs)} documents):\n")
                for doc in sorted(docs):
                    f.write(f"  • {doc}\n")
            
            f.write("\n" + "=" * 80 + "\n")
            f.write("FILES GENERATED\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"1. {csv_file.name} - Policy-attribute-per-document table\n")
            f.write(f"2. {json_file.name} - Detailed analysis results\n")
            f.write(f"3. {summary_file.name} - This summary\n")
        
        print(f"✅ Saved summary: {summary_file}")
        
        return results


def main():
    """Run cross-policy BERTopic analysis."""
    analyzer = CrossPolicyBERTopicAnalyzer(embedding_model_name="all-MiniLM-L6-v2")
    results = analyzer.analyze(
        results_dir="output/bills",
        output_dir="cross_policy_analysis"
    )
    print(f"\n✅ Analyzed {results['total_documents']} documents across {len(results['policy_attributes'])} policy attributes")


if __name__ == "__main__":
    main()

