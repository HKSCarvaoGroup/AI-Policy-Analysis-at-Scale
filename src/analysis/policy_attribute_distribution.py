"""
Policy Attribute Distribution Analysis

Calculates the probability/affinity of each document to each of the 5 policy
attributes using embedding-based similarity. This provides a policy-attribute-
per-document probability table (n=57).

Unlike BERTopic clustering, this approach calculates similarity scores for ALL 5
attributes for every document.
"""

import json
import csv
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# Policy attribute definitions using discovered BERTopic keywords
POLICY_ATTRIBUTE_DEFINITIONS = {
    "antitrust": """
        Antitrust and competition policy focused on: trade commerce regulation, 
        acts practices agreements, digital sector applications, platform services, 
        business users, market investigation, business covered platform designation, 
        unlawful conduct, materially harm competition, monopoly, merger acquisition, 
        data access sharing, competition enforcement.
    """,
    
    "national_security": """
        National security policy focused on: national defense authorization, 
        defense authorization fiscal, congressional defense committees, armed services, 
        armed forces, protecting technology advantage, technology areas, sensitive 
        technologies, policy levers, capabilities based approach, cyber defense, 
        foreign influence, espionage, export controls.
    """,
    
    "safety_security": """
        AI safety and security policy focused on: regulation obligations, competent 
        authorities, general purpose models, fundamental rights, high risk systems, 
        safety protections, oversight technological regulatory, critical infrastructure,
        export control reform, industry security, government operations, federal law, 
        testing evaluation, incident reporting, human oversight, cybersecurity.
    """,
    
    "industrial_policy": """
        Industrial and economic policy focused on: infrastructure federal sites, 
        procurement technologies, permitting, industry manufacturing, chip semiconductor, 
        economic national security, strategic tech, national science foundation, 
        national research resources, prize competition, computational resources, 
        workforce development, global competitiveness, innovation.
    """,
    
    "public_interest": """
        Public interest policy focused on: applicable law agencies, federal government, 
        discrimination, federal data strategy management, automated decision augmented, 
        automated employment, critical decision, national institute standards technology, 
        federal trade commission, risks algorithmic discrimination, bias fairness, 
        transparency explainability, privacy data rights, consumer protection, 
        accessibility inclusion.
    """
}


class PolicyAttributeAnalyzer:
    """
    Calculates probability distributions of policy attributes for each document
    using embedding-based similarity.
    """
    
    def __init__(self, embedding_model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize analyzer.
        
        Args:
            embedding_model_name: Sentence transformer model to use
        """
        self.embedding_model_name = embedding_model_name
        print(f"Loading embedding model: {embedding_model_name}")
        self.embedding_model = SentenceTransformer(embedding_model_name)
        
    def load_all_documents(self, results_dir: str = "output/bills") -> List[Tuple[str, str, str]]:
        """
        Load all documents from all policy areas.
        
        Args:
            results_dir: Base directory containing policy area folders
            
        Returns:
            List of tuples: (document_name, original_policy_area, text_content)
        """
        results_path = Path(results_dir)
        documents = []
        
        policy_areas = ["antitrust", "national_security", "safety_security", 
                       "industrial_policy", "public_interest"]
        
        print("\n" + "=" * 80)
        print("LOADING DOCUMENTS")
        print("=" * 80)
        
        for policy_area in policy_areas:
            policy_path = results_path / policy_area
            if not policy_path.exists():
                print(f"⚠️  Policy area not found: {policy_path}")
                continue
            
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
    
    def calculate_attribute_probabilities(self, documents: List[Tuple[str, str, str]]) -> List[Dict]:
        """
        Calculate probability distribution over policy attributes for each document.
        
        Args:
            documents: List of (name, policy_area, text) tuples
            
        Returns:
            List of dictionaries with document info and attribute probabilities
        """
        print("\n" + "=" * 80)
        print("GENERATING EMBEDDINGS")
        print("=" * 80)
        
        # Extract document info
        doc_names = [name for name, _, _ in documents]
        doc_areas = [area for _, area, _ in documents]
        doc_texts = [text for _, _, text in documents]
        
        # Generate document embeddings
        print("Embedding documents...")
        doc_embeddings = self.embedding_model.encode(doc_texts, show_progress_bar=True)
        
        # Generate policy attribute embeddings
        print("\nEmbedding policy attribute definitions...")
        attribute_names = list(POLICY_ATTRIBUTE_DEFINITIONS.keys())
        attribute_texts = [POLICY_ATTRIBUTE_DEFINITIONS[name] for name in attribute_names]
        attribute_embeddings = self.embedding_model.encode(attribute_texts, show_progress_bar=False)
        
        print(f"  ✓ Generated embeddings for {len(attribute_names)} policy attributes")
        
        # Calculate cosine similarities
        print("\n" + "=" * 80)
        print("CALCULATING SIMILARITIES")
        print("=" * 80)
        
        similarity_matrix = cosine_similarity(doc_embeddings, attribute_embeddings)
        print(f"  ✓ Computed similarities: {similarity_matrix.shape[0]} documents × {similarity_matrix.shape[1]} attributes")
        
        # Convert similarities to probabilities using softmax
        print("\n" + "=" * 80)
        print("COMPUTING PROBABILITY DISTRIBUTIONS")
        print("=" * 80)
        
        # Softmax to convert similarities to probabilities
        exp_sims = np.exp(similarity_matrix)
        probabilities = exp_sims / exp_sims.sum(axis=1, keepdims=True)
        
        print("  ✓ Converted similarities to probability distributions (softmax)")
        
        # Create result data
        results = []
        for i, doc_name in enumerate(doc_names):
            # Find primary attribute (highest probability)
            primary_idx = np.argmax(probabilities[i])
            primary_attribute = attribute_names[primary_idx]
            primary_prob = float(probabilities[i, primary_idx])
            
            row = {
                'Document': doc_name,
                'Original_Policy_Area': doc_areas[i],
                'Primary_Attribute': primary_attribute,
                'Primary_Probability': primary_prob
            }
            
            # Add probabilities for each attribute
            for j, attr_name in enumerate(attribute_names):
                row[f'{attr_name}_probability'] = float(probabilities[i, j])
                row[f'{attr_name}_similarity'] = float(similarity_matrix[i, j])
            
            results.append(row)
        
        return results
    
    def analyze(self, results_dir: str = "output/bills", 
                output_dir: str = "policy_attribute_distributions") -> Dict:
        """
        Run complete analysis.
        
        Args:
            results_dir: Directory containing bill documents
            output_dir: Directory to save results
            
        Returns:
            Dictionary with results
        """
        print("=" * 80)
        print("POLICY ATTRIBUTE DISTRIBUTION ANALYSIS")
        print("=" * 80)
        
        # Load documents
        documents = self.load_all_documents(results_dir)
        
        # Calculate probabilities
        results = self.calculate_attribute_probabilities(documents)
        
        # Save results
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        self._save_results(results, output_path)
        
        print("\n" + "=" * 80)
        print("✅ ANALYSIS COMPLETE")
        print("=" * 80)
        
        return {
            'total_documents': len(results),
            'policy_attributes': list(POLICY_ATTRIBUTE_DEFINITIONS.keys()),
            'results': results
        }
    
    def _save_results(self, results: List[Dict], output_path: Path):
        """Save results to CSV and JSON files."""
        
        print("\n" + "=" * 80)
        print("SAVING RESULTS")
        print("=" * 80)
        
        # Save CSV
        csv_file = output_path / "policy_attribute_distribution_table.csv"
        
        # Get fieldnames
        attribute_names = list(POLICY_ATTRIBUTE_DEFINITIONS.keys())
        fieldnames = ['Document', 'Original_Policy_Area', 'Primary_Attribute', 'Primary_Probability']
        fieldnames += [f'{attr}_probability' for attr in attribute_names]
        fieldnames += [f'{attr}_similarity' for attr in attribute_names]
        
        with open(csv_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        
        print(f"✅ Saved CSV: {csv_file}")
        
        # Save JSON
        json_file = output_path / "policy_attribute_distribution_results.json"
        
        json_data = {
            "total_documents": len(results),
            "policy_attributes": attribute_names,
            "attribute_definitions": POLICY_ATTRIBUTE_DEFINITIONS,
            "embedding_model": self.embedding_model_name,
            "method": "cosine_similarity + softmax",
            "documents": results
        }
        
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Saved JSON: {json_file}")
        
        # Save summary
        summary_file = output_path / "analysis_summary.txt"
        
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("POLICY ATTRIBUTE DISTRIBUTION ANALYSIS SUMMARY\n")
            f.write("=" * 80 + "\n\n")
            
            f.write(f"Total Documents: {len(results)}\n")
            f.write(f"Policy Attributes: {len(attribute_names)}\n")
            f.write(f"Embedding Model: {self.embedding_model_name}\n")
            f.write(f"Method: Cosine similarity + Softmax normalization\n\n")
            
            f.write("-" * 80 + "\n")
            f.write("PRIMARY ATTRIBUTE DISTRIBUTION\n")
            f.write("-" * 80 + "\n\n")
            
            # Count by primary attribute
            by_primary = {}
            for row in results:
                primary = row['Primary_Attribute']
                if primary not in by_primary:
                    by_primary[primary] = []
                by_primary[primary].append(row['Document'])
            
            for attr, docs in sorted(by_primary.items()):
                f.write(f"\n{attr.replace('_', ' ').title()} ({len(docs)} documents):\n")
                for doc in sorted(docs):
                    matching_row = next(r for r in results if r['Document'] == doc)
                    prob = matching_row['Primary_Probability']
                    f.write(f"  • {doc} (prob: {prob:.4f})\n")
            
            f.write("\n" + "=" * 80 + "\n")
            f.write("INTERPRETATION\n")
            f.write("=" * 80 + "\n\n")
            f.write("Probabilities sum to 1.0 for each document (via softmax).\n")
            f.write("Higher probability = stronger semantic alignment with that attribute.\n\n")
            f.write("Each document has:\n")
            f.write("  • Probability scores for all 5 policy attributes\n")
            f.write("  • Raw cosine similarity scores (0-1 range)\n")
            f.write("  • Primary attribute classification\n\n")
        
        print(f"✅ Saved summary: {summary_file}")


def main():
    """Run policy attribute distribution analysis."""
    analyzer = PolicyAttributeAnalyzer(embedding_model_name="all-MiniLM-L6-v2")
    results = analyzer.analyze(
        results_dir="output/bills",
        output_dir="policy_attribute_distributions"
    )
    print(f"\n✅ Analyzed {results['total_documents']} documents across {len(results['policy_attributes'])} policy attributes")


if __name__ == "__main__":
    main()

