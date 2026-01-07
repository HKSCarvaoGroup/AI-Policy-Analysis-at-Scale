"""
Policy Area Classification using Embedding-Based Similarity

This script compares all bills to one-paragraph working definitions of each
policy area to determine which policy area each bill best matches.
"""

import json
import os
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
import numpy as np
import sys

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

try:
    from openai import OpenAI
    from dotenv import load_dotenv
except ImportError as e:
    print(f"Warning: Required libraries not installed. Install with: pip install openai python-dotenv")
    print(f"Error: {e}")

from src.analysis.embedding_analysis import EmbeddingAnalyzer
from src.core.subsection_parser import SubsectionParser

# Load environment variables
load_dotenv()


# One-paragraph working definitions for each policy area
POLICY_AREA_DEFINITIONS = {
    "national_security": (
        "National security in AI policy addresses the protection of the United States "
        "from threats posed by adversaries leveraging AI for espionage, cyberwarfare, "
        "disinformation, and military advantage. It encompasses safeguarding critical "
        "infrastructure, ensuring technological sovereignty through export controls and "
        "supply chain resilience, and maintaining U.S. leadership in the global AI race. "
        "This category highlights the strategic dimension of AI as both a national "
        "defense tool and a geopolitical asset."
    ),
    "safety_security": (
        "Safety and security emphasize protecting people and systems from direct harms "
        "caused by AI deployment. It includes requirements for testing and evaluation "
        "(such as red teaming and safety benchmarks), incident reporting, human oversight, "
        "cybersecurity measures, and third-party audits. Policies in this domain focus "
        "on minimizing risks ranging from bias and fraud to catastrophic system failures, "
        "ensuring that AI adoption aligns with principles of robustness, transparency, "
        "and accountability."
    ),
    "antitrust": (
        "Antitrust in AI policy seeks to prevent excessive market concentration and ensure "
        "fair competition within the AI sector. It involves scrutiny of mergers and "
        "acquisitions, promoting interoperability and open standards, expanding fair access "
        "to datasets, and allocating enforcement resources to regulators like the FTC and "
        "DOJ. This category reflects concerns that unchecked dominance by a few large "
        "players could stifle innovation, limit consumer choice, and concentrate economic "
        "and political power."
    ),
    "public_interest": (
        "The public interest category encompasses policies designed to safeguard civil "
        "liberties, consumer protections, equity, and transparency in the use of AI. It "
        "prioritizes privacy and data rights, algorithmic fairness, accessibility, "
        "explainability, and the protection of human rights. Civil society stakeholders, "
        "in particular, emphasize trust, accountability, and inclusion as preconditions "
        "for AI adoption, urging governance structures that advance the broader public "
        "good while balancing innovation with democratic safeguards."
    ),
    "industrial_policy": (
        "Industrial policy refers to strategic measures that strengthen U.S. competitiveness "
        "and economic resilience in the global AI economy. It includes investments in R&D, "
        "workforce development, domestic manufacturing, supply chain security, and "
        "infrastructure such as public compute capacity. By fostering public-private "
        "partnerships and enabling small and medium enterprises (SMEs), this category seeks "
        "to position the U.S. as a global leader in AI while supporting job creation and "
        "innovation across industries."
    )
}


class PolicyAreaClassifier:
    """
    Classifies bills into policy areas using embedding-based similarity.
    """
    
    def __init__(self, embedding_model: str = "text-embedding-3-large", 
                 results_dir: str = "results", use_subsections: bool = True):
        """
        Initialize classifier.
        
        Args:
            embedding_model: OpenAI embedding model to use
            results_dir: Directory containing labeled bills
            use_subsections: If True, parse bills into subsections for more granular analysis
        """
        self.results_dir = Path(results_dir)
        self.embedding_analyzer = EmbeddingAnalyzer(model=embedding_model)
        self.use_subsections = use_subsections
        self.subsection_parser = SubsectionParser() if use_subsections else None
        self.policy_embeddings = {}  # {policy_area: embedding_vector}
        self.bill_embeddings = {}  # {bill_name: embedding_vector}
        
    def load_bills(self) -> Dict[str, List[Tuple[str, str]]]:
        """
        Load all bills from results directory.
        
        Returns:
            Dictionary mapping policy area to list of (bill_name, text) tuples
        """
        print("=" * 80)
        print("LOADING BILLS")
        print("=" * 80)
        
        all_bills = {}
        policy_areas = ["antitrust", "national_security", "safety_security", 
                       "industrial_policy", "public_interest"]
        
        for policy_area in policy_areas:
            policy_path = self.results_dir / policy_area
            
            if not policy_path.exists():
                print(f"\n⚠️  Policy area '{policy_area}' not found, skipping...")
                continue
            
            print(f"\n📁 Loading {policy_area}...")
            documents = self.embedding_analyzer.load_documents_from_policy_area(
                policy_area,
                results_dir=str(self.results_dir)
            )
            
            if documents:
                all_bills[policy_area] = documents
                print(f"  ✓ Loaded {len(documents)} bills")
            else:
                print(f"  ⚠️  No bills found in {policy_area}")
        
        total = sum(len(bills) for bills in all_bills.values())
        print(f"\n✅ Loaded {total} total bills from {len(all_bills)} policy areas")
        
        return all_bills
    
    def generate_policy_area_embeddings(self) -> Dict[str, np.ndarray]:
        """
        Generate embeddings for all policy area definitions.
        
        Returns:
            Dictionary mapping policy_area to embedding vector
        """
        print("\n" + "=" * 80)
        print("GENERATING POLICY AREA DEFINITION EMBEDDINGS")
        print("=" * 80)
        
        definitions = []
        area_names = []
        
        for area_name, definition in POLICY_AREA_DEFINITIONS.items():
            definitions.append(definition)
            area_names.append(area_name)
        
        print(f"\n🔢 Generating embeddings for {len(definitions)} policy area definitions...")
        embeddings = self.embedding_analyzer.generate_embeddings(definitions)
        
        policy_embeddings = {}
        for name, embedding in zip(area_names, embeddings):
            policy_embeddings[name] = np.array(embedding)
        
        print(f"  ✓ Generated {len(embeddings)} embeddings")
        
        return policy_embeddings
    
    def generate_bill_embeddings(self, bills: Dict[str, List[Tuple[str, str]]]) -> Dict[str, Union[np.ndarray, List[np.ndarray]]]:
        """
        Generate embeddings for all bills.
        Uses subsection-level analysis if enabled, otherwise falls back to chunking.
        
        Args:
            bills: Dictionary mapping policy area to list of (name, text) tuples
            
        Returns:
            Dictionary mapping bill_name to embedding vector (single) or list of embeddings (subsections/chunks)
        """
        print("\n" + "=" * 80)
        print("GENERATING BILL EMBEDDINGS")
        if self.use_subsections:
            print("Using subsection-level analysis for more granular matching")
        print("=" * 80)
        
        bill_embeddings = {}
        
        for policy_area, docs in bills.items():
            for name, text in docs:
                if self.use_subsections and self.subsection_parser:
                    # Parse into subsections (semantic units)
                    print(f"  📄 Parsing {name} into subsections...")
                    parsed = self.subsection_parser.parse_bill(text)
                    subsections = parsed['subsections']
                    
                    if subsections:
                        print(f"    → Found {len(subsections)} subsections")
                        
                        # Get subsection texts
                        subsection_texts = [sub['text'] for sub in subsections]
                        
                        # Embed each subsection separately (for max pooling)
                        subsection_embeddings = self.embedding_analyzer.generate_embeddings(
                            subsection_texts, 
                            batch_size=10
                        )
                        subsection_embeddings = [np.array(emb) for emb in subsection_embeddings]
                        
                        # Store as list of subsection embeddings (for max pooling)
                        bill_embeddings[name] = subsection_embeddings
                        print(f"    ✓ Stored {len(subsections)} subsection embeddings (will use max pooling)")
                    else:
                        # Fallback: embed entire text if no subsections found
                        print(f"    ⚠️  No subsections found, embedding entire text")
                        embeddings_list = self.embedding_analyzer.generate_embeddings([text])
                        bill_embeddings[name] = np.array(embeddings_list[0])
                else:
                    # Fallback to chunking approach (original method)
                    chunk_size = 25000
                    overlap = 5000
                    
                    # Check if bill needs chunking
                    if len(text) <= chunk_size:
                        # Short bill - embed directly
                        embeddings_list = self.embedding_analyzer.generate_embeddings([text])
                        bill_embeddings[name] = np.array(embeddings_list[0])
                    else:
                        # Long bill - use chunking (store chunks separately for max pooling)
                        print(f"  📄 Chunking {name} ({len(text):,} chars)...")
                        chunks = []
                        start = 0
                        while start < len(text):
                            end = min(start + chunk_size, len(text))
                            chunk = text[start:end]
                            chunks.append(chunk)
                            # Move to next chunk with overlap
                            if end >= len(text):
                                break
                            start = end - overlap  # Overlap with previous chunk
                            if start < 0:
                                start = 0
                        
                        print(f"    → Split into {len(chunks)} chunks")
                        
                        # Embed each chunk (store separately for max pooling)
                        chunk_embeddings = self.embedding_analyzer.generate_embeddings(chunks, batch_size=5)
                        chunk_embeddings = [np.array(emb) for emb in chunk_embeddings]
                        
                        # Store chunk embeddings as list (for max pooling comparison)
                        bill_embeddings[name] = chunk_embeddings
                        print(f"    ✓ Stored {len(chunks)} chunk embeddings (will use max pooling)")
        
        print(f"\n  ✓ Generated embeddings for {len(bill_embeddings)} bills")
        
        return bill_embeddings
    
    def compute_similarities(self, bill_embeddings: Dict[str, np.ndarray],
                           policy_embeddings: Dict[str, np.ndarray]) -> Dict:
        """
        Compute similarity between each bill and each policy area definition.
        
        Args:
            bill_embeddings: Dictionary mapping bill_name to embedding
            policy_embeddings: Dictionary mapping policy_area to embedding
            
        Returns:
            Dictionary with similarity scores and classifications
        """
        print("\n" + "=" * 80)
        print("COMPUTING SIMILARITIES")
        print("=" * 80)
        
        results = {}
        
        for bill_name, bill_emb in bill_embeddings.items():
            bill_scores = {}
            
            # Check if bill has multiple chunk embeddings (list) or single embedding (array)
            is_chunked = isinstance(bill_emb, list)
            
            # Compare bill to each policy area
            for policy_area, policy_emb in policy_embeddings.items():
                # Check if embeddings are valid (not all zeros)
                if np.allclose(policy_emb, 0):
                    similarity = 0.0
                elif is_chunked:
                    # Max pooling: compare each chunk separately, take maximum similarity
                    chunk_similarities = []
                    for chunk_emb in bill_emb:
                        if np.allclose(chunk_emb, 0):
                            continue
                        chunk_sim = self.embedding_analyzer.calculate_cosine_similarity(
                            chunk_emb.tolist(),
                            policy_emb.tolist()
                        )
                        chunk_similarities.append(chunk_sim)
                    
                    # Use maximum similarity across all chunks
                    similarity = max(chunk_similarities) if chunk_similarities else 0.0
                else:
                    # Single embedding (short bill)
                    if np.allclose(bill_emb, 0):
                        similarity = 0.0
                    else:
                        similarity = self.embedding_analyzer.calculate_cosine_similarity(
                            bill_emb.tolist(),
                            policy_emb.tolist()
                        )
                
                bill_scores[policy_area] = float(similarity)
            
            # Find top policy area
            sorted_areas = sorted(
                bill_scores.items(),
                key=lambda x: x[1],
                reverse=True
            )
            
            results[bill_name] = {
                "bill_name": bill_name,
                "policy_area_scores": bill_scores,
                "top_policy_area": sorted_areas[0][0] if sorted_areas else None,
                "top_score": sorted_areas[0][1] if sorted_areas else 0.0,
                "sorted_areas": [[area, score] for area, score in sorted_areas]
            }
        
        print(f"  ✓ Computed similarities for {len(results)} bills")
        
        return results
    
    def classify_bills(self) -> Dict:
        """
        Complete classification pipeline.
        
        Returns:
            Dictionary with all classification results
        """
        # Load bills
        bills = self.load_bills()
        
        # Generate embeddings
        policy_embeddings = self.generate_policy_area_embeddings()
        bill_embeddings = self.generate_bill_embeddings(bills)
        
        # Compute similarities
        classifications = self.compute_similarities(bill_embeddings, policy_embeddings)
        
        # Convert embeddings to lists for JSON serialization
        # Handle both single embeddings (arrays) and chunked embeddings (lists of arrays)
        def convert_embedding(emb):
            if isinstance(emb, list):
                # List of chunk embeddings
                return [chunk.tolist() for chunk in emb]
            else:
                # Single embedding
                return emb.tolist()
        
        return {
            "policy_area_embeddings": {k: v.tolist() for k, v in policy_embeddings.items()},
            "bill_embeddings": {k: convert_embedding(v) for k, v in bill_embeddings.items()},
            "classifications": classifications
        }
    
    def save_results(self, results: Dict, output_dir: str = "policy_area_classification_results"):
        """
        Save classification results to files.
        
        Args:
            results: Classification results dictionary
            output_dir: Output directory
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save JSON
        json_path = output_path / "classification_results.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        # Save individual bill classification files
        for bill_name, classification in results["classifications"].items():
            # Create safe filename
            safe_name = bill_name.replace("/", "_").replace(" ", "_").replace(":", "_")
            json_path = output_path / f"{safe_name}_classification.json"
            
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(classification, f, indent=2, ensure_ascii=False)
            
            # Create summary file
            summary_path = output_path / f"{safe_name}_classification_summary.txt"
            with open(summary_path, 'w', encoding='utf-8') as f:
                f.write("=" * 80 + "\n")
                f.write("POLICY AREA CLASSIFICATION RESULTS\n")
                f.write("=" * 80 + "\n\n")
                f.write(f"Bill: {bill_name}\n")
                f.write(f"Top Policy Area: {classification['top_policy_area']}\n")
                f.write(f"Top Score: {classification['top_score']:.4f}\n\n")
                
                f.write("-" * 80 + "\n")
                f.write("POLICY AREA SCORES (Sorted by Score)\n")
                f.write("-" * 80 + "\n\n")
                
                for area, score in classification['sorted_areas']:
                    f.write(f"{area.upper().replace('_', ' '):30s}: {score:.4f}\n")
        
        # Save overall summary
        summary_path = output_path / "classification_summary.txt"
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("POLICY AREA CLASSIFICATION SUMMARY\n")
            f.write("=" * 80 + "\n\n")
            
            # Count bills by top policy area
            area_counts = {}
            for bill_name, classification in results["classifications"].items():
                top_area = classification["top_policy_area"]
                area_counts[top_area] = area_counts.get(top_area, 0) + 1
            
            f.write("Bills Classified by Top Policy Area:\n")
            f.write("-" * 80 + "\n")
            for area in sorted(POLICY_AREA_DEFINITIONS.keys()):
                count = area_counts.get(area, 0)
                f.write(f"{area.upper().replace('_', ' '):30s}: {count} bills\n")
            
            f.write("\n" + "=" * 80 + "\n")
            f.write("ALL BILL CLASSIFICATIONS\n")
            f.write("=" * 80 + "\n\n")
            
            # Sort bills by top score
            sorted_bills = sorted(
                results["classifications"].items(),
                key=lambda x: x[1]["top_score"],
                reverse=True
            )
            
            for bill_name, classification in sorted_bills:
                f.write(f"{bill_name:60s} | Top: {classification['top_policy_area']:20s} | Score: {classification['top_score']:.4f}\n")
        
        print(f"\n💾 Results saved to: {output_path}/")
        print(f"   - classification_results.json")
        print(f"   - classification_summary.txt")
        print(f"   - {len(results['classifications'])} individual bill classification files")


def main():
    """Run policy area classification."""
    print("=" * 80)
    print("POLICY AREA CLASSIFICATION")
    print("=" * 80)
    
    try:
        classifier = PolicyAreaClassifier(embedding_model="text-embedding-3-large")
        results = classifier.classify_bills()
        classifier.save_results(results)
        
        print("\n" + "=" * 80)
        print("CLASSIFICATION COMPLETE")
        print("=" * 80)
        
    except ValueError as e:
        print(f"\n✗ Error: {e}")
        print("\nTo set up your OpenAI API key:")
        print("1. Get an API key from https://platform.openai.com/api-keys")
        print("2. Add it to your .env file: OPENAI_API_KEY=your-key-here")
        return


if __name__ == "__main__":
    main()

