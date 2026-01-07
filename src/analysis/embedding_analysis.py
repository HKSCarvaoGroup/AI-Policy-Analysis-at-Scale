"""
OpenAI Text Embedding Analysis

This module generates text embeddings using OpenAI's embedding API
and performs similarity analysis on preprocessed bill documents.
"""

import json
import os
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import numpy as np

try:
    from openai import OpenAI
    from dotenv import load_dotenv
    import os
except ImportError:
    print("Warning: Required libraries not installed. Install with: pip install openai python-dotenv")
    raise

# Load environment variables
load_dotenv()


class EmbeddingAnalyzer:
    """
    Performs text embedding analysis using OpenAI's embedding API.
    """
    
    def __init__(self, model: str = "text-embedding-3-large", api_key: Optional[str] = None):
        """
        Initialize embedding analyzer.
        
        Args:
            model: OpenAI embedding model to use (default: "text-embedding-3-large")
                   Options: "text-embedding-3-small", "text-embedding-3-large", 
                           "text-embedding-ada-002"
            api_key: OpenAI API key (if None, will try to load from environment)
        """
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        
        if not self.api_key:
            raise ValueError(
                "OpenAI API key not found. Please set OPENAI_API_KEY environment variable "
                "or pass it as a parameter. You can also add it to a .env file."
            )
        
        self.client = OpenAI(api_key=self.api_key)
        self.embeddings = {}
        self.documents = {}
        self.embedding_dim = None
    
    def load_documents_from_policy_area(self, policy_area: str, results_dir: str = "results") -> List[Tuple[str, str]]:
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
        
        # Find all JSON result files
        json_files = list(policy_path.glob("*_results.json"))
        
        for json_file in json_files:
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # Get document identifier
                bill_info = data.get("bill_info", {})
                doc_name = bill_info.get("bill_number", json_file.stem)
                
                # Try to get raw text from raw_text file first (more complete)
                raw_text_file = json_file.parent / f"{json_file.stem.replace('_results', '')}_raw_text.txt"
                if raw_text_file.exists():
                    with open(raw_text_file, 'r', encoding='utf-8') as f:
                        raw_text = f.read()
                else:
                    # Fallback: reconstruct from tokens if raw text not available
                    tokens = data.get("tokens", [])
                    raw_text = " ".join(tokens)
                
                if raw_text and len(raw_text.strip()) > 0:
                    documents.append((doc_name, raw_text))
                    print(f"  Loaded {doc_name}: {len(raw_text):,} characters")
                else:
                    print(f"  Warning: No text found in {json_file.name}")
            
            except Exception as e:
                print(f"  Error loading {json_file.name}: {e}")
        
        return documents
    
    def generate_embeddings(self, texts: List[str], batch_size: int = 100) -> List[List[float]]:
        """
        Generate embeddings for a list of texts using OpenAI API.
        
        Args:
            texts: List of text strings to embed
            batch_size: Number of texts to process in each API call (max 2048)
        
        Returns:
            List of embedding vectors
        """
        all_embeddings = []
        
        print(f"  Generating embeddings using {self.model}...")
        
        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_num = (i // batch_size) + 1
            total_batches = (len(texts) + batch_size - 1) // batch_size
            
            try:
                response = self.client.embeddings.create(
                    model=self.model,
                    input=batch
                )
                
                batch_embeddings = [item.embedding for item in response.data]
                all_embeddings.extend(batch_embeddings)
                
                print(f"    Batch {batch_num}/{total_batches}: {len(batch)} texts embedded")
            
            except Exception as e:
                error_msg = str(e)
                print(f"    ✗ Error in batch {batch_num}: {error_msg}")
                
                # If it's a token limit error, try processing one at a time with truncation
                if "token" in error_msg.lower() or "context length" in error_msg.lower():
                    print(f"    ⚠ Token limit exceeded, processing batch individually with truncation...")
                    for text in batch:
                        try:
                            # Truncate to ~8000 tokens (roughly 26k chars, leaving margin)
                            truncated_text = text[:26000] if len(text) > 26000 else text
                            response = self.client.embeddings.create(
                                model=self.model,
                                input=[truncated_text]
                            )
                            all_embeddings.append(response.data[0].embedding)
                        except Exception as e2:
                            print(f"      ✗ Failed to embed individual text: {e2}")
                            # Add zero vector as placeholder
                            all_embeddings.append([0.0] * (self.embedding_dim or 1536))
                else:
                    # For other errors, add zero vectors as placeholders
                    for _ in batch:
                        all_embeddings.append([0.0] * (self.embedding_dim or 1536))
        
        # Set embedding dimension if not already set
        if all_embeddings and self.embedding_dim is None:
            self.embedding_dim = len(all_embeddings[0])
        
        return all_embeddings
    
    def calculate_cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """
        Calculate cosine similarity between two vectors.
        
        Args:
            vec1: First embedding vector
            vec2: Second embedding vector
        
        Returns:
            Cosine similarity score (0-1)
        """
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)
        
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(dot_product / (norm1 * norm2))
    
    def find_most_similar_documents(self, embeddings: Dict[str, List[float]], 
                                   top_n: int = 5) -> Dict[str, List[Tuple[str, float]]]:
        """
        Find most similar documents for each document.
        
        Args:
            embeddings: Dictionary mapping document names to embeddings
            top_n: Number of most similar documents to return
        
        Returns:
            Dictionary mapping document names to list of (similar_doc, similarity_score) tuples
        """
        doc_names = list(embeddings.keys())
        similarity_scores = {}
        
        for doc_name in doc_names:
            similarities = []
            doc_embedding = embeddings[doc_name]
            
            for other_doc in doc_names:
                if other_doc != doc_name:
                    similarity = self.calculate_cosine_similarity(
                        doc_embedding, 
                        embeddings[other_doc]
                    )
                    similarities.append((other_doc, similarity))
            
            # Sort by similarity (descending) and take top N
            similarities.sort(key=lambda x: x[1], reverse=True)
            similarity_scores[doc_name] = similarities[:top_n]
        
        return similarity_scores
    
    def analyze_policy_area(self, policy_area: str, results_dir: str = "results",
                           output_dir: str = "embedding_results", top_n: int = 5) -> Dict:
        """
        Perform embedding analysis on a policy area.
        
        Args:
            policy_area: Name of the policy area
            results_dir: Base results directory
            output_dir: Directory to save embedding results
            top_n: Number of most similar documents to find
        
        Returns:
            Dictionary with analysis results
        """
        print(f"\n{'='*70}")
        print(f"Embedding Analysis: {policy_area.upper()}")
        print(f"{'='*70}")
        
        # Load documents
        print(f"\n1. Loading documents from {policy_area}...")
        documents = self.load_documents_from_policy_area(policy_area, results_dir)
        
        if len(documents) < 1:
            print(f"  Warning: No documents found in {policy_area}")
            return None
        
        print(f"  ✓ Loaded {len(documents)} documents")
        
        # Prepare texts for embedding
        print(f"\n2. Preparing texts for embedding...")
        doc_names = [name for name, _ in documents]
        doc_texts = [text for _, text in documents]
        
        # Use chunking for long texts to ensure 100% coverage
        # OpenAI has token limits: 8191 tokens max for all embedding models
        # We use chunking with overlap to preserve full content
        chunk_size = 25000  # Leave margin for token limit
        overlap = 5000  # Overlap between chunks to preserve context
        
        # Process each document with chunking if needed
        all_embeddings = []
        final_doc_names = []
        
        for doc_name, text in zip(doc_names, doc_texts):
            if len(text) <= chunk_size:
                # Short document - embed directly
                embeddings_list = self.generate_embeddings([text], batch_size=10)
                all_embeddings.append(embeddings_list[0])
                final_doc_names.append(doc_name)
            else:
                # Long document - use chunking
                print(f"  📄 Chunking {doc_name} ({len(text):,} chars)...")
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
                
                # Embed each chunk
                chunk_embeddings = self.generate_embeddings(chunks, batch_size=5)
                chunk_embeddings = [np.array(emb) for emb in chunk_embeddings]
                
                # Aggregate using mean pooling (average of all chunks)
                aggregated = np.mean(chunk_embeddings, axis=0)
                all_embeddings.append(aggregated.tolist())
                final_doc_names.append(doc_name)
                print(f"    ✓ Aggregated {len(chunks)} chunk embeddings")
        
        # Generate embeddings
        print(f"\n3. Generating embeddings...")
        embeddings_list = all_embeddings
        doc_names = final_doc_names
        
        if len(embeddings_list) != len(documents):
            print(f"  ✗ Error: Expected {len(documents)} embeddings, got {len(embeddings_list)}")
            return None
        
        # Store embeddings in dictionary
        embeddings_dict = {name: emb for name, emb in zip(doc_names, embeddings_list)}
        
        print(f"  ✓ Generated {len(embeddings_list)} embeddings")
        print(f"  ✓ Embedding dimension: {len(embeddings_list[0])}")
        
        # Store for later use
        self.embeddings[policy_area] = embeddings_dict
        self.documents[policy_area] = documents
        
        # Calculate similarities
        print(f"\n4. Calculating document similarities...")
        similarity_scores = self.find_most_similar_documents(embeddings_dict, top_n=top_n)
        print(f"  ✓ Calculated similarities for all document pairs")
        
        # Calculate average similarity
        all_similarities = []
        for doc_name, similarities in similarity_scores.items():
            for _, sim_score in similarities:
                all_similarities.append(sim_score)
        
        avg_similarity = np.mean(all_similarities) if all_similarities else 0.0
        
        # Save results
        print(f"\n5. Saving results...")
        results = self._save_results(
            policy_area, embeddings_dict, similarity_scores, 
            avg_similarity, output_dir, top_n
        )
        
        print(f"\n✓ Analysis complete for {policy_area}")
        
        return results
    
    def _save_results(self, policy_area: str, embeddings_dict: Dict[str, List[float]],
                     similarity_scores: Dict[str, List[Tuple[str, float]]],
                     avg_similarity: float, output_dir: str, top_n: int) -> Dict:
        """
        Save embedding analysis results to files.
        
        Args:
            policy_area: Policy area name
            embeddings_dict: Dictionary of document embeddings
            similarity_scores: Document similarity scores
            avg_similarity: Average similarity across all documents
            output_dir: Output directory
            top_n: Number of top similar documents
        
        Returns:
            Results dictionary
        """
        # Create output directory
        output_path = Path(output_dir) / policy_area
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Create results dictionary (without full embeddings to save space)
        results = {
            "policy_area": policy_area,
            "model": self.model,
            "embedding_dimension": len(list(embeddings_dict.values())[0]) if embeddings_dict else 0,
            "num_documents": len(embeddings_dict),
            "average_similarity": float(avg_similarity),
            "document_similarities": {
                doc_name: [
                    {"document": sim_doc, "similarity": float(sim_score)}
                    for sim_doc, sim_score in similarities
                ]
                for doc_name, similarities in similarity_scores.items()
            }
        }
        
        # Save JSON (without full embeddings)
        json_path = output_path / "embedding_results.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        # Save embeddings separately (as numpy array for efficiency)
        embeddings_path = output_path / "embeddings.npy"
        # Create a matrix: rows = documents, columns = embedding dimensions
        doc_names = list(embeddings_dict.keys())
        embedding_matrix = np.array([embeddings_dict[name] for name in doc_names])
        np.save(embeddings_path, embedding_matrix)
        
        # Save document names mapping
        doc_names_path = output_path / "document_names.json"
        with open(doc_names_path, 'w', encoding='utf-8') as f:
            json.dump(doc_names, f, indent=2, ensure_ascii=False)
        
        # Save human-readable summary
        summary_path = output_path / "embedding_summary.txt"
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write(f"OPENAI EMBEDDING ANALYSIS RESULTS: {policy_area.upper()}\n")
            f.write("=" * 80 + "\n\n")
            
            f.write(f"Model: {self.model}\n")
            f.write(f"Number of Documents: {len(embeddings_dict)}\n")
            f.write(f"Embedding Dimension: {results['embedding_dimension']}\n")
            f.write(f"Average Similarity: {avg_similarity:.4f}\n\n")
            
            f.write("-" * 80 + "\n")
            f.write(f"TOP {top_n} MOST SIMILAR DOCUMENTS FOR EACH DOCUMENT\n")
            f.write("-" * 80 + "\n\n")
            
            for doc_name, similarities in similarity_scores.items():
                f.write(f"{doc_name}:\n")
                for i, (sim_doc, sim_score) in enumerate(similarities, 1):
                    f.write(f"  {i}. {sim_doc:60s} (similarity: {sim_score:.4f})\n")
                f.write("\n")
        
        print(f"  ✓ Results saved to: {output_path}/")
        print(f"    - embedding_results.json")
        print(f"    - embedding_summary.txt")
        print(f"    - embeddings.npy (numpy array)")
        print(f"    - document_names.json")
        
        return results


def main():
    """Run embedding analysis on all policy areas."""
    print("=" * 70)
    print("OPENAI TEXT EMBEDDING ANALYSIS")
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
    # You can change the model to:
    # - "text-embedding-3-small" (cheaper, 1536 dimensions)
    # - "text-embedding-3-large" (more expensive, 3072 dimensions)
    # - "text-embedding-ada-002" (older model, 1536 dimensions)
    try:
        analyzer = EmbeddingAnalyzer(model="text-embedding-3-large")
    except ValueError as e:
        print(f"\n✗ Error: {e}")
        print("\nTo set up your OpenAI API key:")
        print("1. Get an API key from https://platform.openai.com/api-keys")
        print("2. Add it to your .env file: OPENAI_API_KEY=your-key-here")
        print("3. Or set it as an environment variable: export OPENAI_API_KEY=your-key-here")
        return
    
    all_results = {}
    
    # Analyze each policy area
    for policy_area in policy_areas:
        try:
            results = analyzer.analyze_policy_area(
                policy_area=policy_area,
                results_dir="results",
                output_dir="embedding_results",
                top_n=5  # Top 5 most similar documents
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
        print(f"  Embedding Dimension: {results['embedding_dimension']}")
        print(f"  Average Similarity: {results['average_similarity']:.4f}")
    
    print("\n" + "=" * 70)
    print("All results saved to: embedding_results/<policy_area>/")
    print("=" * 70)


if __name__ == "__main__":
    main()


