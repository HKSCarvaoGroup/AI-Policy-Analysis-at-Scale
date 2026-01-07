"""
Embedding Visualization Tool

This module creates visualizations from embedding analysis results:
- Similarity network graphs
- Clustering visualizations (t-SNE/UMAP)
- Similarity heatmaps
- Cross-policy area comparisons
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.colors import LinearSegmentedColormap
    import seaborn as sns
    from sklearn.manifold import TSNE
    from sklearn.decomposition import PCA
    import networkx as nx
except ImportError:
    print("Warning: Visualization libraries not installed.")
    print("Install with: pip install matplotlib seaborn scikit-learn networkx")
    raise


class EmbeddingVisualizer:
    """
    Creates visualizations from embedding analysis results.
    """
    
    def __init__(self, embedding_results_dir: str = "embedding_results"):
        """
        Initialize visualizer.
        
        Args:
            embedding_results_dir: Directory containing embedding results
        """
        self.embedding_results_dir = Path(embedding_results_dir)
        self.policy_areas = [
            "antitrust",
            "national_security",
            "safety_security",
            "industrial_policy",
            "public_interest"
        ]
        self.color_map = {
            "antitrust": "#FF6B6B",
            "national_security": "#4ECDC4",
            "safety_security": "#45B7D1",
            "industrial_policy": "#FFA07A",
            "public_interest": "#98D8C8"
        }
    
    def load_embedding_data(self, policy_area: str) -> Optional[Dict]:
        """
        Load embedding data for a policy area.
        
        Args:
            policy_area: Policy area name
            
        Returns:
            Dictionary with embeddings, document names, and similarity data
        """
        policy_path = self.embedding_results_dir / policy_area
        
        if not policy_path.exists():
            print(f"Warning: No embedding results found for {policy_area}")
            return None
        
        # Load JSON results
        json_path = policy_path / "embedding_results.json"
        if not json_path.exists():
            print(f"Warning: embedding_results.json not found for {policy_area}")
            return None
        
        with open(json_path, 'r', encoding='utf-8') as f:
            results = json.load(f)
        
        # Load embeddings matrix
        embeddings_path = policy_path / "embeddings.npy"
        if not embeddings_path.exists():
            print(f"Warning: embeddings.npy not found for {policy_area}")
            return None
        
        embeddings_matrix = np.load(embeddings_path)
        
        # Load document names
        doc_names_path = policy_path / "document_names.json"
        if not doc_names_path.exists():
            print(f"Warning: document_names.json not found for {policy_area}")
            return None
        
        with open(doc_names_path, 'r', encoding='utf-8') as f:
            doc_names = json.load(f)
        
        return {
            "embeddings": embeddings_matrix,
            "document_names": doc_names,
            "similarities": results.get("document_similarities", {}),
            "policy_area": policy_area,
            "num_documents": results.get("num_documents", len(doc_names)),
            "average_similarity": results.get("average_similarity", 0.0)
        }
    
    def create_similarity_network(self, policy_area: str, similarity_threshold: float = 0.7,
                                 output_path: Optional[str] = None, figsize: Tuple[int, int] = (12, 10)):
        """
        Create a network graph showing document similarities.
        
        Args:
            policy_area: Policy area to visualize
            similarity_threshold: Minimum similarity to draw an edge
            output_path: Path to save the figure (if None, displays)
            figsize: Figure size
        """
        data = self.load_embedding_data(policy_area)
        if data is None:
            return
        
        # Create network graph
        G = nx.Graph()
        
        # Add nodes
        doc_names = data["document_names"]
        for doc_name in doc_names:
            # Shorten document names for display
            short_name = doc_name.split("_")[0] if "_" in doc_name else doc_name[:20]
            G.add_node(doc_name, label=short_name)
        
        # Add edges based on similarity
        similarities = data["similarities"]
        for doc_name, similar_docs in similarities.items():
            for sim_info in similar_docs:
                sim_doc = sim_info["document"]
                sim_score = sim_info["similarity"]
                
                if sim_score >= similarity_threshold:
                    G.add_edge(doc_name, sim_doc, weight=sim_score)
        
        # Create figure
        plt.figure(figsize=figsize)
        
        # Use spring layout for better visualization
        pos = nx.spring_layout(G, k=1, iterations=50, seed=42)
        
        # Draw nodes
        nx.draw_networkx_nodes(G, pos, 
                              node_color=self.color_map.get(policy_area, "#888888"),
                              node_size=500,
                              alpha=0.8)
        
        # Draw edges with width proportional to similarity
        edges = G.edges()
        weights = [G[u][v]['weight'] for u, v in edges]
        nx.draw_networkx_edges(G, pos,
                              width=[w * 3 for w in weights],
                              alpha=0.3,
                              edge_color='gray')
        
        # Draw labels
        labels = {node: G.nodes[node]['label'] for node in G.nodes()}
        nx.draw_networkx_labels(G, pos, labels, font_size=8, font_weight='bold')
        
        plt.title(f"Document Similarity Network: {policy_area.replace('_', ' ').title()}\n"
                 f"(Threshold: {similarity_threshold}, {len(G.edges())} connections)",
                 fontsize=14, fontweight='bold', pad=20)
        plt.axis('off')
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"  ✓ Saved network graph to {output_path}")
        else:
            plt.show()
        
        plt.close()
    
    def create_clustering_visualization(self, policy_area: str, method: str = "tsne",
                                       output_path: Optional[str] = None,
                                       figsize: Tuple[int, int] = (10, 8)):
        """
        Create a 2D clustering visualization using dimensionality reduction.
        
        Args:
            policy_area: Policy area to visualize
            method: "tsne" or "pca"
            output_path: Path to save the figure
            figsize: Figure size
        """
        data = self.load_embedding_data(policy_area)
        if data is None:
            return
        
        embeddings = data["embeddings"]
        doc_names = data["document_names"]
        
        # Check for invalid embeddings (all zeros or NaN)
        if np.all(embeddings == 0) or np.any(np.isnan(embeddings)) or np.any(np.isinf(embeddings)):
            print(f"  Warning: Invalid embeddings detected for {policy_area}, skipping visualization")
            return
        
        # Check if embeddings have variance (if all same, t-SNE will fail)
        if np.var(embeddings) < 1e-10:
            print(f"  Warning: No variance in embeddings for {policy_area}, using PCA instead")
            method = "pca"
        
        # Reduce dimensionality
        try:
            if method.lower() == "tsne":
                # Use smaller perplexity for small datasets
                perplexity = min(30, max(5, (len(doc_names) - 1) // 3))
                reducer = TSNE(n_components=2, random_state=42, perplexity=perplexity)
                reduced = reducer.fit_transform(embeddings)
                method_name = "t-SNE"
            else:
                reducer = PCA(n_components=2, random_state=42)
                reduced = reducer.fit_transform(embeddings)
                method_name = "PCA"
        except Exception as e:
            print(f"  Warning: {method} failed for {policy_area}: {e}, trying PCA instead")
            reducer = PCA(n_components=2, random_state=42)
            reduced = reducer.fit_transform(embeddings)
            method_name = "PCA"
        
        # Create figure
        plt.figure(figsize=figsize)
        
        # Plot points
        color = self.color_map.get(policy_area, "#888888")
        plt.scatter(reduced[:, 0], reduced[:, 1], 
                   c=color, alpha=0.6, s=100, edgecolors='black', linewidths=1)
        
        # Add labels for a subset of points (to avoid clutter)
        if len(doc_names) <= 20:
            # Label all if few documents
            for i, doc_name in enumerate(doc_names):
                short_name = doc_name.split("_")[0] if "_" in doc_name else doc_name[:15]
                plt.annotate(short_name, (reduced[i, 0], reduced[i, 1]),
                           fontsize=7, alpha=0.7)
        else:
            # Label only some points
            for i in range(0, len(doc_names), max(1, len(doc_names) // 10)):
                short_name = doc_names[i].split("_")[0] if "_" in doc_names[i] else doc_names[i][:15]
                plt.annotate(short_name, (reduced[i, 0], reduced[i, 1]),
                           fontsize=7, alpha=0.7)
        
        plt.title(f"{method_name} Clustering: {policy_area.replace('_', ' ').title()}\n"
                 f"({len(doc_names)} documents)",
                 fontsize=14, fontweight='bold', pad=20)
        plt.xlabel(f"{method_name} Component 1", fontsize=11)
        plt.ylabel(f"{method_name} Component 2", fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"  ✓ Saved clustering visualization to {output_path}")
        else:
            plt.show()
        
        plt.close()
    
    def create_similarity_heatmap(self, policy_area: str, max_docs: int = 20,
                                  output_path: Optional[str] = None,
                                  figsize: Tuple[int, int] = (12, 10)):
        """
        Create a heatmap of document similarities.
        
        Args:
            policy_area: Policy area to visualize
            max_docs: Maximum number of documents to show (for readability)
            output_path: Path to save the figure
            figsize: Figure size
        """
        data = self.load_embedding_data(policy_area)
        if data is None:
            return
        
        embeddings = data["embeddings"]
        doc_names = data["document_names"]
        
        # Limit number of documents for readability
        if len(doc_names) > max_docs:
            doc_names = doc_names[:max_docs]
            embeddings = embeddings[:max_docs]
        
        # Calculate similarity matrix
        similarity_matrix = np.zeros((len(doc_names), len(doc_names)))
        for i in range(len(doc_names)):
            for j in range(len(doc_names)):
                if i == j:
                    similarity_matrix[i, j] = 1.0
                else:
                    # Cosine similarity
                    vec1 = embeddings[i]
                    vec2 = embeddings[j]
                    dot_product = np.dot(vec1, vec2)
                    norm1 = np.linalg.norm(vec1)
                    norm2 = np.linalg.norm(vec2)
                    if norm1 > 0 and norm2 > 0:
                        similarity_matrix[i, j] = dot_product / (norm1 * norm2)
        
        # Create figure
        plt.figure(figsize=figsize)
        
        # Shorten document names for display
        short_names = [name.split("_")[0] if "_" in name else name[:20] for name in doc_names]
        
        # Create heatmap
        sns.heatmap(similarity_matrix, 
                   xticklabels=short_names,
                   yticklabels=short_names,
                   cmap='YlOrRd',
                   annot=False,
                   fmt='.2f',
                   cbar_kws={'label': 'Cosine Similarity'},
                   square=True,
                   linewidths=0.5)
        
        plt.title(f"Document Similarity Heatmap: {policy_area.replace('_', ' ').title()}\n"
                 f"({len(doc_names)} documents)",
                 fontsize=14, fontweight='bold', pad=20)
        plt.xticks(rotation=45, ha='right', fontsize=8)
        plt.yticks(rotation=0, fontsize=8)
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"  ✓ Saved heatmap to {output_path}")
        else:
            plt.show()
        
        plt.close()
    
    def create_cross_policy_comparison(self, output_path: Optional[str] = None,
                                      figsize: Tuple[int, int] = (14, 10)):
        """
        Create a visualization comparing all policy areas.
        
        Args:
            output_path: Path to save the figure
            figsize: Figure size
        """
        all_embeddings = []
        all_labels = []
        all_policy_areas = []
        
        # Load embeddings from all policy areas
        for policy_area in self.policy_areas:
            data = self.load_embedding_data(policy_area)
            if data is None:
                continue
            
            embeddings = data["embeddings"]
            doc_names = data["document_names"]
            
            # Skip invalid embeddings
            if np.all(embeddings == 0) or np.any(np.isnan(embeddings)) or np.any(np.isinf(embeddings)):
                print(f"  Skipping {policy_area} due to invalid embeddings")
                continue
            
            all_embeddings.append(embeddings)
            all_labels.extend(doc_names)
            all_policy_areas.extend([policy_area] * len(doc_names))
        
        if not all_embeddings:
            print("No valid embedding data found for any policy area")
            return
        
        # Combine all embeddings
        combined_embeddings = np.vstack(all_embeddings)
        
        # Check for variance
        if np.var(combined_embeddings) < 1e-10:
            print("  Warning: No variance in combined embeddings, using PCA")
            reducer = PCA(n_components=2, random_state=42)
            reduced = reducer.fit_transform(combined_embeddings)
            method_name = "PCA"
        else:
            # Reduce to 2D using t-SNE
            print("  Computing t-SNE for cross-policy visualization...")
            try:
                tsne = TSNE(n_components=2, random_state=42, perplexity=30)
                reduced = tsne.fit_transform(combined_embeddings)
                method_name = "t-SNE"
            except Exception as e:
                print(f"  Warning: t-SNE failed: {e}, using PCA instead")
                reducer = PCA(n_components=2, random_state=42)
                reduced = reducer.fit_transform(combined_embeddings)
                method_name = "PCA"
        
        # Create figure
        plt.figure(figsize=figsize)
        
        # Plot each policy area with different color
        for policy_area in self.policy_areas:
            indices = [i for i, area in enumerate(all_policy_areas) if area == policy_area]
            if indices:
                color = self.color_map.get(policy_area, "#888888")
                plt.scatter(reduced[indices, 0], reduced[indices, 1],
                           c=color, label=policy_area.replace('_', ' ').title(),
                           alpha=0.6, s=100, edgecolors='black', linewidths=1)
        
        plt.title(f"Cross-Policy Area Comparison ({method_name})\n"
                 f"({len(all_labels)} total documents)",
                 fontsize=16, fontweight='bold', pad=20)
        plt.xlabel(f"{method_name} Component 1", fontsize=12)
        plt.ylabel(f"{method_name} Component 2", fontsize=12)
        plt.legend(loc='best', fontsize=10, framealpha=0.9)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"  ✓ Saved cross-policy comparison to {output_path}")
        else:
            plt.show()
        
        plt.close()
    
    def visualize_all(self, output_dir: str = "embedding_visualizations"):
        """
        Create all visualizations for all policy areas.
        
        Args:
            output_dir: Directory to save all visualizations
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print("=" * 70)
        print("CREATING EMBEDDING VISUALIZATIONS")
        print("=" * 70)
        
        # Create visualizations for each policy area
        for policy_area in self.policy_areas:
            data = self.load_embedding_data(policy_area)
            if data is None:
                continue
            
            print(f"\n{policy_area.upper()}:")
            
            # Check if embeddings are valid before creating visualizations
            embeddings = data["embeddings"]
            if np.all(embeddings == 0) or np.any(np.isnan(embeddings)) or np.any(np.isinf(embeddings)):
                print(f"  Skipping visualizations for {policy_area} due to invalid embeddings")
                continue
            
            # Network graph
            network_path = output_path / f"{policy_area}_network.png"
            self.create_similarity_network(policy_area, 
                                         similarity_threshold=0.7,
                                         output_path=str(network_path))
            
            # Clustering (t-SNE)
            tsne_path = output_path / f"{policy_area}_tsne.png"
            self.create_clustering_visualization(policy_area, 
                                                method="tsne",
                                                output_path=str(tsne_path))
            
            # Heatmap (if not too many documents)
            if data["num_documents"] <= 30:
                heatmap_path = output_path / f"{policy_area}_heatmap.png"
                self.create_similarity_heatmap(policy_area,
                                              max_docs=min(20, data["num_documents"]),
                                              output_path=str(heatmap_path))
        
        # Cross-policy comparison
        print(f"\nCROSS-POLICY COMPARISON:")
        comparison_path = output_path / "cross_policy_comparison.png"
        self.create_cross_policy_comparison(output_path=str(comparison_path))
        
        print("\n" + "=" * 70)
        print(f"All visualizations saved to: {output_dir}/")
        print("=" * 70)


def main():
    """Create all visualizations from embedding results."""
    visualizer = EmbeddingVisualizer()
    visualizer.visualize_all()


if __name__ == "__main__":
    main()

