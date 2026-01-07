"""
Rubric Variable Validation using Embedding-Based Concept Clustering

This script validates rubric variables by:
1. Embedding each policy document
2. Creating definition prompts for each rubric variable
3. Computing similarity between policies and variables
4. Identifying clusters to validate variable meaningfulness
"""

import json
import os
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
from collections import defaultdict
import numpy as np
from itertools import combinations

try:
    from openai import OpenAI
    from dotenv import load_dotenv
except ImportError as e:
    print(f"Warning: Required libraries not installed. Install with: pip install openai python-dotenv")
    print(f"Error: {e}")

import sys
from pathlib import Path

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.analysis.embedding_analysis import EmbeddingAnalyzer
from src.core.subsection_parser import SubsectionParser

# Load environment variables
load_dotenv()


# Rubric definitions
RUBRIC_VARIABLES = {
    "safety_security": {
        "Testing & Evaluation Requirements": {
            "weight": 0.20,
            "definition": "Measures whether the policy mandates structured pre-deployment evaluation of AI systems, including model validation, red-teaming, simulation testing, or external benchmarking to assess safety, performance, and reliability. Signals include mentions of testing before deployment, safety benchmarks, evaluation frameworks, sandboxing, adversarial testing, validation protocols, red team, alignment tests, or model certification. High score: Bill establishes required safety testing procedures for high-impact AI systems and sets measurable standards or third-party evaluation protocols prior to commercial or government deployment."
        },
        "Incident Reporting & Transparency": {
            "weight": 0.15,
            "definition": "Captures obligations for AI developers, operators, or agencies to report safety incidents, malfunctions, or harmful outcomes, as well as mandates for public disclosure of incidents or model information. Signals include language about incident reporting, adverse event, model failure disclosure, transparency reports, or post-deployment accountability. High score: Includes mandatory incident reporting timelines, specifies responsible entities, and requires public summaries or regulator notifications for system failures or misuse."
        },
        "Human Oversight & Accountability": {
            "weight": 0.15,
            "definition": "Evaluates whether AI systems must operate under human supervision and whether clear human or organizational accountability is established for outcomes or automated decisions. Signals include phrases like human-in-the-loop, human-on-the-loop, responsible official, operator accountability, or decision oversight. High score: Policy ensures humans can intervene, override, or audit AI decisions, and identifies responsible parties for harms or errors."
        },
        "Cybersecurity Provisions": {
            "weight": 0.15,
            "definition": "Addresses technical and operational measures protecting AI models, data, and infrastructure from cyber threats, data poisoning, adversarial attacks, or unauthorized model access. Signals include mentions of robustness, resilience, security certification, cyber hygiene, adversarial robustness, or protection against tampering. High score: Requires security-by-design principles, encryption standards, or continuous vulnerability assessments for AI systems."
        },
        "Risk Categorization / Tiered Obligations": {
            "weight": 0.10,
            "definition": "Assesses whether the bill differentiates regulatory burdens by risk level (e.g., low-, medium-, high-risk AI systems), defining criteria and obligations accordingly. Signals include references to risk-based approach, tiered compliance, high-risk categories, or critical AI systems. High score: Defines clear thresholds or categories based on application domain, societal impact, or model capabilities, linking them to proportionate obligations."
        },
        "Third-Party Audits & Compliance": {
            "weight": 0.15,
            "definition": "Examines whether the policy mandates or encourages independent audits, certifications, or external compliance assessments for AI systems. Signals include language about external audit, certification body, compliance verification, AI assurance, or independent review. High score: Requires accredited external audits, periodic compliance checks, and/or certification of safety or ethical conformity."
        },
        "Public Safety Protections": {
            "weight": 0.10,
            "definition": "Captures direct provisions to prevent or mitigate AI-driven harms to individuals or the public, including physical safety, fraud prevention, or algorithmic bias mitigation in safety-critical sectors. Signals include mentions of harm to individuals, fraud detection, public health and safety, autonomous vehicles, medical AI safety. High score: Bill explicitly establishes penalties or recall authority for unsafe AI products or services, or mandates consumer protection mechanisms."
        }
    },
    "national_security": {
        "Defense & Military Applications": {
            "weight": 0.20,
            "definition": "Addresses development, regulation, or ethical use of AI in defense operations, autonomous weapons, battlefield systems, or national defense planning. Signals include references to Department of Defense, autonomous weapons, AI in military decision-making, dual-use technologies. High score: Creates oversight or R&D frameworks for AI-enabled defense capabilities and aligns them with national or international security principles."
        },
        "Critical Infrastructure Protection": {
            "weight": 0.20,
            "definition": "Measures the degree to which the policy strengthens the security of essential systems (energy, healthcare, transport, communications, finance) against AI-related vulnerabilities or attacks. Signals include mentions of critical infrastructure, cyber-physical systems, energy grid, transportation safety, resilience. High score: Includes security standards, monitoring systems, or resilience frameworks to mitigate AI-related infrastructure threats."
        },
        "Export Controls & Tech Sovereignty": {
            "weight": 0.15,
            "definition": "Assesses the bill's focus on export control mechanisms, domestic production capacity, and sovereignty over AI supply chains (chips, compute, datasets). Signals include references to export restrictions, dual-use controls, technology sovereignty, supply chain independence. High score: Expands or modernizes export control frameworks (e.g., EAR/ECRA) or includes funding to strengthen domestic AI component manufacturing."
        },
        "Foreign Influence & Espionage": {
            "weight": 0.15,
            "definition": "Addresses protection from adversarial AI misuse for espionage, propaganda, or election interference. Signals include mentions of foreign interference, information warfare, counterintelligence, or disinformation campaigns. High score: Includes proactive counterintelligence or information integrity initiatives to mitigate foreign misuse of AI."
        },
        "Cyber Defense & Resilience": {
            "weight": 0.15,
            "definition": "Evaluates measures enhancing national cyber defense, integrating AI for threat detection and response, or preventing AI-enabled attacks. Signals include references to AI-driven cybersecurity, automated defense systems, threat intelligence sharing, or cyber resilience. High score: Establishes AI-enabled cyber defense frameworks or national incident response integration using AI systems."
        },
        "Interagency & International Coordination": {
            "weight": 0.15,
            "definition": "Captures coordination mechanisms across U.S. agencies or with international allies (e.g., NATO, UN, OECD) to manage AI governance or security risks. Signals include mentions of international cooperation, NATO coordination, interagency task force, joint research partnerships. High score: Formalizes multi-agency or allied governance bodies for AI safety, defense, or technology sharing."
        }
    },
    "antitrust": {
        "Market Concentration & Dominance": {
            "weight": 0.25,
            "definition": "Evaluates efforts to limit monopolistic control by large AI firms, encourage competition, and prevent single-entity dominance. Signals include mentions of antitrust, market concentration, barriers to entry, dominant platforms. High score: Proposes breakup authorities, platform accountability measures, or enhanced HHI (Herfindahl–Hirschman Index) reporting for AI markets."
        },
        "Interoperability & Open Standards": {
            "weight": 0.20,
            "definition": "Assesses whether the bill promotes open technical standards, interoperability, data portability, and open APIs to reduce vendor lock-in. Signals include references to open standards, data portability, API access, open ecosystems. High score: Requires standardization through NIST or equivalent bodies, ensuring data or model interoperability."
        },
        "Merger & Acquisition Scrutiny": {
            "weight": 0.20,
            "definition": "Examines whether mergers and acquisitions in the AI sector are subject to stronger antitrust or national security reviews. Signals include mentions of merger review, antitrust enforcement, FTC/DOJ oversight, or killer acquisitions. High score: Strengthens reporting requirements and interagency review for large tech acquisitions involving AI assets."
        },
        "Data Access & Sharing Provisions": {
            "weight": 0.15,
            "definition": "Focuses on enabling fair access to data resources for small firms, researchers, and the public to avoid data monopolies. Signals include mentions of data sharing frameworks, non-discriminatory access, public data repositories. High score: Establishes mandatory or incentivized data-sharing frameworks across industries while safeguarding privacy."
        },
        "Competition Enforcement Resources": {
            "weight": 0.20,
            "definition": "Assesses whether the bill provides additional staffing, budgets, or legal authorities to agencies (FTC, DOJ, EU equivalents) for AI-related market oversight. Signals include references to FTC resources, competition bureau funding, digital markets enforcement. High score: Includes explicit budget allocations or authorizations to strengthen enforcement of competition law in AI markets."
        }
    },
    "public_interest": {
        "Consumer Protection": {
            "weight": 0.20,
            "definition": "Evaluates provisions that prevent consumer harm, misinformation, fraud, or misuse of AI technologies. Signals include consumer safety, misinformation, deepfake labeling, fraud prevention, AI misuse in financial systems. High score: Establishes enforcement powers or penalties for deceptive or harmful AI-driven products or communications."
        },
        "Privacy & Data Rights": {
            "weight": 0.20,
            "definition": "Measures the strength of user data protection, consent requirements, and data ownership rights. Signals include references to data privacy, consent, ownership, user control, data governance. High score: Includes strong consent mechanisms, right-to-delete provisions, and clear enforcement mechanisms for violations."
        },
        "Bias & Fairness": {
            "weight": 0.20,
            "definition": "Evaluates efforts to detect and mitigate algorithmic bias, discrimination, or inequity in AI systems. Signals include mentions of algorithmic fairness, nondiscrimination, equity, or impact assessment. High score: Mandates impact assessments or algorithmic audits for bias across sectors like housing, employment, or finance."
        },
        "Accessibility & Inclusion": {
            "weight": 0.15,
            "definition": "Addresses digital divide issues and promotes equitable access to AI benefits for underrepresented or rural communities. Signals include digital inclusion, broadband access, rural technology, accessibility standards. High score: Funds inclusive digital infrastructure or training initiatives to expand access to AI-driven services."
        },
        "Transparency & Explainability": {
            "weight": 0.15,
            "definition": "Assesses requirements for model explainability, documentation, and interpretability of AI decisions. Signals include explainable AI, model documentation, transparency reporting, user right to explanation. High score: Mandates documentation standards or public model cards explaining data, limitations, and decision logic."
        },
        "Civil Liberties & Human Rights": {
            "weight": 0.10,
            "definition": "Ensures AI policies protect constitutional rights, due process, free speech, and human dignity in algorithmic contexts. Signals include mentions of civil liberties, due process, freedom of expression, human rights protections. High score: Includes explicit legal guardrails against AI misuse for surveillance, censorship, or discrimination."
        }
    },
    "industrial_policy": {
        "R&D Investment & Incentives": {
            "weight": 0.20,
            "definition": "Assesses public funding, grants, tax credits, or incentives to advance AI research and innovation. Signals include R&D grants, innovation hubs, public-private partnerships, research funding. High score: Creates large-scale funding mechanisms or dedicated R&D programs for AI and emerging technologies."
        },
        "Domestic Manufacturing & Supply Chains": {
            "weight": 0.20,
            "definition": "Measures support for domestic semiconductor fabrication, AI hardware production, and resilient supply chains. Signals include semiconductor manufacturing, supply chain security, onshoring, compute sovereignty. High score: Invests in domestic chip production or critical component manufacturing to reduce foreign dependence."
        },
        "Workforce Development": {
            "weight": 0.20,
            "definition": "Evaluates workforce training, education, and reskilling programs for AI-related jobs. Signals include workforce training, apprenticeships, STEM education, AI literacy, upskilling. High score: Funds national training initiatives and integrates AI education across secondary, higher, and vocational programs."
        },
        "Infrastructure & Compute Capacity": {
            "weight": 0.15,
            "definition": "Addresses physical and digital infrastructure needed for AI, including public compute clusters, broadband, and cloud services. Signals include national compute infrastructure, public cloud, high-performance computing, AI research networks. High score: Funds national data centers or public compute resources (e.g., CalCompute, NAIRR) to democratize access."
        },
        "Global Competitiveness": {
            "weight": 0.15,
            "definition": "Assesses how the policy strengthens U.S. or regional leadership in the global AI race through trade, standards, or innovation diplomacy. Signals include global competitiveness, AI leadership, export competitiveness, innovation diplomacy. High score: Creates programs to promote U.S. AI exports, alliances, or participation in international standards bodies."
        },
        "SME & Startup Support": {
            "weight": 0.10,
            "definition": "Measures assistance for small and medium enterprises (SMEs) or startups via funding, simplified regulation, or resource access. Signals include startup support, small business grants, innovation clusters, procurement access. High score: Includes capital programs, regulatory flexibility, or procurement preferences to grow SME participation in AI."
        }
    }
}


class RubricValidator:
    """
    Validates rubric variables using embedding-based concept clustering.
    """
    
    def __init__(self, embedding_model: str = "text-embedding-3-large", 
                 results_dir: str = "results", use_subsections: bool = True):
        """
        Initialize rubric validator.
        
        Args:
            embedding_model: OpenAI embedding model to use
            results_dir: Directory containing labeled bills
            use_subsections: If True, parse bills into subsections for more granular analysis
        """
        self.results_dir = Path(results_dir)
        self.embedding_analyzer = EmbeddingAnalyzer(model=embedding_model)
        self.use_subsections = use_subsections
        self.subsection_parser = SubsectionParser() if use_subsections else None
        self.policy_embeddings = {}  # {policy_name: embedding_vector}
        self.variable_embeddings = {}  # {variable_name: embedding_vector}
        self.similarity_matrix = {}  # {policy_name: {variable_name: similarity}}
        
    def load_policies(self) -> Dict[str, List[Tuple[str, str]]]:
        """
        Load all policies from results directory.
        
        Returns:
            Dictionary mapping policy area to list of (policy_name, text) tuples
        """
        print("=" * 80)
        print("LOADING POLICIES")
        print("=" * 80)
        
        all_policies = {}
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
                all_policies[policy_area] = documents
                print(f"  ✓ Loaded {len(documents)} policies")
            else:
                print(f"  ⚠️  No policies found in {policy_area}")
        
        total = sum(len(policies) for policies in all_policies.values())
        print(f"\n✅ Loaded {total} total policies from {len(all_policies)} policy areas")
        
        return all_policies
    
    def generate_policy_embeddings(self, policies: Dict[str, List[Tuple[str, str]]]) -> Dict[str, Union[np.ndarray, List[np.ndarray]]]:
        """
        Generate embeddings for all policies.
        Uses subsection-level analysis if enabled, otherwise falls back to chunking.
        
        Args:
            policies: Dictionary mapping policy area to list of (name, text) tuples
            
        Returns:
            Dictionary mapping policy_name to embedding vector (single) or list of embeddings (subsections/chunks)
        """
        print("\n" + "=" * 80)
        print("GENERATING POLICY EMBEDDINGS")
        if self.use_subsections:
            print("Using subsection-level analysis for more granular matching")
        print("=" * 80)
        
        policy_embeddings = {}
        
        for policy_area, docs in policies.items():
            for name, text in docs:
                full_name = f"{policy_area}::{name}"
                
                if self.use_subsections and self.subsection_parser:
                    # Parse into subsections (semantic units)
                    print(f"  📄 Parsing {full_name} into subsections...")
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
                        policy_embeddings[full_name] = subsection_embeddings
                        print(f"    ✓ Stored {len(subsections)} subsection embeddings (will use max pooling)")
                    else:
                        # Fallback: embed entire text if no subsections found
                        print(f"    ⚠️  No subsections found, embedding entire text")
                        embeddings_list = self.embedding_analyzer.generate_embeddings([text], batch_size=10)
                        policy_embeddings[full_name] = np.array(embeddings_list[0])
                else:
                    # Fallback to chunking approach (original method)
                    chunk_size = 25000
                    overlap = 5000
                    
                    if len(text) <= chunk_size:
                        # Short policy - embed directly
                        embeddings_list = self.embedding_analyzer.generate_embeddings([text], batch_size=10)
                        policy_embeddings[full_name] = np.array(embeddings_list[0])
                    else:
                        # Long policy - use chunking
                        print(f"  📄 Chunking {full_name} ({len(text):,} chars)...")
                        chunks = []
                        start = 0
                        while start < len(text):
                            end = min(start + chunk_size, len(text))
                            chunk = text[start:end]
                            chunks.append(chunk)
                            if end >= len(text):
                                break
                            start = end - overlap
                            if start < 0:
                                start = 0
                        
                        print(f"    → Split into {len(chunks)} chunks")
                        chunk_embeddings = self.embedding_analyzer.generate_embeddings(chunks, batch_size=5)
                        chunk_embeddings = [np.array(emb) for emb in chunk_embeddings]
                        policy_embeddings[full_name] = chunk_embeddings
                        print(f"    ✓ Stored {len(chunks)} chunk embeddings (will use max pooling)")
        
        print(f"\n  ✓ Generated embeddings for {len(policy_embeddings)} policies")
        
        return policy_embeddings
    
    def generate_variable_embeddings(self) -> Dict[str, np.ndarray]:
        """
        Generate embeddings for all rubric variable definitions.
        
        Returns:
            Dictionary mapping variable_name to embedding vector
        """
        print("\n" + "=" * 80)
        print("GENERATING VARIABLE DEFINITION EMBEDDINGS")
        print("=" * 80)
        
        all_definitions = []
        variable_names = []
        
        for policy_area, variables in RUBRIC_VARIABLES.items():
            for var_name, var_info in variables.items():
                definition = var_info["definition"]
                full_name = f"{policy_area}::{var_name}"
                
                all_definitions.append(definition)
                variable_names.append(full_name)
        
        print(f"\n🔢 Generating embeddings for {len(all_definitions)} variable definitions...")
        embeddings = self.embedding_analyzer.generate_embeddings(all_definitions)
        
        variable_embeddings = {}
        for name, embedding in zip(variable_names, embeddings):
            variable_embeddings[name] = np.array(embedding)
        
        print(f"  ✓ Generated {len(embeddings)} embeddings")
        
        return variable_embeddings
    
    def compute_similarities(self, policy_embeddings: Dict[str, np.ndarray],
                           variable_embeddings: Dict[str, np.ndarray]) -> Dict:
        """
        Compute similarity between each policy and each variable.
        
        Args:
            policy_embeddings: Dictionary mapping policy_name to embedding
            variable_embeddings: Dictionary mapping variable_name to embedding
            
        Returns:
            Dictionary with similarity scores and analysis
        """
        print("\n" + "=" * 80)
        print("COMPUTING SIMILARITIES")
        print("=" * 80)
        
        similarity_matrix = {}
        policy_scores = defaultdict(list)
        variable_scores = defaultdict(list)
        
        for policy_name, policy_emb in policy_embeddings.items():
            similarity_matrix[policy_name] = {}
            
            # Check if policy has multiple chunk embeddings (list) or single embedding (array)
            is_chunked = isinstance(policy_emb, list)
            
            # Compare each bill to ALL rubric variables across ALL policy areas
            for var_name, var_emb in variable_embeddings.items():
                # Check if variable embedding is valid (not all zeros)
                if np.allclose(var_emb, 0):
                    similarity = 0.0
                elif is_chunked:
                    # Max pooling: compare each chunk separately, take maximum similarity
                    chunk_similarities = []
                    for chunk_emb in policy_emb:
                        if np.allclose(chunk_emb, 0):
                            continue
                        chunk_sim = self.embedding_analyzer.calculate_cosine_similarity(
                            chunk_emb.tolist(),
                            var_emb.tolist()
                        )
                        chunk_similarities.append(chunk_sim)
                    
                    # Use maximum similarity across all chunks
                    similarity = max(chunk_similarities) if chunk_similarities else 0.0
                else:
                    # Single embedding (short policy)
                    if np.allclose(policy_emb, 0):
                        similarity = 0.0
                    else:
                        similarity = self.embedding_analyzer.calculate_cosine_similarity(
                            policy_emb.tolist(),
                            var_emb.tolist()
                        )
                
                similarity_matrix[policy_name][var_name] = similarity
                policy_scores[policy_name].append(similarity)
                variable_scores[var_name].append(similarity)
        
        print(f"  ✓ Computed similarities for {len(similarity_matrix)} policies × variables")
        
        return {
            "similarity_matrix": similarity_matrix,
            "policy_scores": dict(policy_scores),
            "variable_scores": dict(variable_scores)
        }
    
    def analyze_clusters(self, similarity_data: Dict, 
                        policy_embeddings: Dict[str, np.ndarray]) -> Dict:
        """
        Analyze clustering patterns to validate variables.
        
        Args:
            similarity_data: Similarity computation results
            policy_embeddings: Policy embeddings for clustering
            
        Returns:
            Dictionary with cluster analysis results
        """
        print("\n" + "=" * 80)
        print("ANALYZING CLUSTERS")
        print("=" * 80)
        
        cluster_analysis = {}
        
        # Group by policy area
        for policy_area in RUBRIC_VARIABLES.keys():
            print(f"\n📊 Analyzing {policy_area}...")
            
            # Get policies and variables for this area
            area_policies = {name: emb for name, emb in policy_embeddings.items() 
                           if name.startswith(f"{policy_area}::")}
            area_variables = [var for var in RUBRIC_VARIABLES[policy_area].keys()]
            
            if not area_policies:
                continue
            
            # Create similarity vectors for each variable
            variable_vectors = {}
            for var_name in area_variables:
                full_var_name = f"{policy_area}::{var_name}"
                var_vector = []
                policy_list = []
                
                for policy_name in area_policies.keys():
                    similarity = similarity_data["similarity_matrix"].get(
                        policy_name, {}
                    ).get(full_var_name, 0.0)
                    var_vector.append(similarity)
                    policy_list.append(policy_name)
                
                variable_vectors[var_name] = {
                    "vector": np.array(var_vector),
                    "policies": policy_list
                }
            
            # Analyze clustering for each variable
            var_analysis = {}
            for var_name, var_data in variable_vectors.items():
                vector = var_data["vector"]
                
                # Calculate statistics
                mean_sim = float(np.mean(vector))
                std_sim = float(np.std(vector))
                max_sim = float(np.max(vector))
                min_sim = float(np.min(vector))
                
                # Identify high-similarity policies (top 30%)
                threshold = np.percentile(vector, 70)
                high_sim_policies = [
                    policy for policy, sim in zip(var_data["policies"], vector)
                    if sim >= threshold
                ]
                
                # Calculate cluster tightness (lower std = tighter cluster)
                cluster_tightness = 1.0 / (1.0 + std_sim)  # Normalized
                
                var_analysis[var_name] = {
                    "mean_similarity": mean_sim,
                    "std_similarity": std_sim,
                    "max_similarity": max_sim,
                    "min_similarity": min_sim,
                    "cluster_tightness": cluster_tightness,
                    "high_similarity_policies": high_sim_policies,
                    "num_high_sim": len(high_sim_policies)
                }
            
            # Calculate variable overlap (correlation between variables)
            overlap_matrix = {}
            var_names_list = list(variable_vectors.keys())
            for i, var1 in enumerate(var_names_list):
                for var2 in var_names_list[i+1:]:
                    vec1 = variable_vectors[var1]["vector"]
                    vec2 = variable_vectors[var2]["vector"]
                    
                    # Pearson correlation
                    correlation = float(np.corrcoef(vec1, vec2)[0, 1])
                    overlap_matrix[f"{var1} vs {var2}"] = correlation
            
            cluster_analysis[policy_area] = {
                "variables": var_analysis,
                "overlap_matrix": overlap_matrix,
                "num_policies": len(area_policies)
            }
        
        return cluster_analysis
    
    def compute_bill_scores(self, similarity_data: Dict) -> Dict:
        """
        Compute weighted scores for each bill across all policy area indices.
        
        Args:
            similarity_data: Similarity computation results
            
        Returns:
            Dictionary mapping bill_name to index scores
        """
        print("\n" + "=" * 80)
        print("COMPUTING BILL SCORES")
        print("=" * 80)
        
        bill_scores = {}
        similarity_matrix = similarity_data["similarity_matrix"]
        
        # Group by bill name (bills may appear in multiple policy areas)
        bills_dict = {}
        for policy_name, var_similarities in similarity_matrix.items():
            bill_name = policy_name.split("::")[1]
            if bill_name not in bills_dict:
                bills_dict[bill_name] = []
            bills_dict[bill_name].append((policy_name, var_similarities))
        
        # Compute scores for each unique bill across ALL policy area indices
        for bill_name, policy_entries in bills_dict.items():
            # Initialize bill scores
            bill_scores[bill_name] = {
                "bill_name": bill_name,
                "index_scores": {}
            }
            
            # For each policy area index, compute the score
            for policy_area, index_variables in RUBRIC_VARIABLES.items():
                index_score = 0.0
                variable_scores = {}
                
                for var_name, var_info in index_variables.items():
                    full_var_name = f"{policy_area}::{var_name}"
                    
                    # Get the maximum similarity across all policy entries for this bill
                    max_similarity = 0.0
                    for policy_name, var_similarities in policy_entries:
                        similarity = var_similarities.get(full_var_name, 0.0)
                        max_similarity = max(max_similarity, similarity)
                    
                    weight = var_info["weight"]
                    weighted_score = max_similarity * weight
                    
                    variable_scores[var_name] = {
                        "similarity": float(max_similarity),
                        "weight": weight,
                        "weighted_score": float(weighted_score)
                    }
                    
                    index_score += weighted_score
                
                # Calculate max possible score (sum of all weights)
                max_possible = sum(v["weight"] for v in index_variables.values())
                
                bill_scores[bill_name]["index_scores"][policy_area] = {
                    "variables": variable_scores,
                    "weighted_score": float(index_score),
                    "max_possible": float(max_possible),
                    "normalized_score": float(index_score / max_possible) if max_possible > 0 else 0.0
                }
        
        # Add sorted indices for each bill
        for bill_name in bill_scores:
            index_scores = bill_scores[bill_name]["index_scores"]
            sorted_indices = sorted(
                index_scores.items(),
                key=lambda x: x[1]["normalized_score"],
                reverse=True
            )
            bill_scores[bill_name]["sorted_indices"] = [
                [index_name, score["normalized_score"]]
                for index_name, score in sorted_indices
            ]
            if sorted_indices:
                bill_scores[bill_name]["top_index"] = sorted_indices[0][0]
                bill_scores[bill_name]["top_score"] = sorted_indices[0][1]["normalized_score"]
        
        print(f"  ✓ Computed scores for {len(bill_scores)} bills")
        
        return bill_scores
    
    def validate_rubric(self) -> Dict:
        """
        Complete rubric validation pipeline.
        
        Returns:
            Dictionary with all validation results
        """
        # Load policies
        policies = self.load_policies()
        
        # Generate embeddings
        policy_embeddings = self.generate_policy_embeddings(policies)
        variable_embeddings = self.generate_variable_embeddings()
        
        # Compute similarities
        similarity_data = self.compute_similarities(policy_embeddings, variable_embeddings)
        
        # Analyze clusters
        cluster_analysis = self.analyze_clusters(similarity_data, policy_embeddings)
        
        # Compute bill scores
        bill_scores = self.compute_bill_scores(similarity_data)
        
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
            "policy_embeddings": {k: convert_embedding(v) for k, v in policy_embeddings.items()},
            "variable_embeddings": {k: v.tolist() for k, v in variable_embeddings.items()},
            "similarity_data": similarity_data,
            "cluster_analysis": cluster_analysis,
            "bill_scores": bill_scores
        }
    
    def save_bill_scores(self, bill_scores: Dict, output_dir: str = "rubric_validation_results"):
        """
        Save individual bill scores to files.
        
        Args:
            bill_scores: Dictionary mapping bill_name to scores
            output_dir: Output directory
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save individual bill score files
        for bill_name, scores in bill_scores.items():
            # Create safe filename
            safe_name = bill_name.replace("/", "_").replace(" ", "_").replace(":", "_")
            json_path = output_path / f"{safe_name}_rubric_scores.json"
            
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(scores, f, indent=2, ensure_ascii=False)
            
            # Create summary file
            summary_path = output_path / f"{safe_name}_rubric_scores_summary.txt"
            with open(summary_path, 'w', encoding='utf-8') as f:
                f.write("=" * 80 + "\n")
                f.write("RUBRIC SCORING RESULTS\n")
                f.write("=" * 80 + "\n\n")
                f.write(f"Bill: {bill_name}\n")
                f.write(f"Top Index: {scores.get('top_index', 'N/A')}\n")
                f.write(f"Top Score: {scores.get('top_score', 0.0):.4f}\n\n")
                
                f.write("-" * 80 + "\n")
                f.write("INDEX SCORES (Sorted by Score)\n")
                f.write("-" * 80 + "\n\n")
                
                # Sort by score
                sorted_indices = scores.get("sorted_indices", [])
                for index_name, score in sorted_indices:
                    index_data = scores["index_scores"][index_name]
                    f.write(f"{index_name.upper()} INDEX: {score:.4f}\n")
                    
                    # Sort variables by weighted score
                    sorted_vars = sorted(
                        index_data["variables"].items(),
                        key=lambda x: x[1]["weighted_score"],
                        reverse=True
                    )
                    
                    for var_name, var_data in sorted_vars:
                        f.write(f"  {var_name:50s} | Similarity: {var_data['similarity']:.4f} | "
                               f"Weight: {var_data['weight']:.2f} | Weighted: {var_data['weighted_score']:.4f}\n")
                    f.write("\n")
        
        print(f"\n💾 Bill scores saved to: {output_path}/")
        print(f"   - {len(bill_scores)} bill score files")
    
    def save_results(self, results: Dict, output_dir: str = "rubric_validation_results"):
        """
        Save validation results to files.
        
        Args:
            results: Validation results dictionary
            output_dir: Output directory
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save JSON
        json_path = output_path / "validation_results.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        # Save bill scores separately
        if "bill_scores" in results:
            self.save_bill_scores(results["bill_scores"], output_dir)
        
        # Save human-readable summary
        summary_path = output_path / "validation_summary.txt"
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("RUBRIC VARIABLE VALIDATION RESULTS\n")
            f.write("=" * 80 + "\n\n")
            
            for policy_area, analysis in results["cluster_analysis"].items():
                f.write(f"\n{'='*80}\n")
                f.write(f"{policy_area.upper()} INDEX\n")
                f.write(f"{'='*80}\n\n")
                
                f.write(f"Number of Policies: {analysis['num_policies']}\n\n")
                
                f.write("-" * 80 + "\n")
                f.write("VARIABLE ANALYSIS\n")
                f.write("-" * 80 + "\n\n")
                
                # Sort variables by cluster tightness
                sorted_vars = sorted(
                    analysis["variables"].items(),
                    key=lambda x: x[1]["cluster_tightness"],
                    reverse=True
                )
                
                for var_name, var_data in sorted_vars:
                    f.write(f"{var_name}:\n")
                    f.write(f"  Mean Similarity: {var_data['mean_similarity']:.4f}\n")
                    f.write(f"  Std Deviation: {var_data['std_similarity']:.4f}\n")
                    f.write(f"  Cluster Tightness: {var_data['cluster_tightness']:.4f}\n")
                    f.write(f"  High Similarity Policies: {var_data['num_high_sim']}/{analysis['num_policies']}\n")
                    
                    # Interpretation
                    if var_data['cluster_tightness'] > 0.7:
                        f.write(f"  ✓ STRONG VARIABLE - Distinct cluster detected\n")
                    elif var_data['cluster_tightness'] > 0.5:
                        f.write(f"  ⚠ MODERATE VARIABLE - Some clustering, may need refinement\n")
                    else:
                        f.write(f"  ✗ WEAK VARIABLE - No clear cluster, consider refining\n")
                    f.write("\n")
                
                f.write("-" * 80 + "\n")
                f.write("VARIABLE OVERLAP (Correlation)\n")
                f.write("-" * 80 + "\n\n")
                
                # Sort overlaps by correlation
                sorted_overlaps = sorted(
                    analysis["overlap_matrix"].items(),
                    key=lambda x: abs(x[1]),
                    reverse=True
                )
                
                for pair, correlation in sorted_overlaps[:10]:  # Top 10 overlaps
                    f.write(f"{pair}: {correlation:.4f}\n")
                    if abs(correlation) > 0.7:
                        f.write(f"  ⚠ HIGH OVERLAP - Variables may be redundant\n")
                    elif abs(correlation) > 0.5:
                        f.write(f"  ⚠ MODERATE OVERLAP - Consider distinguishing\n")
                    f.write("\n")
        
        print(f"\n💾 Results saved to:")
        print(f"   - {json_path}")
        print(f"   - {summary_path}")


def main():
    """Run rubric validation."""
    print("=" * 80)
    print("RUBRIC VARIABLE VALIDATION")
    print("=" * 80)
    
    try:
        validator = RubricValidator(embedding_model="text-embedding-3-large")
        results = validator.validate_rubric()
        validator.save_results(results)
        
        print("\n" + "=" * 80)
        print("VALIDATION COMPLETE")
        print("=" * 80)
        
    except ValueError as e:
        print(f"\n✗ Error: {e}")
        print("\nTo set up your OpenAI API key:")
        print("1. Get an API key from https://platform.openai.com/api-keys")
        print("2. Add it to your .env file: OPENAI_API_KEY=your-key-here")
        return


if __name__ == "__main__":
    main()

