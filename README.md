# AI Policy Analysis at Scale

A multi-method NLP pipeline for analyzing legislative bills across five AI policy areas: **Safety & Security**, **National Security**, **Antitrust**, **Civil & Human Rights**, and **Industrial Policy**. The system scores bills against a detailed rubric of policy variables using three complementary approaches — TF-IDF, BERTopic, and semantic embeddings — and validates results with LLM-based benchmarking.

---

## Table of Contents

1. [Overview](#overview)
2. [Setup](#setup)
3. [Data Preparation](#data-preparation)
4. [Methodology](#methodology)
   - [Step 1: TF-IDF Analysis](#step-1-tf-idf-analysis)
   - [Step 2: BERTopic Topic Modeling](#step-2-bertopic-topic-modeling)
   - [Step 3: Embedding-Based Rubric Scoring](#step-3-embedding-based-rubric-scoring)
5. [Project Structure](#project-structure)
6. [Policy Areas & Rubric](#policy-areas--rubric)

---

## Overview

This project answers a core research question: **How well do proposed AI bills address specific policy dimensions?**

Each bill is evaluated against a rubric of ~30 policy variables (e.g., "Testing & Evaluation Requirements," "Market Concentration & Dominance," "Privacy & Data Rights") using three independent methods that capture different aspects of the text:

| Method | What It Captures | Where the Code Lives |
|--------|-----------------|---------------------|
| **TF-IDF** | Key distinguishing terms per bill; document-level similarity | `src/analysis/tfidf_analysis.py` (this repo) |
| **BERTopic** | Latent thematic topics across bills within each policy area | `kalm_rubric_validation_refactored.ipynb` (Google Colab) |
| **KaLM Embeddings** | Semantic similarity between bill text and rubric definitions | `kalm_rubric_validation_refactored.ipynb` (Google Colab) |

Results are cross-validated with LLM scoring (GPT-5.2, Claude Sonnet 4.5) on a subset of bills.

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the spaCy language model

```bash
python -m spacy download en_core_web_sm
# For better accuracy on legal text:
python -m spacy download en_core_web_lg
```

### 3. Configure API keys

The pipeline uses two optional APIs. Create a `.env` file from the template:

```bash
cp env.example .env
```

Then add your keys:

```
CONGRESS_API_KEY=your-congress-api-key    # For fetching bill text (https://api.congress.gov/sign-up)
OPENAI_API_KEY=your-openai-api-key        # For embedding analysis (optional, used in src/analysis/)
```

---

## Data Preparation

Before running analysis, you need bill text. There are three ways to obtain it:

### Option A: Fetch from the Congress API

```python
from src.core import CongressAPI, BillPreprocessor

api = CongressAPI()  # uses CONGRESS_API_KEY from .env
text = api.get_bill_text(congress=118, bill_type="hr", bill_number=1)

preprocessor = BillPreprocessor()
tokens = preprocessor.preprocess(text)
```

### Option B: Extract from local PDFs

```python
from src.core import PDFExtractor, BillPreprocessor

extractor = PDFExtractor(backend="pdfplumber")  # or "pymupdf"
text = extractor.extract_text("path/to/bill.pdf")

preprocessor = BillPreprocessor()
tokens = preprocessor.preprocess(text)
```

### Option C: Smart Fetcher (API first, PDF fallback)

```python
from src.core import BillFetcher, BillPreprocessor

fetcher = BillFetcher(prefer_api=True)
preprocessor = BillPreprocessor()

tokens = fetcher.fetch_and_preprocess(
    preprocessor=preprocessor,
    congress=118, bill_type="hr", bill_number=1,
    pdf_path="bills/hr1.pdf"  # fallback if API is unavailable
)
```

### Batch processing scripts

```bash
# Recommended: smart fetcher (API first, PDF fallback)
python scripts/process_bills_smart.py

# Or process from a specific source
python scripts/process_bills_from_source.py
```

Policy-area-specific scripts are also available in `scripts/` (e.g., `process_national_security_bills.py`, `process_safety_security_bills.py`).

---

## Methodology

### Step 1: TF-IDF Analysis

**Purpose:** Identify the most distinctive terms in each bill and measure lexical similarity between documents within a policy area.

**Where:** All TF-IDF code is in this repository.

#### How to run

```python
from src.analysis.tfidf_analysis import run_tfidf_analysis

# Run on a single policy area
# Expects preprocessed bill token files in output/bills/<policy_area>/
run_tfidf_analysis(policy_area="antitrust", results_dir="tfidf_results")
```

Or reprocess all bills and run the full pipeline:

```bash
python scripts/reprocess_and_analyze.py
```

#### What it does

1. Loads preprocessed bill tokens from each policy area directory.
2. Filters out legal boilerplate (e.g., "shall," "subsection," "pursuant") using a custom stop-word list.
3. Builds a TF-IDF matrix (up to 1,000 features) to surface terms that are important to a specific bill but rare across the corpus.
4. Computes pairwise cosine similarity between all documents in the policy area.
5. Outputs per-bill top terms, cross-document similarity matrices, and summary statistics.

#### Output

Results are saved to `tfidf_results/<policy_area>/`:
- `tfidf_summary.txt` — human-readable report with top terms per bill and similarity pairs.
- `tfidf_results.json` — machine-readable results (top terms, similarity scores).
- `tfidf_matrix_info.txt` — matrix dimensions and vocabulary size.

#### How to evaluate

- Look at the top 10 terms per bill: do they reflect the bill's actual subject matter?
- Check the similarity matrix: bills addressing similar topics should have higher cosine similarity.
- Compare across policy areas to see whether the vocabulary clearly distinguishes different policy domains.

---

### Step 2: BERTopic Topic Modeling

**Purpose:** Discover latent thematic topics within each policy area using transformer-based embeddings and clustering, going beyond bag-of-words to capture semantic meaning.

**Where:** The BERTopic analysis is run in the Colab notebook [`kalm_rubric_validation_refactored.ipynb`](kalm_rubric_validation_refactored.ipynb). Cells 46–109 contain the BERTopic pipeline. A standalone module is also available at `src/analysis/bertopic_analysis.py` for reference.

#### How to run

1. Open `kalm_rubric_validation_refactored.ipynb` in Google Colab (GPU runtime recommended).
2. Run the setup cells (Cells 0, 3) to install dependencies and mount Google Drive.
3. Run Cells 6–12 to load bills, chunk them, and generate embeddings with the KaLM model.
4. Run the BERTopic cells (starting around Cell 62) to train topic models.

#### What it does

1. Uses pre-computed KaLM embeddings (from Step 3) as the document representation.
2. Reduces dimensionality with UMAP (n_components=5, n_neighbors=15).
3. Clusters chunks using KMeans (forced to 10 topics per policy area for standardized comparison).
4. Extracts topic representations using c-TF-IDF with a strict custom vectorizer that filters out numeric tokens, section numbers, and legal boilerplate.
5. Runs per-policy-area topic modeling to discover themes specific to each domain.

#### How to evaluate

- Review the topic word lists: each topic should represent a coherent policy theme.
- Check that numeric noise (years, section numbers) is absent from topic representations.
- Compare discovered topics against the rubric variables — do the emergent topics align with the predefined policy dimensions?

---

### Step 3: Embedding-Based Rubric Scoring

**Purpose:** Score each bill against every rubric variable by measuring semantic similarity between bill text and detailed rubric definitions, producing a quantitative relevance score per variable.

**Where:** The primary embedding pipeline is in [`kalm_rubric_validation_refactored.ipynb`](kalm_rubric_validation_refactored.ipynb) (Cells 4–23). An earlier OpenAI-based version is available at `src/analysis/rubric_validation.py`.

#### How to run

1. Open `kalm_rubric_validation_refactored.ipynb` in Google Colab with a GPU runtime.
2. Run Cell 0 to install dependencies.
3. Run Cell 3 to mount Google Drive and verify bill files are accessible.
4. Run Cell 4 to load the verbose rubric definitions (31 variables across 5 policy areas).
5. Run Cell 5 to load the focused rubric definitions (28 query-based definitions).
6. Run Cell 6 to load the embedding model (`tencent/KaLM-Embedding-Gemma3-12B-2511`).
7. Run Cells 8–12 to chunk bills, embed rubrics, and embed bill chunks.
8. Run Cell 13 to compute cosine similarity scores using the max-chunk strategy.
9. Run Cell 15 to normalize scores into Z-scores.

#### What it does

1. **Rubric embedding:** Encodes each of the 31 verbose rubric definitions (detailed multi-paragraph descriptions of policy concepts) and 28 focused rubric queries into dense vector representations.
2. **Bill chunking:** Splits each bill into overlapping chunks (200 words, 50-word overlap) to handle texts that exceed the model's context window.
3. **Chunk embedding:** Embeds every chunk independently using the KaLM model.
4. **Max-chunk scoring:** For each (bill, rubric variable) pair, computes cosine similarity between the rubric embedding and every chunk embedding, then takes the **maximum** score. This ensures that a strong, specific provision is not diluted by unrelated text elsewhere in the bill.
5. **Z-score normalization:** Converts raw similarity scores into Z-scores to highlight bills that are statistical outliers for specific rubric variables.

#### LLM Benchmarking (validation)

A subset of bills is also scored using LLMs (GPT-5.2 and Claude Sonnet 4.5) for validation. The LLMs provide granular 0–100 scores for every rubric variable along with justifications, serving as a "gold standard" comparison. This code is in Cells 28–45 and 100–115 of the notebook.

#### How to evaluate

- Examine the cosine similarity heatmaps: bills should score highest on rubric variables matching their actual content.
- Check Z-score outliers (Z > 1.96): these are the statistically significant bill-variable associations.
- Compare embedding scores against LLM benchmark scores to assess correlation.
- Use the per-policy-area boxplots to understand score distributions and identify outliers.

---

## Project Structure

```
AI-Policy-Analysis-at-Scale/
├── README.md                                    # This file
├── requirements.txt                             # Python dependencies
├── setup.py                                     # Package setup
├── env.example                                  # Template for API keys
├── kalm_rubric_validation_refactored.ipynb      # Colab notebook (embedding + BERTopic + LLM benchmarking)
│
├── src/                                         # Source code
│   ├── core/                                    # Data ingestion & preprocessing
│   │   ├── congress_api.py                      #   Congress API client
│   │   ├── pdf_extractor.py                     #   PDF text extraction
│   │   ├── bill_fetcher.py                      #   Smart fetcher (API + PDF fallback)
│   │   ├── bill_processor.py                    #   Shared processing utilities
│   │   ├── preprocess_bills.py                  #   Tokenization & stop word removal (spaCy)
│   │   └── subsection_parser.py                 #   Section/subsection parsing
│   │
│   ├── analysis/                                # Analysis methods
│   │   ├── tfidf_analysis.py                    #   TF-IDF term extraction & similarity
│   │   ├── bertopic_analysis.py                 #   BERTopic topic modeling
│   │   ├── embedding_analysis.py                #   OpenAI embedding analysis
│   │   ├── rubric_validation.py                 #   Rubric scoring via embeddings
│   │   ├── lda_analysis.py                      #   LDA topic modeling
│   │   ├── cross_policy_bertopic.py             #   Cross-policy topic comparison
│   │   ├── policy_area_classification.py        #   Policy area classification
│   │   └── policy_attribute_distribution.py     #   Attribute distribution analysis
│   │
│   └── visualization/                           # Plotting & visualization
│       └── visualize_embeddings.py              #   Heatmaps, networks, clustering plots
│
├── scripts/                                     # Runnable processing scripts
│   ├── process_bills_smart.py                   #   Recommended: smart bill fetcher
│   ├── process_bills_from_source.py             #   Process from API or PDF
│   ├── reprocess_and_analyze.py                 #   Full reprocess + analysis pipeline
│   └── ...                                      #   Policy-area-specific processing scripts
│
└── tfidf_results/                               # Pre-computed TF-IDF output
    ├── antitrust/
    ├── industrial_policy/
    ├── national_security/
    ├── public_interest/
    └── safety_security/
```

---

## Policy Areas & Rubric

The rubric defines **31 policy variables** across **5 policy areas**. Each variable has a detailed definition, common legislative phrasing, synonyms, and scoring examples.

| Policy Area | Variables | Examples |
|-------------|-----------|----------|
| **Safety & Security** | 7 | Testing & Evaluation, Incident Reporting, Cybersecurity, Human Oversight, Whistleblower Protections, Third-Party Audits, Physical Safety |
| **National Security** | 6 | Defense & Military, Critical Infrastructure, Export Controls, Foreign Influence, Cyber Defense, Interagency Coordination |
| **Antitrust** | 6 | Market Concentration, Merger Scrutiny, Enforcement Capacity, Interoperability, Data Access, Exclusionary Conduct |
| **Civil & Human Rights** | 6 | Consumer Protection, Privacy & Data Rights, Bias & Fairness, Explainability, Labor & Workforce, Intellectual Property |
| **Industrial Policy** | 6 | R&D Funding, Workforce Development, Compute & Infrastructure, Standards & Governance, International Competitiveness, Sector-Specific Programs |

Full definitions are in `kalm_rubric_validation_refactored.ipynb` (Cell 4) and `src/analysis/rubric_validation.py`.
