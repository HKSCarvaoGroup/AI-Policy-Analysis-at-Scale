# Government Bill Data Preprocessing

This project preprocesses government bill data using spaCy for tokenization and stop word removal.

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Download the spaCy English model:
```bash
python -m spacy download en_core_web_sm
```

For better accuracy on legal/formal text, you can also use the larger model:
```bash
python -m spacy download en_core_web_lg
```

## Usage

### Basic Usage

```python
from src.core import BillPreprocessor

# Initialize preprocessor
preprocessor = BillPreprocessor()

# Preprocess a single bill
bill_text = "Your bill text here..."
tokens = preprocessor.preprocess(bill_text)

# Preprocess multiple bills
bills = ["bill 1 text...", "bill 2 text..."]
all_tokens = preprocessor.preprocess_batch(bills)
```

### Custom Options

```python
# Add custom stop words (e.g., common legal terms)
custom_stops = ["section", "subsection", "paragraph", "act", "amendment"]
preprocessor = BillPreprocessor(custom_stop_words=custom_stops)

# Customize preprocessing
tokens = preprocessor.preprocess(
    bill_text,
    remove_stop_words=True,
    remove_punctuation=True,
    lowercase=True,
    min_length=2,
    lemmatize=True  # Convert words to base form (e.g., "running" -> "run")
)
```

### Extract Phrases

```python
# Extract noun phrases (e.g., "tobacco control program")
phrases = preprocessor.get_phrases(bill_text, min_count=2, max_length=3)
```

## Features

- **Tokenization**: Splits text into individual words
- **Stop Word Removal**: Removes common words like "the", "and", "is"
- **Lemmatization**: Converts words to their base form
- **Phrase Extraction**: Identifies meaningful noun phrases
- **Batch Processing**: Process multiple bills efficiently
- **Customizable**: Adjust stop words, minimum length, and other parameters

## Getting Bill Text

You have two main options for obtaining bill text:

### Option 1: Extract from PDF Files

If you have bill PDFs locally, use the PDF extractor:

```python
from src.core import PDFExtractor, BillPreprocessor

# Extract text from PDF
extractor = PDFExtractor(backend="pdfplumber")  # or "pymupdf"
text = extractor.extract_text("path/to/bill.pdf")

# Preprocess the extracted text
preprocessor = BillPreprocessor()
tokens = preprocessor.preprocess(text)

# Or process multiple PDFs
pdf_files = ["bill1.pdf", "bill2.pdf"]
results = {}
for pdf_file in pdf_files:
    text = extractor.extract_text(pdf_file)
    tokens = preprocessor.preprocess(text)
    results[pdf_file] = tokens
```

**Backend options:**
- `pdfplumber`: Better for complex layouts, preserves structure
- `pymupdf`: Faster, good for simple text extraction

### Option 2: Fetch from Congress API

The Congress API provides structured access to bill data:

1. Get an API key: https://api.congress.gov/sign-up
2. Store your API key (choose one method):
   - **Recommended:** Create a `.env` file (see `docs/API_KEY_SETUP.md` for details):
     ```bash
     cp env.example .env
     # Then edit .env and add: CONGRESS_API_KEY=your-api-key
     ```
   - **Or** set as environment variable:
     ```bash
     export CONGRESS_API_KEY='your-api-key'
     ```
3. Use the API client:

```python
from src.core import CongressAPI, BillPreprocessor

# Initialize API client
api = CongressAPI()  # Uses CONGRESS_API_KEY env var

# Fetch bill text
text = api.get_bill_text(congress=118, bill_type="hr", bill_number=1)

# Preprocess
preprocessor = BillPreprocessor()
tokens = preprocessor.preprocess(text)
```

**Which to use?**
- **PDF extraction**: Use if you already have PDF files or need to process local documents
- **Congress API**: Use if you want structured data, metadata, and don't want to manage PDFs

### Option 3: Smart Fetcher (Recommended - API First, PDF Fallback)

The smart fetcher automatically tries the Congress API first, then falls back to PDF extraction:

```python
from src.core import BillFetcher, BillPreprocessor

# Initialize (will try API first if key is available)
fetcher = BillFetcher(prefer_api=True)
preprocessor = BillPreprocessor()

# Fetch and preprocess in one step
# Will try API first, fallback to PDF if API fails
tokens = fetcher.fetch_and_preprocess(
    preprocessor=preprocessor,
    congress=118,
    bill_type="hr",
    bill_number=1,
    pdf_path="bills/hr1.pdf"  # Fallback option
)
```

**Benefits:**
- Automatic fallback if API is unavailable
- Can mix API and PDF sources in batch processing
- Single unified interface
- Best of both worlds

### Complete Workflow

**Recommended approach** - Smart fetcher (API first):
```bash
python scripts/process_bills_smart.py
```

Or see the individual approaches:
```bash
python scripts/process_bills_from_source.py
```

## Project Structure

```
TeamSpidergraph/
├── src/                  # Source code modules
│   ├── core/            # Core functionality (API, PDF, preprocessing)
│   ├── analysis/        # Analysis modules (embeddings, LDA, TF-IDF)
│   └── visualization/   # Visualization tools
├── scripts/             # Executable scripts
├── tests/               # Test files
├── docs/                # Documentation
├── output/              # All generated outputs
└── logs/                # Log files
```

For detailed organization information, see `docs/ORGANIZATION_GUIDE.md`.

## Documentation

- **Main Guide**: `README.md` (this file)
- **Organization**: `docs/ORGANIZATION_GUIDE.md` - Complete organization guide
- **Project Structure**: `docs/PROJECT_STRUCTURE.md` - Directory structure details
- **API Setup**: `docs/API_KEY_SETUP.md` - API key configuration
- **Analysis**: `docs/ANALYSIS_CAPABILITIES.md` - Analysis features
- **Code Review**: `docs/CODEBASE_REVIEW.md` - Code quality assessment

