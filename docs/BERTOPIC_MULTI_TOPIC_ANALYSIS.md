# BERTopic Multi-Topic Distribution Analysis

## Overview

**YES - BERTopic now calculates probability distributions across ALL topics for each document!**

This feature has been implemented to capture documents that legitimately span multiple thematic areas, providing richer insights into comprehensive policy documents.

---

## What Changed

### Before (Single Topic Only):
- Each document → ONE topic assignment
- One probability score (confidence in that assignment)
- Simple but limited

### After (Full Distributions):
- Each document → **Primary topic** + **Secondary topics** + **Full distribution**
- Primary topic: Highest probability topic (same as before)
- Secondary topics: Any topic with probability > 0.15
- Full distribution: Complete probability across all topics (saved in JSON)

---

## Overall Statistics

- **Total Documents:** 57
- **Documents with multiple topics:** 32 (56.1%)
- **Documents with single strong topic:** 25 (43.9%)

### By Policy Area:

| Policy Area | Documents | Multi-Topic Docs | % Multi-Topic |
|------------|-----------|------------------|---------------|
| Antitrust | 10 | 4 | 40.0% |
| National Security | 8 | 0 | 0.0% |
| Safety & Security | 14 | 9 | 64.3% |
| Industrial Policy | 13 | 11 | 84.6% |
| Public Interest | 12 | 8 | 66.7% |

**Key Insight:** National Security has the most thematically coherent documents (0% multi-topic), while Industrial Policy has the most comprehensive/overlapping documents (84.6% multi-topic).

---

## JSON Structure

Each document in `bertopic_results/{policy_area}/bertopic_results.json` now contains:

```json
{
  "document": "Biden 14110 EO",
  "primary_topic": 0,
  "primary_probability": 0.9180,
  "primary_topic_name": "0_applicable law_agencies_national security...",
  "secondary_topics": [
    {
      "topic": 1,
      "probability": 0.1857,
      "topic_name": "1_federal data strategy_federal agencies..."
    }
  ],
  "topic_distribution": {
    "0": {"probability": 0.9180, "topic_name": "..."},
    "1": {"probability": 0.1857, "topic_name": "..."},
    "2": {"probability": 0.0543, "topic_name": "..."}
  },
  "has_mixed_topics": true
}
```

---

## Notable Multi-Topic Documents

### Comprehensive Documents (Outliers with Multiple Strong Themes):

**1. UK DMCCA (Antitrust)**
- Primary: Outlier (-1)
- Secondary Topics:
  - Topic 1 (Digital Markets): 0.4904 (49%)
  - Topic 0 (Classic Antitrust): 0.3892 (39%)
- **Interpretation:** Comprehensive legislation spanning both digital platform regulation and traditional antitrust

**2. Trump Export EO (Industrial Policy)**
- Primary: Outlier (-1)
- Secondary Topics:
  - Topic 0 (Infrastructure): 0.4424 (44%)
  - Topic 1 (Manufacturing): 0.2620 (26%)
  - Topic 2 (Economic Security): 0.2312 (23%)
- **Interpretation:** Multi-faceted executive order touching infrastructure, industrial competitiveness, and strategic doctrine

**3. Electronic Frontier Foundation RFI (Public Interest)**
- Primary: Outlier (-1)
- Secondary Topics:
  - Topic 0 (Government AI): 0.3359 (34%)
  - Topic 1 (Data Strategy): 0.2929 (29%)
  - Topic 2 (Employment): 0.1777 (18%)
- **Interpretation:** Comprehensive civil society response spanning multiple public interest concerns

### Documents with Strong Primary + Significant Secondary:

**4. EO 14320 American AI Tech Stack (Industrial Policy)**
- Primary: Topic 0 (Infrastructure): 1.0000
- Secondary Topics:
  - Topic 1 (Manufacturing): 0.2604 (26%)
  - Topic 2 (Economic Security): 0.2288 (23%)
- **Interpretation:** Infrastructure-focused but with significant manufacturing and security dimensions

**5. Americas AI Action Plan (Industrial Policy)**
- Primary: Topic 1 (Manufacturing): 1.0000
- Secondary Topics:
  - Topic 0 (Infrastructure): 0.2051 (21%)
  - Topic 2 (Economic Security): 0.1882 (19%)
- **Interpretation:** Manufacturing-focused strategy with infrastructure and security components

**6. Biden 14110 EO (Public Interest)**
- Primary: Topic 0 (Government AI): 0.9180
- Secondary: Topic 1 (Data Strategy): 0.1857 (19%)
- **Interpretation:** Comprehensive executive order on responsible AI in government with data governance elements

**7. Trump "Preventing Woke AI" EO (Public Interest)**
- Primary: Topic 4 (Algorithmic Discrimination): 1.0000
- Secondary Topics:
  - Topic 0 (Government AI): 0.2935 (29%)
  - Topic 1 (Data Strategy): 0.1624 (16%)
- **Interpretation:** Bias/discrimination focus but applies to government AI deployment broadly

---

## Use Cases for Multi-Topic Distributions

### 1. **Identifying Bridging Documents**
Documents with high probabilities across multiple topics connect different policy themes. Example: EO 14320 bridges infrastructure, manufacturing, and economic security.

### 2. **Understanding Comprehensive Legislation**
Outlier documents with multiple secondary topics are often comprehensive frameworks. Example: UK DMCCA equally addresses digital markets and traditional antitrust.

### 3. **Policy Area Overlap Analysis**
Secondary topics reveal how documents span multiple policy concerns. Example: Many Safety & Security documents have secondary topics in both government operations and regulatory oversight.

### 4. **Stakeholder Positioning**
RFI responses with multiple topics show stakeholders addressing multiple policy dimensions. Example: EFF RFI spans government AI, data strategy, and employment concerns.

### 5. **Topic Co-occurrence Patterns**
Full distributions enable analysis of which topics frequently co-occur, revealing policy area interconnections.

---

## Threshold for Secondary Topics

**Current Threshold: 0.15 (15% probability)**

This threshold was chosen to balance:
- **Too low (e.g., 0.05):** Many spurious secondary topics, noise
- **Too high (e.g., 0.30):** Miss legitimate secondary themes
- **0.15:** Captures meaningful secondary themes without noise

### Distribution of Secondary Topic Probabilities:

- **0.40-0.67:** Very strong secondary topics (5 documents)
  - Often outliers that genuinely span multiple themes equally
  
- **0.20-0.40:** Strong secondary topics (18 instances)
  - Clear thematic overlap, substantively multi-faceted
  
- **0.15-0.20:** Moderate secondary topics (20 instances)
  - Meaningful but not dominant secondary theme

---

## Interpretation Guidelines

### High Probability (>0.90):
- **Strong, unambiguous assignment**
- Document clearly belongs to one theme
- Secondary topics (if any) are supplementary

### Moderate Probability (0.80-0.90):
- **Good fit but with mixed content**
- Document may bridge multiple themes
- Check secondary topics for thematic overlap

### Low Probability (<0.80) or Outlier (-1):
- **Multi-faceted or unique document**
- Often comprehensive legislation or policy frameworks
- Secondary topics reveal thematic composition
- May be "bridging documents" connecting policy areas

---

## Technical Implementation

### Method: `BERTopic.approximate_distribution()`

This method calculates the probability that each document belongs to each discovered topic, based on:
1. Document embeddings
2. Topic embeddings (centroids)
3. Distance/similarity calculations

**Parameters Used:**
- `min_similarity=0.0`: Include all topics in distribution (no cutoff)
- Returns: (distributions, topic_words)
  - distributions: Array of shape (n_docs, n_topics)
  - Each row sums to ~1.0 (probability distribution)

### Storage Strategy:

1. **Primary Assignment:** Retained for simplicity (highest probability topic)
2. **Secondary Topics:** Topics with probability > 0.15 threshold
3. **Full Distribution:** All topics with probability > 0.01 (saved in JSON)

This three-tier approach balances:
- Simplicity (primary topic for quick reference)
- Richness (secondary topics for comprehensive documents)
- Completeness (full distribution for advanced analysis)

---

## Files Updated

- **`src/analysis/bertopic_analysis.py`**: Modified `_save_results()` method to calculate and save multi-topic distributions
- **`bertopic_results/{policy_area}/bertopic_results.json`**: Now includes full distribution data
- **`bertopic_results/{policy_area}/bertopic_summary.txt`**: Now shows secondary topics in document assignments

---

## Example: How to Use the Data

### Python Example - Finding Documents that Bridge Topics:

```python
import json

# Load results
with open('bertopic_results/industrial_policy/bertopic_results.json', 'r') as f:
    data = json.load(f)

# Find bridging documents (high probability in multiple topics)
for doc in data['document_topics']:
    if doc['has_mixed_topics'] and len(doc['secondary_topics']) >= 2:
        print(f"{doc['document']}:")
        print(f"  Primary: Topic {doc['primary_topic']} ({doc['primary_probability']:.2f})")
        for sec in doc['secondary_topics']:
            print(f"  Secondary: Topic {sec['topic']} ({sec['probability']:.2f})")
```

### Finding Topic Co-occurrence Patterns:

```python
from collections import defaultdict

# Count topic pairs that frequently co-occur
topic_pairs = defaultdict(int)

for doc in data['document_topics']:
    if doc['has_mixed_topics']:
        primary = doc['primary_topic']
        for sec in doc['secondary_topics']:
            pair = tuple(sorted([primary, sec['topic']]))
            topic_pairs[pair] += 1

# Most common topic pairs
print("Most common topic co-occurrences:")
for pair, count in sorted(topic_pairs.items(), key=lambda x: x[1], reverse=True):
    print(f"  Topics {pair[0]} & {pair[1]}: {count} documents")
```

---

## Summary

✅ **Full probability distributions** are now calculated and saved for all 57 documents across all policy areas

✅ **32 documents (56%)** have secondary topics above the 0.15 threshold, indicating substantive multi-topic content

✅ **Outlier documents** now reveal what topics they partially match, making them interpretable

✅ **JSON files** contain complete `topic_distribution` for advanced analysis and custom thresholding

✅ **Summary files** display secondary topics in an easy-to-read format

This enhancement maintains the simplicity of primary topic assignments while providing rich data for understanding comprehensive, multi-faceted policy documents.

