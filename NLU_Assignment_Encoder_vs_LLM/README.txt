# NLU Assignment: Encoder vs LLM for Intent & Entity Understanding

## E-commerce Domain Conversational AI

This project implements and compares encoder-based and LLM-based approaches for Natural Language Understanding (NLU) in the e-commerce domain.

## Project Structure

```
NLU_Assignment_Encoder_vs_LLM/
├── data/                           # Dataset files
│   ├── annotation_schema.json      # Intent and entity schema
│   ├── train.json                  # Training data
│   ├── val.json                    # Validation data
│   └── test.json                   # Test data
├── src/                            # Source code modules
│   ├── __init__.py                 # Package initialization
│   ├── config.py                   # Configuration settings
│   ├── dataset.py                  # Dataset generation
│   ├── tokenizer.py                # Text preprocessing
│   ├── encoder_model.py            # Transformer encoder
│   ├── llm_pipeline.py             # LLM-based extraction
│   ├── evaluation.py               # Evaluation metrics
│   └── trainer.py                  # Training utilities
├── NLU_Assignment_Encoder_vs_LLM.ipynb  # Main notebook
├── TECHNICAL_REPORT.md             # Detailed report
├── requirements.txt                # Dependencies
└── README.md                       # This file
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Notebook
```bash
jupyter notebook NLU_Assignment_Encoder_vs_LLM.ipynb
```

### 3. Or Generate Dataset Directly
```python
from src.dataset import prepare_data
prepare_data(save_path='data')
```

## Tasks Implemented

| Task | Description | Marks |
|------|-------------|-------|
| 1 | Dataset Construction & Annotation | 1.5 |
| 2 | Text Preprocessing & Tokenization | 1.5 |
| 3 | Encoder-Based Model Implementation | 2.0 |
| 4 | LLM-Based Intent & Entity Extraction | 1.5 |
| 5 | Quantitative Benchmarking | 2.0 |
| 6 | Qualitative Analysis & Deployment | 1.5 |
| **Total** | | **10** |

## Features

### Dataset
- 800+ annotated utterances
- 8 intent classes
- 12 entity types
- BIO tagging scheme

### Encoder Model
- Custom BERT-style transformer
- Multi-head self-attention (from scratch)
- Joint intent classification + entity extraction
- ~500K parameters

### LLM Pipeline
- Zero-shot prompting
- Few-shot prompting (3-5 examples)
- Chain-of-thought reasoning
- JSON mode output

### Evaluation
- Intent accuracy & F1
- Entity F1 (strict & partial)
- Latency & throughput metrics
- Adversarial testing

## Key Results

| Model | Intent Accuracy | Latency |
|-------|-----------------|---------|
| Encoder | ~85% | 5-10ms |
| LLM (Few-shot) | ~82% | 500-1000ms |

## Recommendation

**Hybrid Approach**: Use encoder for common queries (80%) with LLM fallback for edge cases (20%).

## Author

[Sidharath Tikoo] - NLU Assignment
