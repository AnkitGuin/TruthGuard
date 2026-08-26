# TruthGuard: Multi-Agent Hallucination Detection and Verification System for RAG Applications

<p align="center">
  <strong>Can multi-agent verification significantly reduce hallucinations in Retrieval-Augmented Generation systems?</strong>
</p>

---

## 📋 Table of Contents

- [Overview](#overview)
- [Research Question](#research-question)
- [System Architecture](#system-architecture)
- [Agent Design](#agent-design)
- [Evaluation Framework](#evaluation-framework)
- [Datasets](#datasets)
- [Fine-Tuning Pipeline](#fine-tuning-pipeline)
- [Experiments](#experiments)
- [Results](#results)
- [How to Run](#how-to-run)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Citation](#citation)

---

## Overview

**TruthGuard** is a production-grade, multi-agent system designed to detect, verify, and reduce hallucinations in Retrieval-Augmented Generation (RAG) pipelines. It implements a novel verification architecture that decomposes generated answers into atomic factual claims, verifies each claim against retrieved evidence, and iteratively revises answers to improve faithfulness.

The system is designed to be:
- **CPU-friendly** — runs on a standard laptop without GPU
- **Modular** — clean OOP architecture with configurable components
- **Research-grade** — automated evaluation, experiment tracking, and statistical analysis
- **Production-ready** — Docker support, type hints, logging, and unit tests

---

## Research Question

> **Can multi-agent verification significantly reduce hallucinations in Retrieval-Augmented Generation systems?**

We investigate this by comparing three system configurations:

| System | Description | Agents |
|--------|-------------|--------|
| **System A** | Baseline RAG | Retrieval + Generation |
| **System B** | RAG + Verification | Retrieval + Generation + Claim Extraction + Verification |
| **System C** | Multi-Agent RAG | Full pipeline with Critic + Revision |

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                          TRUTHGUARD SYSTEM                          │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  User Question ──► [Retrieval Agent] ──► Top-K Chunks (FAISS)      │
│                        │                                            │
│                        ▼                                            │
│               [Answer Generation Agent] ──► Answer + Citations     │
│                        │                                            │
│                        ▼                                            │
│               [Claim Extraction Agent] ──► Atomic Claims           │
│                        │                                            │
│                        ▼                                            │
│               [Verification Agent] ──► Supported/Contradicted       │
│                        │                                            │
│                        ▼                                            │
│                 [Critic Agent] ──► Quality Score (0-100)           │
│                        │                                            │
│                        ▼                                            │
│                [Revision Agent] ──► Refined Answer                 │
│                        │                                            │
│                        ▼                                            │
│               Final Verified Answer to User                        │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Agent Design

### Agent 1: Retrieval Agent
- **Role**: Retrieve and rank relevant document chunks
- **Backend**: FAISS / ChromaDB with sentence-transformer embeddings
- **Output**: Top-K evidence passages with relevance scores

### Agent 2: Answer Generation Agent
- **Role**: Generate answers from retrieved evidence with citations
- **Backend**: Open-source LLMs (Qwen 2.5, LLaMA 3, Mistral)
- **Output**: Evidence-grounded answer with `[chunk_id]` citations

### Agent 3: Claim Extraction Agent
- **Role**: Decompose answers into atomic, verifiable factual claims
- **Backend**: LLM-based extraction with rule-based fallback
- **Output**: List of individual claims

### Agent 4: Verification Agent
- **Role**: Verify each claim against retrieved evidence
- **Classification**: Supported / Contradicted / Insufficient Evidence
- **Output**: Verification result with confidence score and reasoning

### Agent 5: Critic Agent
- **Role**: Review overall answer quality
- **Scoring**: Faithfulness, Completeness, Relevance, Citation Quality, Logical Consistency (0-100 each)
- **Output**: Composite confidence score and detailed critique

### Agent 6: Revision Agent
- **Role**: Rewrite answers to remove unsupported claims
- **Strategy**: Iterative revision up to N rounds, with re-verification
- **Output**: Refined, hallucination-reduced answer

---

## Evaluation Framework

TruthGuard implements automated evaluation across **10 metrics**:

| Metric | Description | Range |
|--------|-------------|-------|
| **Faithfulness** | Proportion of claims supported by evidence | 0-1 |
| **Citation Accuracy** | How well citations map to actual evidence | 0-1 |
| **Context Precision** | Fraction of retrieved context that is useful | 0-1 |
| **Context Recall** | Coverage of ground truth by retrieved context | 0-1 |
| **Answer Correctness** | Overlap with ground truth answer | 0-1 |
| **Hallucination Rate** | Percentage of unsupported/contradicted claims | 0-1 |
| **Precision** | True positive rate at claim level | 0-1 |
| **Recall** | True positive coverage | 0-1 |
| **F1 Score** | Harmonic mean of precision and recall | 0-1 |
| **Confidence Calibration** | Alignment between confidence and accuracy | 0-1 |

---

## Datasets

### Supported Input Types
- PDF research papers (via PyPDF)
- Plain text documents
- Markdown files
- Inline text ingestion

### Evaluation Datasets
- **Scientific QA Dataset**: 20+ curated question-answer pairs across physics, biology, machine learning, and astronomy
- **arXiv Sample**: Simulated paper chunks for ingestion testing
- **Custom Generation**: `generate_data.py` creates synthetic QA pairs from uploaded papers

### Fine-Tuning Dataset
- Generated from scientific papers using automated chunking and QA pair creation
- Structured format: question, context, answer, claims, verification status

---

## Fine-Tuning Pipeline

TruthGuard supports **LoRA/QLoRA fine-tuning** of open-source LLMs for improved scientific QA performance.

### Target Model
- **Qwen 2.5 3B-Instruct** (primary)
- LLaMA 3 8B, Mistral 7B (supported)

### Training Configuration
```python
lora_r = 16
lora_alpha = 32
lora_dropout = 0.05
learning_rate = 2e-4
batch_size = 4
gradient_accumulation = 4
epochs = 3
```

### Usage
```bash
python train.py \
    --model_name Qwen/Qwen2.5-3B-Instruct \
    --data_path data/training_data.json \
    --output_dir models/truthguard_lora \
    --num_train_epochs 3 \
    --learning_rate 2e-4
```

### Comparison
Automatically compares Base Model vs Fine-Tuned Model on:
- Faithfulness
- Citation accuracy
- Hallucination reduction

---

## Experiments

### Running Experiments
```bash
# Run all three systems
python run_experiments.py --system all --num_questions 20

# Run specific system
python run_experiments.py --system baseline --num_questions 10
```

### Output
Experiments produce:
- Per-system JSON results with all metrics
- Aggregated comparison metrics
- Markdown research report
- Plotly visualizations (in dashboard)

---

## Results

### Expected Findings

Based on the multi-agent architecture design:

1. **System A (Baseline)** will produce answers with moderate faithfulness but noticeable hallucination rates
2. **System B (Verification)** will detect unsupported claims and reduce hallucination rate significantly
3. **System C (Multi-Agent)** will achieve the lowest hallucination rate through iterative revision, with highest overall quality scores

### Metric Trade-offs
- **Latency**: Multi-agent > Verification > Baseline
- **Quality**: Multi-Agent > Verification > Baseline
- **Throughput**: Baseline > Verification > Multi-Agent

---

## How to Run

### Quick Start
```bash
# 1. Clone the repository
git clone <repo-url>
cd truthguard

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the dashboard
streamlit run dashboard/app.py

# 4. Run experiments
python run_experiments.py --system all

# 5. Run tests
pytest tests/ -v
```

### Docker
```bash
docker build -t truthguard .
docker run -p 8501:8501 truthguard
```

### System Requirements
- **CPU**: Modern laptop CPU (4+ cores recommended)
- **RAM**: 8GB minimum, 16GB recommended
- **GPU**: Optional (for LLM acceleration)
- **Disk**: 10GB+ for model weights

---

## Tech Stack

| Category | Technology |
|----------|-----------|
| **Language** | Python 3.10+ |
| **Orchestration** | LangGraph |
| **LLM Framework** | LangChain + HuggingFace Transformers |
| **Embeddings** | Sentence-Transformers |
| **Vector Store** | FAISS / ChromaDB |
| **Fine-Tuning** | PEFT + LoRA/QLoRA |
| **Dashboard** | Streamlit |
| **Visualization** | Plotly |
| **Data Processing** | Pandas + NumPy |
| **Testing** | Pytest |
| **Deployment** | Docker |

---

## Project Structure

```
truthguard/
├── agents/
│   ├── __init__.py
│   ├── base.py              # Base agent class
│   ├── agents_impl.py       # All 6 agent implementations
│   ├── workflow.py          # LangGraph orchestration
│   └── llm_wrapper.py       # Unified LLM interface
├── retrieval/
│   └── __init__.py          # Document processing, embedding, vector store
├── evaluation/
│   └── __init__.py          # Metrics computation and evaluation runner
├── finetuning/
│   └── train.py             # LoRA fine-tuning pipeline
├── experiments/
│   └── run_experiments.py   # Comparative experiment runner
├── dashboard/
│   └── app.py               # Streamlit multi-page dashboard
├── data/
│   └── generate_data.py     # Dataset generation utilities
├── configs/
│   ├── config.py            # Centralized configuration
│   └── truthguard_config.yaml
├── utils/
│   └── __init__.py          # Data structures, logging, helpers
├── tests/
│   ├── test_retrieval.py
│   ├── test_agents.py
100├── Dockerfile
├── requirements.txt
├── run_experiments.py       # Top-level experiment entry
├── evaluate.py              # Top-level evaluation entry
└── README.md
```

---

## Citation

If you use TruthGuard in your research, please cite:

```bibtex
@misc{truthguard2025,
  title={TruthGuard: Multi-Agent Hallucination Detection and Verification System for RAG Applications},
  author={TruthGuard Research Team},
  year={2025},
  howpublished={\url{https://github.com/truthguard}},
  note={A production-quality system for measuring and reducing hallucinations in RAG pipelines}
}
```

---

## License

MIT License — see LICENSE file for details.

---

*Built for CERN research internships, AI/ML research positions, and graduate school applications.*
