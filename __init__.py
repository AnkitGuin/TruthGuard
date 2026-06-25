"""
TruthGuard - Multi-Agent Hallucination Detection and Verification System for RAG Applications

Research project investigating whether multi-agent verification can significantly 
reduce hallucinations in Retrieval-Augmented Generation systems.

Usage:
    # Run the Streamlit dashboard
    streamlit run dashboard/app.py

    # Run experiments
    python run_experiments.py

    # Fine-tune a model
    python train.py --model_name Qwen/Qwen2.5-3B-Instruct --data_path data/training_data.json

    # Run tests
    pytest tests/ -v
"""

__version__ = "0.1.0"
__author__ = "TruthGuard Research Team"
__description__ = "Multi-Agent Hallucination Detection and Verification System for RAG Applications"
