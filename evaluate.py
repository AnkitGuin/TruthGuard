"""
TruthGuard Evaluation Entry Point

Run automated evaluations on TruthGuard systems.

Usage:
    python evaluate.py [--system baseline|verification|multi_agent] [--data_path data/evaluation_dataset.json]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agents.workflow import TruthGuardWorkflow
from configs.config import AgentSystem, SystemConfig
from data.generate_data import generate_scientific_qa_dataset
from evaluation import EvaluationFramework, EvaluationRunner, QAPair
from retrieval import RetrievalPipeline
from utils import logger, save_results

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")
logger = logging.getLogger("truthguard.evaluate")


def load_dataset(data_path: str) -> list[QAPair]:
    """Load evaluation dataset from JSON."""
    with open(data_path, "r") as f:
        raw_data = json.load(f)
    
    return [
        QAPair(
            question=item.get("question", ""),
            ground_truth_answer=item.get("ground_truth_answer", ""),
            ground_truth_claims=item.get("ground_truth_claims", []),
            source_document=item.get("source_document", ""),
            metadata=item.get("metadata", {}),
        )
        for item in raw_data
    ]


def setup_pipeline() -> RetrievalPipeline:
    """Set up retrieval pipeline with sample data."""
    pipeline = RetrievalPipeline()
    
    sample_texts = [
        ("higgs_boson",
         "The Higgs boson is an elementary particle in the Standard Model of particle physics. "
         "It was discovered at CERN in 2012 by the ATLAS and CMS experiments at the Large Hadron Collider. "
         "The LHC is the world's largest particle accelerator with a 27-kilometer ring of superconducting magnets."),
        ("transformer",
         "The Transformer architecture was introduced in 2017 by Vaswani et al. in 'Attention Is All You Need.' "
         "It uses self-attention mechanisms to process sequences in parallel and is the foundation for modern LLMs."),
        ("crispr",
         "CRISPR-Cas9 is a gene-editing technology derived from bacterial immune systems. "
         "Adapted by Doudna and Charpentier, it won the 2020 Nobel Prize in Chemistry."),
        ("quantum",
         "Quantum entanglement is where particles become correlated such that their states cannot be described independently. "
         "Einstein called it 'spooky action at a distance.' Bell's theorem confirmed the phenomenon."),
        ("dark_matter",
         "Dark matter does not interact with electromagnetic radiation and comprises about 27% of the universe. "
         "Evidence comes from gravitational effects and cosmic microwave background measurements."),
    ]
    
    for title, text in sample_texts:
        pipeline.ingest_text(text, source=f"sample/{title}.txt")
    
    return pipeline


def main():
    parser = argparse.ArgumentParser(description="Evaluate TruthGuard systems")
    parser.add_argument("--system", type=str, default="multi_agent",
                        choices=["baseline", "verification", "multi_agent", "all"])
    parser.add_argument("--data_path", type=str, default="data/evaluation_dataset.json")
    parser.add_argument("--output_dir", type=str, default="results/evaluation")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("TRUTHGUARD EVALUATION")
    logger.info("=" * 60)

    # Generate dataset if needed
    if not os.path.exists(args.data_path):
        logger.info("Generating evaluation dataset...")
        generate_scientific_qa_dataset(args.data_path)

    # Load dataset
    qa_pairs = load_dataset(args.data_path)
    logger.info(f"Loaded {len(qa_pairs)} evaluation questions")

    # Setup pipeline
    pipeline = setup_pipeline()
    logger.info(f"Pipeline ready with {pipeline.num_documents} documents")

    # Determine systems to evaluate
    if args.system == "all":
        systems = [AgentSystem.BASELINE, AgentSystem.VERIFICATION, AgentSystem.MULTI_AGENT]
    else:
        systems = [args.system]

    config = SystemConfig()
    evaluator = EvaluationFramework()
    runner = EvaluationRunner(evaluator)

    all_results = {}

    for system_type in systems:
        logger.info(f"\n{'='*40}")
        logger.info(f"Evaluating System: {system_type}")
        logger.info(f"{'='*40}")

        workflow = TruthGuardWorkflow(
            system_type=system_type,
            config=config,
            retrieval_pipeline=pipeline,
        )

        responses = []
        for i, qa_pair in enumerate(qa_pairs):
            logger.info(f"  Question {i+1}/{len(qa_pairs)}: {qa_pair.question[:60]}...")
            response = workflow.run(qa_pair.question)
            responses.append(response)
        
        # Evaluate
        metrics_list = runner.evaluate_batch(
            responses,
            ground_truths=[qa.ground_truth_answer for qa in qa_pairs],
        )

        # Aggregate
        avg_metrics = runner._average_metrics(metrics_list)
        all_results[system_type] = {
            "metrics": avg_metrics.to_dict(),
            "individual": [m.to_dict() for m in metrics_list],
        }

        logger.info(f"  Faithfulness: {avg_metrics.faithfulness:.4f}")
        logger.info(f"  Hallucination Rate: {avg_metrics.hallucination_rate:.4f}")
        logger.info(f"  Citation Accuracy: {avg_metrics.citation_accuracy:.4f}")

    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    for system_type, results in all_results.items():
        save_results(results, os.path.join(args.output_dir, f"{system_type}_evaluation_{timestamp}.json"))

    # Print summary
    logger.info(f"\n{'='*60}")
    logger.info("EVALUATION SUMMARY")
    logger.info(f"{'='*60}")
    for system_type, results in all_results.items():
        m = results["metrics"]
        logger.info(f"\n  {system_type.upper()}:")
        logger.info(f"    Faithfulness:       {m.get('faithfulness', 0):.4f}")
        logger.info(f"    Hallucination Rate: {m.get('hallucination_rate', 0):.4f}")
        logger.info(f"    Citation Accuracy:  {m.get('citation_accuracy', 0):.4f}")
        logger.info(f"    F1 Score:           {m.get('f1_score', 0):.4f}")

    logger.info(f"\nResults saved to {args.output_dir}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
