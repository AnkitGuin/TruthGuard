"""
TruthGuard Top-Level Run Experiments Entry Point

Convenience script to run experiments from the project root.

Usage:
    python run_experiments.py [--system baseline|verification|multi_agent] [--num_questions 50]
"""

from __future__ import annotations

import argparse
import logging
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from experiments.run_experiments import ExperimentRunner, BenchmarkDataset
from data.generate_data import generate_scientific_qa_dataset
from retrieval import RetrievalPipeline
from configs.config import AgentSystem, SystemConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
logger = logging.getLogger("truthguard.run_experiments")


def main():
    parser = argparse.ArgumentParser(description="Run TruthGuard experiments")
    parser.add_argument("--system", type=str, default="multi_agent",
                        choices=["baseline", "verification", "multi_agent", "all"],
                        help="System type to evaluate")
    parser.add_argument("--num_questions", type=int, default=20,
                        help="Number of questions to evaluate")
    parser.add_argument("--output_dir", type=str, default="results/experiments",
                        help="Output directory for results")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct",
                        help="Model to use")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("TRUTHGUARD EXPERIMENT RUNNER")
    logger.info("=" * 60)

    # Generate dataset
    logger.info("Generating evaluation dataset...")
    dataset_path = generate_scientific_qa_dataset("data/evaluation_dataset.json")

    # Initialize pipeline with sample data
    logger.info("Initializing retrieval pipeline...")
    pipeline = RetrievalPipeline()

    sample_texts = [
        ("higgs_boson",
         "The Higgs boson is an elementary particle in the Standard Model of particle physics. "
         "It is produced by quantum excitation of the Higgs field, which gives mass to other elementary particles. "
         "The Higgs boson was discovered in 2012 by the ATLAS and CMS experiments at CERN's Large Hadron Collider. "
         "The Large Hadron Collider (LHC) is the world's largest and most powerful particle accelerator, "
         "built by CERN and located near Geneva on the Franco-Swiss border. "
         "The LHC has a 27-kilometer ring of superconducting magnets that accelerate protons to near the speed of light."),
        ("transformer_architecture",
         "The Transformer architecture was introduced in the 2017 paper 'Attention Is All You Need' "
         "by Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, and Polosukhin. "
         "It uses self-attention mechanisms to compute representations of input and output. "
         "The architecture processes sequences in parallel, enabling efficient training. "
         "It has become the foundation for modern large language models like GPT-4, LLaMA, and Qwen."),
        ("crispr",
         "CRISPR-Cas9 is a revolutionary gene-editing technology derived from bacterial immune systems. "
         "CRISPR stands for Clustered Regularly Interspaced Short Palindromic Repeats. "
         "Cas9 is an enzyme that acts as molecular scissors to cut DNA at specific locations guided by RNA. "
         "The technology was adapted by Jennifer Doudna and Emmanuelle Charpentier, "
         "who won the 2020 Nobel Prize in Chemistry for their work."),
        ("quantum_entanglement",
         "Quantum entanglement is a physical phenomenon where particles become correlated such that "
         "the quantum state of each particle cannot be described independently. "
         "This persists even when particles are separated by large distances. "
         "Einstein called it 'spooky action at a distance.' "
         "Bell's theorem and subsequent experiments have confirmed the phenomenon."),
        ("dark_matter",
         "Dark matter is a form of matter that does not emit, absorb, or reflect electromagnetic radiation. "
         "It comprises about 27% of the universe's mass-energy content. "
         "Evidence comes from gravitational effects, gravitational lensing, and cosmic microwave background. "
         "Leading candidates include WIMPs and axions."),
    ]

    for title, text in sample_texts:
        pipeline.ingest_text(text, source=f"sample/{title}.txt")

    logger.info(f"Pipeline ready with {pipeline.num_documents} documents")

    # Set up experiment config
    system_config = SystemConfig()
    system_config.generation.model = args.model

    if args.system == "all":
        systems = [AgentSystem.BASELINE, AgentSystem.VERIFICATION, AgentSystem.MULTI_AGENT]
    else:
        systems = [args.system]

    # Run experiments
    exp_config = type('ExpConfig', (), {
        'num_questions': args.num_questions,
        'systems': systems,
        'dataset_name': 'scientific_qa',
        'output_dir': args.output_dir,
    })()

    runner = ExperimentRunner(
        config=exp_config,
        system_config=system_config,
        retrieval_pipeline=pipeline,
    )

    runner.run_all_systems()

    # Print report
    report = runner.generate_comparison_report()
    print("\n" + report)

    # Save results
    saved = runner.save_results()
    logger.info(f"Results saved: {saved}")

    logger.info("=" * 60)
    logger.info("EXPERIMENTS COMPLETE")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
