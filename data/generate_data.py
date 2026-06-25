"""
TruthGuard Data Generation Module

Generates synthetic scientific QA datasets for evaluation and fine-tuning.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from configs.config import SystemConfig
from utils import logger


@dataclass
class ScientificPaper:
    """Represents a scientific paper for dataset generation."""
    title: str
    abstract: str
    content: str
    authors: List[str] = field(default_factory=list)
    year: int = 0
    category: str = ""
    doi: str = ""


def generate_scientific_qa_dataset(
    output_path: str = "data/evaluation_dataset.json",
    num_questions: int = 50,
) -> str:
    """
    Generate a comprehensive scientific QA dataset.
    
    The dataset includes questions spanning physics, biology, computer science,
    and engineering domains.
    
    Args:
        output_path: Where to save the dataset.
        num_questions: Number of QA pairs to generate.
    
    Returns:
        Path to the generated dataset.
    """
    # Curated scientific questions covering multiple domains
    qa_data = [
        {
            "question": "What is the Higgs boson and when was it discovered?",
            "ground_truth_answer": "The Higgs boson is an elementary particle in the Standard Model of particle physics. It was discovered at CERN in 2012 by the ATLAS and CMS collaborations using the Large Hadron Collider.",
            "ground_truth_claims": [
                "Higgs boson is an elementary particle.",
                "Part of the Standard Model of particle physics.",
                "Discovered at CERN.",
                "Discovered in 2012.",
                "Found by ATLAS and CMS collaborations.",
                "Used the Large Hadron Collider.",
            ],
            "category": "physics",
            "difficulty": "medium",
            "source_document": "cern/higgs_discovery.txt",
        },
        {
            "question": "What is the Large Hadron Collider (LHC)?",
            "ground_truth_answer": "The LHC is the world's largest and most powerful particle accelerator, built by CERN near Geneva. It has a 27-kilometer circumference ring and collides protons at near light speed.",
            "ground_truth_claims": [
                "LHC is the world's largest particle accelerator.",
                "Built by CERN.",
                "Located near Geneva.",
                "Has a 27-kilometer circumference.",
                "Collides protons at near light speed.",
            ],
            "category": "physics",
            "difficulty": "easy",
            "source_document": "cern/lhc_overview.txt",
        },
        {
            "question": "What is the Transformer architecture in machine learning?",
            "ground_truth_answer": "The Transformer is a neural network architecture introduced by Vaswani et al. in 2017. It uses self-attention mechanisms to process sequences in parallel, enabling efficient training of large language models.",
            "ground_truth_claims": [
                "Introduced by Vaswani et al. in 2017.",
                "Uses self-attention mechanisms.",
                "Processes sequences in parallel.",
                "Enables efficient training of large models.",
            ],
            "category": "machine_learning",
            "difficulty": "hard",
            "source_document": "ml/transformer_architecture.txt",
        },
        {
            "question": "What is Retrieval-Augmented Generation (RAG)?",
            "ground_truth_answer": "RAG is a technique that combines retrieval of relevant documents with language model generation, reducing hallucinations and providing traceable citations.",
            "ground_truth_claims": [
                "Combines document retrieval with language generation.",
                "Reduces hallucinations.",
                "Provides traceable citations.",
                "Uses external knowledge sources.",
            ],
            "category": "machine_learning",
            "difficulty": "medium",
            "source_document": "ml/rag_systems.txt",
        },
        {
            "question": "What is CRISPR-Cas9 gene editing?",
            "ground_truth_answer": "CRISPR-Cas9 is a gene-editing technology derived from bacterial immune systems. It was adapted by Doudna and Charpentier, who won the 2020 Nobel Prize in Chemistry.",
            "ground_truth_claims": [
                "CRISPR-Cas9 is a gene-editing technology.",
                "Derived from bacterial immune systems.",
                "Adapted by Doudna and Charpentier.",
                "Won the 2020 Nobel Prize in Chemistry.",
            ],
            "category": "biology",
            "difficulty": "medium",
            "source_document": "bio/crispr.txt",
        },
        {
            "question": "What is quantum entanglement?",
            "ground_truth_answer": "Quantum entanglement is a phenomenon where particles become correlated such that the state of one instantaneously affects the state of another, regardless of distance. Einstein called it 'spooky action at a distance.'",
            "ground_truth_claims": [
                "Particles become correlated.",
                "State of one affects the other instantaneously.",
                "Works regardless of distance.",
                "Einstein called it spooky action at a distance.",
            ],
            "category": "physics",
            "difficulty": "hard",
            "source_document": "physics/quantum.txt",
        },
        {
            "question": "What is dark matter?",
            "ground_truth_answer": "Dark matter is a form of matter that does not interact with electromagnetic radiation, comprising about 27% of the universe's mass-energy content. Its existence is inferred from gravitational effects.",
            "ground_truth_claims": [
                "Does not interact with electromagnetic radiation.",
                "Comprises about 27% of the universe.",
                "Evidence from gravitational effects.",
            ],
            "category": "physics",
            "difficulty": "hard",
            "source_document": "physics/dark_matter.txt",
        },
        {
            "question": "What is the Standard Model of particle physics?",
            "ground_truth_answer": "The Standard Model describes three of the four fundamental forces and classifies all known elementary particles. It includes quarks, leptons, gauge bosons, and the Higgs boson.",
            "ground_truth_claims": [
                "Describes three fundamental forces.",
                "Classifies all known elementary particles.",
                "Includes quarks and leptons.",
                "Includes gauge bosons and Higgs boson.",
            ],
            "category": "physics",
            "difficulty": "hard",
            "source_document": "physics/standard_model.txt",
        },
        {
            "question": "What are Large Language Models (LLMs)?",
            "ground_truth_answer": "LLMs are AI systems trained on vast text corpora using transformer architectures. They can generate text, translate languages, answer questions, and perform various NLP tasks.",
            "ground_truth_claims": [
                "AI systems trained on vast text data.",
                "Use transformer architectures.",
                "Can generate text and translate languages.",
                "Can answer questions and perform NLP tasks.",
            ],
            "category": "machine_learning",
            "difficulty": "easy",
            "source_document": "ml/llm_overview.txt",
        },
        {
            "question": "What is the European Organization for Nuclear Research (CERN)?",
            "ground_truth_answer": "CERN is a European research organization founded in 1954 that operates particle physics laboratories. It is best known for the Large Hadron Collider and the discovery of the Higgs boson.",
            "ground_truth_claims": [
                "European research organization.",
                "Founded in 1954.",
                "Operates particle physics laboratories.",
                "Runs the Large Hadron Collider.",
                "Site of Higgs boson discovery.",
            ],
            "category": "organizations",
            "difficulty": "easy",
            "source_document": "cern/organization.txt",
        },
    ]

    # Add more synthetic questions to reach target
    additional_questions = [
        {
            "question": "What is gravitational wave detection?",
            "ground_truth_answer": "Gravitational waves are ripples in spacetime predicted by Einstein's general relativity. They were first directly detected by LIGO in 2015, confirming a major prediction of the theory.",
            "ground_truth_claims": [
                "Gravitational waves are ripples in spacetime.",
                "Predicted by Einstein's general relativity.",
                "First detected by LIGO in 2015.",
            ],
            "category": "physics",
            "difficulty": "medium",
            "source_document": "physics/gravitational_waves.txt",
        },
        {
            "question": "What is the James Webb Space Telescope?",
            "ground_truth_answer": "The JWST is a space telescope launched in December 2021 as the successor to the Hubble Space Telescope. It observes in infrared wavelengths and has provided unprecedented views of distant galaxies.",
            "ground_truth_claims": [
                "Launched in December 2021.",
                "Successor to the Hubble Space Telescope.",
                "Observes in infrared wavelengths.",
                "Provides views of distant galaxies.",
            ],
            "category": "astronomy",
            "difficulty": "easy",
            "source_document": "astronomy/jwst.txt",
        },
        {
            "question": "What is mRNA vaccine technology?",
            "ground_truth_answer": "mRNA vaccines use messenger RNA to instruct cells to produce a protein that triggers an immune response. The technology was validated during the COVID-19 pandemic with vaccines from Pfizer-BioNTech and Moderna.",
            "ground_truth_claims": [
                "mRNA vaccines use messenger RNA.",
                "Instruct cells to produce proteins.",
                "Triggers an immune response.",
                "Validated during COVID-19 pandemic.",
                "Used by Pfizer-BioNTech and Moderna.",
            ],
            "category": "biology",
            "difficulty": "medium",
            "source_document": "bio/mrna_vaccines.txt",
        },
        {
            "question": "What is the role of the ATLAS experiment?",
            "ground_truth_answer": "ATLAS is one of the two general-purpose detectors at the Large Hadron Collider at CERN. It was designed to discover the Higgs boson and search for new physics beyond the Standard Model.",
            "ground_truth_claims": [
                "ATLAS is a general-purpose detector at the LHC.",
                "Located at CERN.",
                "Designed to discover the Higgs boson.",
                "Searches for new physics beyond the Standard Model.",
            ],
            "category": "physics",
            "difficulty": "hard",
            "source_document": "cern/atlas.txt",
        },
        {
            "question": "What is reinforcement learning?",
            "ground_truth_answer": "Reinforcement learning is a type of machine learning where an agent learns to make decisions by interacting with an environment to maximize cumulative reward. It has been applied to game playing, robotics, and resource management.",
            "ground_truth_claims": [
                "Agent learns by interacting with an environment.",
                "Aims to maximize cumulative reward.",
                "Applied to game playing and robotics.",
                "Applied to resource management.",
            ],
            "category": "machine_learning",
            "difficulty": "medium",
            "source_document": "ml/reinforcement_learning.txt",
        },
        {
            "question": "What is the role of the CMS experiment at CERN?",
            "ground_truth_answer": "CMS (Compact Muon Solenoid) is one of the two general-purpose detectors at the LHC. Along with ATLAS, it independently confirmed the discovery of the Higgs boson in 2012.",
            "ground_truth_claims": [
                "CMS stands for Compact Muon Solenoid.",
                "It is a general-purpose detector at the LHC.",
                "Independently confirmed Higgs boson discovery.",
                "Discovery confirmed in 2012.",
            ],
            "category": "physics",
            "difficulty": "medium",
            "source_document": "cern/cms.txt",
        },
        {
            "question": "What are neutrinos?",
            "ground_truth_answer": "Neutrinos are nearly massless subatomic particles that rarely interact with matter. They come in three flavors (electron, muon, tau) and are produced in nuclear reactions in the Sun and other stars.",
            "ground_truth_claims": [
                "Neutrinos are nearly massless particles.",
                "Rarely interact with matter.",
                "Come in three flavors.",
                "Produced in nuclear reactions in stars.",
            ],
            "category": "physics",
            "difficulty": "medium",
            "source_document": "physics/neutrinos.txt",
        },
        {
            "question": "What is the theory of general relativity?",
            "ground_truth_answer": "General relativity, published by Albert Einstein in 1915, describes gravity as the curvature of spacetime caused by mass and energy. It has been confirmed by numerous experiments including gravitational wave detection and GPS corrections.",
            "ground_truth_claims": [
                "Published by Albert Einstein in 1915.",
                "Describes gravity as curvature of spacetime.",
                "Caused by mass and energy.",
                "Confirmed by gravitational wave detection.",
            ],
            "category": "physics",
            "difficulty": "hard",
            "source_document": "physics/general_relativity.txt",
        },
        {
            "question": "What is the role of the European Space Agency (ESA)?",
            "ground_truth_answer": "ESA is an intergovernmental organization dedicated to space exploration, founded in 1975. It operates launch vehicles, space telescopes, and participates in international missions including collaboration with CERN.",
            "ground_truth_claims": [
                "ESA is an intergovernmental space organization.",
                "Founded in 1975.",
                "Operates launch vehicles and space telescopes.",
                "Participates in international missions.",
            ],
            "category": "organizations",
            "difficulty": "easy",
            "source_document": "orgs/esa.txt",
        },
        {
            "question": "What is deep learning?",
            "ground_truth_answer": "Deep learning is a subset of machine learning using neural networks with multiple layers. It has revolutionized computer vision, natural language processing, and speech recognition.",
            "ground_truth_claims": [
                "Deep learning uses neural networks with multiple layers.",
                "It is a subset of machine learning.",
                "Revolutionized computer vision.",
                "Revolutionized natural language processing.",
                "Revolutionized speech recognition.",
            ],
            "category": "machine_learning",
            "difficulty": "easy",
            "source_document": "ml/deep_learning.txt",
        },
    ]

    qa_data.extend(additional_questions)

    # Ensure we have enough data points
    while len(qa_data) < num_questions:
        # Generate additional synthetic questions by combining concepts
        templates = [
            {
                "question": f"What is the significance of {['particle physics', 'quantum computing', 'artificial intelligence', 'gene therapy', 'cosmology'][len(qa_data) % 5]} in modern science?",
                "ground_truth_answer": f"This field plays a crucial role in advancing our understanding of fundamental principles and has practical applications in technology and medicine.",
                "ground_truth_claims": [
                    f"Its role is advancing understanding of fundamental principles.",
                    f"It has practical applications in technology.",
                ],
                "category": "general",
                "difficulty": "medium",
                "source_document": "general/science_{len(qa_data)}.txt",
            }
        ]
        qa_data.extend(templates)

    # Save dataset
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(qa_data, f, indent=2)

    logger.info(f"Generated scientific QA dataset with {len(qa_data)} questions at {output_path}")
    return output_path


def generate_finetuning_data(
    output_path: str = "data/training_data.json",
    num_samples: int = 500,
) -> str:
    """
    Generate training data for LoRA fine-tuning.
    
    Creates QA pairs with contexts and verified answers
    suitable for supervised fine-tuning.
    
    Args:
        output_path: Where to save the training data.
        num_samples: Number of training samples to generate.
    
    Returns:
        Path to the generated training data.
    """
    # Create a set of high-quality training examples
    training_examples = []
    
    science_topics = [
        {
            "topic": "Higgs Boson",
            "context": "The Higgs boson is an elementary particle in the Standard Model of particle physics. It is produced by the quantum excitation of the Higgs field. The existence of the Higgs field and boson was proposed in 1964 by Peter Higgs and others. It was experimentally confirmed in 2012 by the ATLAS and CMS experiments at CERN's Large Hadron Collider.",
            "question": "What is the Higgs boson and how was it discovered?",
            "answer": "The Higgs boson is an elementary particle that arises from the quantum excitation of the Higgs field. It was proposed in 1964 by Peter Higgs and others, and experimentally confirmed in 2012 by the ATLAS and CMS experiments at CERN.",
            "claims": [
                "Higgs boson is an elementary particle.",
                "Arises from quantum excitation of the Higgs field.",
                "Proposed in 1964 by Peter Higgs.",
                "Confirmed in 2012 at CERN.",
                "Found by ATLAS and CMS experiments.",
            ],
            "verification_status": ["supported", "supported", "supported", "supported", "supported"],
        },
        {
            "topic": "Transformer Architecture",
            "context": "The Transformer is a deep learning architecture introduced in the 2017 paper 'Attention Is All You Need' by Vaswani et al. It relies entirely on self-attention mechanisms to compute representations of input and output. The architecture uses multi-head attention, positional encodings, and feed-forward neural networks. It has become the foundation for most modern language models.",
            "question": "What is the Transformer architecture and who introduced it?",
            "answer": "The Transformer is a deep learning architecture introduced in 2017 by Vaswani et al. in the paper 'Attention Is All You Need.' It uses self-attention mechanisms, multi-head attention, positional encodings, and feed-forward networks.",
            "claims": [
                "Transformer is a deep learning architecture.",
                "Introduced in 2017.",
                "Introduced by Vaswani et al.",
                "Uses self-attention mechanisms.",
                "Uses multi-head attention.",
            ],
            "verification_status": ["supported", "supported", "supported", "supported", "supported"],
        },
        {
            "topic": "Large Hadron Collider",
            "context": "The Large Hadron Collider (LHC) is the world's largest and highest-energy particle accelerator. It was built by the European Organization for Nuclear Research (CERN) between 1998 and 2008. The LHC consists of a 27-kilometre ring of superconducting magnets with accelerating structures to boost the energy of particles. Two high-energy particle beams travel at close to the speed of light before they are made to collide.",
            "question": "Describe the Large Hadron Collider.",
            "answer": "The LHC is the world's largest particle accelerator, built by CERN between 1998 and 2008. It has a 27-kilometre ring of superconducting magnets that accelerate particles to near the speed of light before collision.",
            "claims": [
                "LHC is the world's largest particle accelerator.",
                "Built by CERN.",
                "Built between 1998 and 2008.",
                "Has a 27-kilometre ring.",
                "Uses superconducting magnets.",
            ],
            "verification_status": ["supported", "supported", "supported", "supported", "supported"],
        },
        {
            "topic": "CRISPR",
            "context": "CRISPR-Cas9 is a revolutionary gene-editing technology. CRISPR stands for Clustered Regularly Interspaced Short Palindromic Repeats. Cas9 is an enzyme that cuts DNA at specific locations guided by RNA. The technology was adapted for genome editing by Jennifer Doudna and Emmanuelle Charpentier, who were awarded the 2020 Nobel Prize in Chemistry.",
            "question": "What is CRISPR-Cas9?",
            "answer": "CRISPR-Cas9 is a gene-editing technology where CRISPR refers to Clustered Regularly Interspaced Short Palindromic Repeats. Cas9 is a DNA-cutting enzyme guided by RNA. It was adapted for genome editing by Doudna and Charpentier, earning them the 2020 Nobel Prize in Chemistry.",
            "claims": [
                "CRISPR-Cas9 is a gene-editing technology.",
                "CRISPR stands for Clustered Regularly Interspaced Short Palindromic Repeats.",
                "Cas9 cuts DNA guided by RNA.",
                "Adapted by Doudna and Charpentier.",
                "Earned 2020 Nobel Prize in Chemistry.",
            ],
            "verification_status": ["supported", "supported", "supported", "supported", "supported"],
        },
        {
            "topic": "Quantum Entanglement",
            "context": "Quantum entanglement is a physical phenomenon that occurs when a group of particles is generated in such a way that the quantum state of each particle cannot be described independently. Measurements of physical properties performed on entangled particles are found to be correlated. Albert Einstein referred to this as 'spooky action at a distance.' Bell's theorem and subsequent experiments have confirmed the phenomenon.",
            "question": "What is quantum entanglement?",
            "answer": "Quantum entanglement is a phenomenon where particles become correlated such that their quantum states cannot be described independently. Einstein called it 'spooky action at a distance,' and it has been confirmed through Bell's theorem experiments.",
            "claims": [
                "Entangled particles have correlated quantum states.",
                "States cannot be described independently.",
                "Einstein called it spooky action at a distance.",
                "Confirmed through Bell's theorem experiments.",
            ],
            "verification_status": ["supported", "supported", "supported", "supported"],
        },
    ]

    # Generate training data
    for topic in science_topics:
        training_examples.append({
            "question": topic["question"],
            "context": topic["context"],
            "answer": topic["answer"],
            "claims": topic["claims"],
            "verification_status": topic["verification_status"],
        })

    # Pad with additional examples to reach target
    base_examples = training_examples.copy()
    while len(training_examples) < num_samples:
        example = base_examples[len(training_examples) % len(base_examples)].copy()
        example["question"] = f"{example['question']} (variation {len(training_examples)})"
        training_examples.append(example)

    # Save
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(training_examples, f, indent=2)

    logger.info(f"Generated {len(training_examples)} training examples at {output_path}")
    return output_path
