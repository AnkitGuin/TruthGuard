"""
TruthGuard Utilities

Logging, data structures, and helper utilities.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


def setup_logger(
    name: str = "truthguard",
    level: int = logging.INFO,
    log_file: Optional[str] = None,
) -> logging.Logger:
    """
    Configure and return a logger with consistent formatting.
    
    Args:
        name: Logger name.
        level: Logging level.
        log_file: Optional file path for log output.
    
    Returns:
        Configured Logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


logger = setup_logger()


@dataclass
class RetrievalResult:
    """Container for a single retrieved chunk."""
    chunk_id: str
    text: str
    source: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Claim:
    """Represents a single extracted factual claim."""
    claim_id: str
    text: str
    status: str = "unverified"
    confidence: float = 0.0
    supporting_chunks: List[str] = field(default_factory=list)
    contradicting_chunks: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VerificationResult:
    """Result of verifying a single claim."""
    claim: Claim
    status: str
    evidence_text: str = ""
    confidence: float = 0.0
    reasoning: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "claim": self.claim.to_dict(),
            "status": self.status,
            "evidence_text": self.evidence_text,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
        }


@dataclass
class CriticReview:
    """Review output from the Critic agent."""
    overall_score: float
    faithfulness_score: float
    completeness_score: float
    relevance_score: float
    citation_quality: float
    logical_consistency: float
    strengths: List[str] = field(default_factory=list)
    weaknesses: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SystemResponse:
    """Complete response from the TruthGuard system."""
    question: str
    answer: str
    system_type: str
    claims: List[Claim] = field(default_factory=list)
    verification_results: List[VerificationResult] = field(default_factory=list)
    critic_review: Optional[CriticReview] = None
    retrieved_chunks: List[RetrievalResult] = field(default_factory=list)
    citations: List[str] = field(default_factory=list)
    hallucination_rate: float = 0.0
    confidence_score: float = 0.0
    processing_time: float = 0.0
    revision_count: int = 0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "question": self.question,
            "answer": self.answer,
            "system_type": self.system_type,
            "claims": [c.to_dict() for c in self.claims],
            "verification_results": [v.to_dict() for v in self.verification_results],
            "retrieved_chunks": [r.to_dict() for r in self.retrieved_chunks],
            "citations": self.citations,
            "hallucination_rate": self.hallucination_rate,
            "confidence_score": self.confidence_score,
            "processing_time": self.processing_time,
            "revision_count": self.revision_count,
            "timestamp": self.timestamp,
        }
        if self.critic_review:
            result["critic_review"] = self.critic_review.to_dict()
        return result

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


@dataclass
class EvaluationMetrics:
    """Container for evaluation metrics."""
    faithfulness: float = 0.0
    citation_accuracy: float = 0.0
    context_precision: float = 0.0
    context_recall: float = 0.0
    answer_correctness: float = 0.0
    hallucination_rate: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    confidence_calibration: float = 0.0
    latency_seconds: float = 0.0
    num_claims: int = 0
    num_supported: int = 0
    num_contradicted: int = 0
    num_insufficient: int = 0

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


@dataclass
class ExperimentResult:
    """Results from a complete experiment run."""
    experiment_id: str
    system_type: str
    model_name: str
    dataset_name: str
    metrics: EvaluationMetrics
    responses: List[SystemResponse] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "system_type": self.system_type,
            "model_name": self.model_name,
            "dataset_name": self.dataset_name,
            "metrics": self.metrics.to_dict(),
            "responses": [r.to_dict() for r in self.responses],
            "timestamp": self.timestamp,
        }


def save_results(results: Union[dict, ExperimentResult, SystemResponse], 
                 output_path: str) -> None:
    """Save results to JSON file."""
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    if isinstance(results, (ExperimentResult, SystemResponse)):
        data = results.to_dict()
    else:
        data = results
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    logger.info(f"Results saved to {output_path}")
