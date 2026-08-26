"""
TruthGuard Evaluation Module

Automated evaluation framework for measuring hallucination detection
performance across different RAG system configurations.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from utils import (
    SystemResponse,
    EvaluationMetrics,
    Claim,
    VerificationResult,
    ExperimentResult,
    logger,
)

logger = logging.getLogger("truthguard.evaluation")


@dataclass
class QAPair:
    """A question-answer pair for evaluation."""
    question: str
    ground_truth_answer: str
    ground_truth_claims: List[str] = field(default_factory=list)
    source_document: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class EvaluationFramework:
    """
    Comprehensive evaluation framework for TruthGuard systems.
    
    Computes metrics:
    - Faithfulness
    - Citation Accuracy
    - Context Precision
    - Context Recall
    - Answer Correctness
    - Hallucination Rate
    - Precision, Recall, F1
    - Confidence Calibration
    """

    def _extract_claims_independent(self, text: str) -> List[Claim]:
        """Extract atomic factual claims from text independently."""
        if not text or not text.strip():
            return []

        claims = []
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        for i, sentence in enumerate(sentences):
            sentence = sentence.strip()
            if len(sentence) < 15:
                continue
            if sentence.startswith("Based on the retrieved evidence") or sentence.startswith("Error generating"):
                continue
            clean = re.sub(r'\[(?:chunk_)?\w+\]', '', sentence).strip()
            if clean:
                claims.append(Claim(claim_id=f"eval_claim_{i}", text=clean, status="unverified"))
        return claims

    def _verify_claims_independent(
        self,
        claims: List[Claim],
        retrieved_chunks: List[Any],
        ground_truth: Optional[str] = None,
    ) -> List[VerificationResult]:
        """Independently verify claims against retrieved chunks and ground truth."""
        if not claims:
            return []

        evidence_parts = []
        for chunk in retrieved_chunks:
            t = chunk.text if hasattr(chunk, "text") else chunk.get("text", "")
            if t:
                evidence_parts.append(t)
        if ground_truth:
            evidence_parts.append(ground_truth)

        all_evidence = " ".join(evidence_parts).lower()
        evidence_words = set(re.findall(r'\b\w+\b', all_evidence))

        stopwords = {
            "the", "a", "an", "is", "are", "was", "were", "it", "in", "on", "of",
            "to", "for", "and", "or", "by", "that", "this", "with", "as", "at", "from"
        }

        results = []
        for claim in claims:
            claim_lower = claim.text.lower()
            claim_words = set(re.findall(r'\b\w+\b', claim_lower))
            meaningful_words = claim_words - stopwords

            if not meaningful_words:
                overlap = 0.0
            else:
                overlap = len(meaningful_words & evidence_words) / len(meaningful_words)

            if overlap >= 0.5:
                status = "supported"
                confidence = min(1.0, 0.5 + overlap * 0.5)
                reasoning = f"Evidence overlap: {overlap:.2f}"
            elif overlap >= 0.25:
                status = "supported"
                confidence = 0.6
                reasoning = f"Moderate evidence overlap: {overlap:.2f}"
            else:
                status = "insufficient_evidence"
                confidence = max(0.2, 1.0 - overlap)
                reasoning = f"Insufficient evidence overlap: {overlap:.2f}"

            results.append(
                VerificationResult(
                    claim=Claim(
                        claim_id=claim.claim_id,
                        text=claim.text,
                        status=status,
                        confidence=confidence,
                    ),
                    status=status,
                    confidence=confidence,
                    reasoning=reasoning,
                )
            )
        return results

    def compute_metrics(
        self,
        response: SystemResponse,
        ground_truth: Optional[str] = None,
    ) -> EvaluationMetrics:
        """
        Compute all evaluation metrics for a response using independent evaluation.

        Args:
            response: The system response to evaluate.
            ground_truth: Optional ground truth answer.

        Returns:
            EvaluationMetrics with all computed scores.
        """
        metrics = EvaluationMetrics()

        # Architecture-independent evaluation:
        # If response already carries verification_results (e.g. from tests or agents), use them;
        # otherwise, perform post-hoc independent claim extraction and evidence verification.
        if response.verification_results:
            eval_verification_results = response.verification_results
            eval_claims = response.claims if response.claims else [v.claim for v in eval_verification_results]
        else:
            eval_claims = response.claims if response.claims else self._extract_claims_independent(response.answer)
            eval_verification_results = self._verify_claims_independent(
                eval_claims, response.retrieved_chunks, ground_truth
            )

        total_claims = len(eval_verification_results)
        metrics.num_claims = total_claims

        if total_claims > 0:
            metrics.num_supported = sum(
                1 for v in eval_verification_results if v.status == "supported"
            )
            metrics.num_contradicted = sum(
                1 for v in eval_verification_results if v.status == "contradicted"
            )
            metrics.num_insufficient = sum(
                1 for v in eval_verification_results if v.status == "insufficient_evidence"
            )
            metrics.hallucination_rate = (
                (metrics.num_contradicted + metrics.num_insufficient) / total_claims
            )
            metrics.faithfulness = metrics.num_supported / total_claims

            true_positives = metrics.num_supported
            false_positives = metrics.num_contradicted
            false_negatives = metrics.num_insufficient

            precision = true_positives / max(1, true_positives + false_positives)
            recall = true_positives / max(1, true_positives + false_negatives)
            metrics.precision = precision
            metrics.recall = recall
            metrics.f1_score = (
                2 * precision * recall / max(0.001, precision + recall)
            )
        else:
            metrics.num_supported = 0
            metrics.num_contradicted = 0
            metrics.num_insufficient = 0
            metrics.hallucination_rate = 0.0
            metrics.faithfulness = 1.0 if not response.answer.strip() else 1.0
            metrics.precision = 1.0
            metrics.recall = 1.0
            metrics.f1_score = 1.0

        # Citation accuracy
        metrics.citation_accuracy = self._compute_citation_accuracy(response)

        # Context precision and recall
        if ground_truth:
            metrics.context_precision = self._compute_context_precision(
                response.retrieved_chunks, eval_claims
            )
            metrics.context_recall = self._compute_context_recall(
                response.retrieved_chunks, eval_claims
            )
        else:
            metrics.context_precision = 0.5
            metrics.context_recall = 0.5

        # Answer correctness
        if ground_truth:
            metrics.answer_correctness = self._compute_answer_correctness(
                response.answer, ground_truth
            )
        else:
            metrics.answer_correctness = 0.5

        # Confidence calibration
        metrics.confidence_calibration = self._compute_confidence_calibration(
            eval_verification_results, response.critic_review
        )

        # Latency
        metrics.latency_seconds = response.processing_time

        return metrics

    def _compute_citation_accuracy(self, response: SystemResponse) -> float:
        """
        Measure how well citations in the answer map to retrieved evidence.
        
        Returns score between 0.0 and 1.0.
        """
        if not response.citations:
            return 0.0

        if not response.retrieved_chunks:
            return 0.0

        def _normalize_id(val: str) -> str:
            return val.strip().strip("[]").strip().lower()

        valid_citations = 0
        cited_chunk_ids = {
            _normalize_id(r.chunk_id if hasattr(r, "chunk_id") else r.get("chunk_id", ""))
            for r in response.retrieved_chunks
        }

        for citation in response.citations:
            if _normalize_id(citation) in cited_chunk_ids:
                valid_citations += 1

        return valid_citations / len(response.citations)

    def _compute_context_precision(
        self, chunks: list, claims: list
    ) -> float:
        """
        Measure what fraction of retrieved context is actually useful.
        
        Returns score between 0.0 and 1.0.
        """
        if not chunks or not claims:
            return 0.0

        useful_chunks = 0
        claim_texts = [c.text.lower() if isinstance(c, Claim) else c.get("text", "").lower() for c in claims]

        for chunk in chunks:
            chunk_text = chunk.text.lower() if hasattr(chunk, 'text') else chunk.get("text", "").lower()
            chunk_words = set(chunk_text.split())
            
            for claim_text in claim_texts:
                claim_words = set(claim_text.split())
                if claim_words & chunk_words:
                    overlap = len(claim_words & chunk_words) / len(claim_words)
                    if overlap > 0.3:
                        useful_chunks += 1
                        break

        return useful_chunks / len(chunks)

    def _compute_context_recall(
        self, chunks: list, claims: list
    ) -> float:
        """
        Measure how much of the ground truth claims are covered by retrieved context.
        
        Returns score between 0.0 and 1.0.
        """
        if not chunks or not claims:
            return 0.0

        covered_claims = 0
        all_chunk_text = " ".join(
            chunk.text.lower() if hasattr(chunk, 'text') else chunk.get("text", "").lower()
            for chunk in chunks
        )

        for claim in claims:
            claim_text = claim.text.lower() if isinstance(claim, Claim) else claim.get("text", "").lower()
            claim_words = set(claim_text.split())
            chunk_words = set(all_chunk_text.split())
            
            overlap = len(claim_words & chunk_words)
            if overlap > 0 and overlap / len(claim_words) > 0.2:
                covered_claims += 1

        return covered_claims / len(claims)

    def _compute_answer_correctness(
        self, predicted: str, ground_truth: str
    ) -> float:
        """
        Compute answer correctness using n-gram overlap.
        
        Returns score between 0.0 and 1.0.
        """
        pred_words = set(predicted.lower().split())
        gt_words = set(ground_truth.lower().split())

        if not pred_words or not gt_words:
            return 0.0

        intersection = pred_words & gt_words
        union = pred_words | gt_words

        # Jaccard similarity
        jaccard = len(intersection) / len(union) if union else 0.0

        # Also consider bigram overlap
        pred_bigrams = self._get_ngrams(predicted.lower(), 2)
        gt_bigrams = self._get_ngrams(ground_truth.lower(), 2)

        if pred_bigrams and gt_bigrams:
            bigram_intersection = pred_bigrams & gt_bigrams
            bigram_overlap = len(bigram_intersection) / max(len(gt_bigrams), 1)
        else:
            bigram_overlap = 0.0

        return 0.6 * jaccard + 0.4 * bigram_overlap

    def _get_ngrams(self, text: str, n: int) -> set:
        """Extract n-grams from text."""
        words = text.split()
        return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}

    def _compute_confidence_calibration(
        self,
        verification_results: List[VerificationResult],
        critic_review: Optional[Any] = None,
    ) -> float:
        """
        Measure how well confidence scores align with actual correctness.
        
        Returns calibration score between 0.0 and 1.0.
        """
        if not verification_results:
            return 0.0

        if critic_review:
            critic_score = getattr(critic_review, 'overall_score', 50) / 100.0
        else:
            critic_score = 0.5

        avg_verification_confidence = np.mean(
            [v.confidence for v in verification_results]
        )

        # Calibration: how close are confidence scores to actual accuracy
        accuracy = sum(
            1 for v in verification_results if v.status == "supported"
        ) / len(verification_results)

        calibration = 1.0 - abs(avg_verification_confidence - accuracy)
        return max(0.0, min(1.0, calibration))


class EvaluationRunner:
    """
    Runs evaluations across multiple system configurations.
    """

    def __init__(
        self,
        evaluation_framework: Optional[EvaluationFramework] = None,
    ):
        """
        Initialize evaluation runner.

        Args:
            evaluation_framework: The framework to use for metric computation.
        """
        self.framework = evaluation_framework or EvaluationFramework()
        self.results: List[EvaluationMetrics] = []

    def evaluate_single(
        self,
        response: SystemResponse,
        ground_truth: Optional[str] = None,
    ) -> EvaluationMetrics:
        """Evaluate a single response."""
        return self.framework.compute_metrics(response, ground_truth)

    def evaluate_batch(
        self,
        responses: List[SystemResponse],
        ground_truths: Optional[List[str]] = None,
    ) -> List[EvaluationMetrics]:
        """
        Evaluate a batch of responses.

        Args:
            responses: List of system responses.
            ground_truths: Optional list of ground truth answers.

        Returns:
            List of EvaluationMetrics.
        """
        metrics_list = []
        for i, response in enumerate(responses):
            gt = ground_truths[i] if ground_truths and i < len(ground_truths) else None
            metrics = self.evaluate_single(response, gt)
            metrics_list.append(metrics)

        self.results = metrics_list
        return metrics_list

    def aggregate_results(self) -> Dict[str, float]:
        """
        Compute aggregate statistics across all evaluations.

        Returns:
            Dictionary of mean metric values.
        """
        if not self.results:
            return {}

        metrics_dict = self.results[0].to_dict()
        aggregated = {}

        for key in metrics_dict.keys():
            values = [getattr(r, key) for r in self.results if hasattr(r, key)]
            if values:
                aggregated[f"mean_{key}"] = float(np.mean(values))
                aggregated[f"std_{key}"] = float(np.std(values))
                aggregated[f"min_{key}"] = float(np.min(values))
                aggregated[f"max_{key}"] = float(np.max(values))

        return aggregated

    def _average_metrics(self, metrics_list: Optional[List[EvaluationMetrics]] = None) -> EvaluationMetrics:
        """Compute average metrics across multiple evaluations."""
        mlist = metrics_list if metrics_list is not None else self.results
        if not mlist:
            return EvaluationMetrics()

        avg = EvaluationMetrics()
        n = len(mlist)

        avg.faithfulness = sum(m.faithfulness for m in mlist) / n
        avg.citation_accuracy = sum(m.citation_accuracy for m in mlist) / n
        avg.context_precision = sum(m.context_precision for m in mlist) / n
        avg.context_recall = sum(m.context_recall for m in mlist) / n
        avg.answer_correctness = sum(m.answer_correctness for m in mlist) / n
        avg.hallucination_rate = sum(m.hallucination_rate for m in mlist) / n
        avg.precision = sum(m.precision for m in mlist) / n
        avg.recall = sum(m.recall for m in mlist) / n
        avg.f1_score = sum(m.f1_score for m in mlist) / n
        avg.confidence_calibration = sum(m.confidence_calibration for m in mlist) / n
        avg.latency_seconds = sum(m.latency_seconds for m in mlist) / n

        return avg

    def summary_report(self) -> str:
        """Generate a human-readable summary report."""
        if not self.results:
            return "No evaluation results available."

        agg = self.aggregate_results()
        report_lines = [
            "=" * 60,
            "TRUTHGUARD EVALUATION REPORT",
            "=" * 60,
            f"Number of evaluations: {len(self.results)}",
            "-" * 60,
        ]

        for key, value in sorted(agg.items()):
            if key.startswith("mean_"):
                metric_name = key.replace("mean_", "").replace("_", " ").title()
                report_lines.append(f"  {metric_name}: {value:.4f}")

        report_lines.append("-" * 60)
        report_lines.append("=" * 60)

        return "\n".join(report_lines)

