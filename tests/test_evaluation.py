"""
Tests for TruthGuard Evaluation Module.
"""

from __future__ import annotations

import pytest
import numpy as np

from evaluation import EvaluationFramework, EvaluationRunner, QAPair
from utils import (
    SystemResponse,
    EvaluationMetrics,
    Claim,
    VerificationResult,
    RetrievalResult,
    CriticReview,
)


class TestEvaluationFramework:
    """Tests for EvaluationFramework."""

    def setup_method(self):
        self.framework = EvaluationFramework()

    def test_compute_metrics_basic(self):
        """Test basic metric computation."""
        response = SystemResponse(
            question="What is CERN?",
            answer="CERN is the European Organization for Nuclear Research.",
            system_type="baseline",
            claims=[
                Claim(claim_id="c1", text="CERN is European.", status="unverified"),
                Claim(claim_id="c2", text="CERN studies nuclear research.", status="unverified"),
            ],
            retrieved_chunks=[
                RetrievalResult(chunk_id="ch1", text="CERN is the European Organization for Nuclear Research.", source="test", score=0.9),
            ],
            citations=["[ch1]"],
        )
        metrics = self.framework.compute_metrics(response)
        assert isinstance(metrics, EvaluationMetrics)

    def test_hallucination_rate_computation(self):
        """Test hallucination rate is computed correctly."""
        response = SystemResponse(
            question="Test?",
            answer="Answer with claims.",
            system_type="verification",
            claims=[
                Claim(claim_id="c1", text="Claim 1", status="supported"),
                Claim(claim_id="c2", text="Claim 2", status="contradicted"),
                Claim(claim_id="c3", text="Claim 3", status="insufficient_evidence"),
            ],
            verification_results=[
                VerificationResult(
                    claim=Claim(claim_id="c1", text="Claim 1", status="supported", confidence=0.9),
                    status="supported", confidence=0.9, reasoning="Evidence supports."
                ),
                VerificationResult(
                    claim=Claim(claim_id="c2", text="Claim 2", status="contradicted", confidence=0.1),
                    status="contradicted", confidence=0.1, reasoning="Evidence contradicts."
                ),
                VerificationResult(
                    claim=Claim(claim_id="c3", text="Claim 3", status="insufficient_evidence", confidence=0.3),
                    status="insufficient_evidence", confidence=0.3, reasoning="No evidence."
                ),
            ],
        )
        metrics = self.framework.compute_metrics(response)
        assert metrics.num_claims == 3
        assert metrics.num_supported == 1
        assert metrics.num_contradicted == 1
        assert metrics.num_insufficient == 1
        assert abs(metrics.hallucination_rate - 2/3) < 0.01
        assert abs(metrics.faithfulness - 1/3) < 0.01

    def test_citation_accuracy_all_valid(self):
        """Test citation accuracy when all citations are valid."""
        response = SystemResponse(
            question="Test?",
            answer="Answer [chunk_0] with [chunk_1] citations.",
            system_type="baseline",
            retrieved_chunks=[
                RetrievalResult(chunk_id="chunk_0", text="Evidence 0", source="test", score=0.9),
                RetrievalResult(chunk_id="chunk_1", text="Evidence 1", source="test", score=0.8),
            ],
            citations=["[chunk_0]", "[chunk_1]"],
        )
        metrics = self.framework.compute_metrics(response)
        assert metrics.citation_accuracy == 1.0

    def test_citation_accuracy_partial(self):
        """Test citation accuracy when some citations are invalid."""
        response = SystemResponse(
            question="Test?",
            answer="Answer [chunk_0] and [chunk_99].",
            system_type="baseline",
            retrieved_chunks=[
                RetrievalResult(chunk_id="chunk_0", text="Evidence 0", source="test", score=0.9),
            ],
            citations=["[chunk_0]", "[chunk_99]"],
        )
        metrics = self.framework.compute_metrics(response)
        assert metrics.citation_accuracy == 0.5

    def test_context_precision(self):
        """Test context precision computation."""
        response = SystemResponse(
            question="What is CERN?",
            answer="CERN is the European Organization for Nuclear Research [chunk_0].",
            system_type="baseline",
            claims=[
                Claim(claim_id="c1", text="CERN is European.", status="supported"),
            ],
            retrieved_chunks=[
                RetrievalResult(chunk_id="chunk_0", text="CERN is the European Organization for Nuclear Research.", source="test", score=0.9),
                RetrievalResult(chunk_id="chunk_1", text="Unrelated content about cooking recipes.", source="test", score=0.3),
            ],
        )
        metrics = self.framework.compute_metrics(response, ground_truth="CERN is a European nuclear research organization.")
        assert 0.0 <= metrics.context_precision <= 1.0

    def test_answer_correctness(self):
        """Test answer correctness computation."""
        predicted = "CERN is the European Organization for Nuclear Research."
        ground_truth = "CERN is a European nuclear research organization."
        score = self.framework._compute_answer_correctness(predicted, ground_truth)
        assert 0.0 <= score <= 1.0

    def test_confidence_calibration(self):
        """Test confidence calibration computation."""
        results = [
            VerificationResult(
                claim=Claim(claim_id="c1", text="C1", status="supported", confidence=0.9),
                status="supported", confidence=0.9, reasoning="Good."
            ),
            VerificationResult(
                claim=Claim(claim_id="c2", text="C2", status="supported", confidence=0.8),
                status="supported", confidence=0.8, reasoning="Good."
            ),
        ]
        calibration = self.framework._compute_confidence_calibration(results)
        assert 0.0 <= calibration <= 1.0

    def test_ngram_extraction(self):
        """Test n-gram extraction."""
        text = "the quick brown fox"
        bigrams = self.framework._get_ngrams(text, 2)
        assert ("the", "quick") in bigrams
        assert ("quick", "brown") in bigrams
        assert ("brown", "fox") in bigrams
        assert len(bigrams) == 3

    def test_empty_response_metrics(self):
        """Test metrics for empty response."""
        response = SystemResponse(
            question="Test?",
            answer="",
            system_type="baseline",
        )
        metrics = self.framework.compute_metrics(response)
        assert metrics.hallucination_rate == 0.0


class TestEvaluationRunner:
    """Tests for EvaluationRunner."""

    def setup_method(self):
        self.runner = EvaluationRunner()

    def test_evaluate_single(self):
        """Test single response evaluation."""
        response = SystemResponse(
            question="Test?",
            answer="A test answer.",
            system_type="baseline",
            claims=[Claim(claim_id="c1", text="A claim.", status="supported")],
        )
        metrics = self.runner.evaluate_single(response)
        assert isinstance(metrics, EvaluationMetrics)

    def test_evaluate_batch(self):
        """Test batch evaluation."""
        responses = [
            SystemResponse(question=f"Q{i}", answer=f"A{i}", system_type="baseline")
            for i in range(5)
        ]
        results = self.runner.evaluate_batch(responses)
        assert len(results) == 5

    def test_aggregate_results(self):
        """Test result aggregation."""
        responses = [
            SystemResponse(
                question=f"Q{i}",
                answer=f"A{i}",
                system_type="baseline",
                verification_results=[
                    VerificationResult(
                        claim=Claim(claim_id=f"c{i}", text=f"Claim {i}", status="supported", confidence=0.8),
                        status="supported",
                        confidence=0.8,
                        reasoning="Evidence supports.",
                    )
                ],
            )
            for i in range(3)
        ]
        self.runner.evaluate_batch(responses)
        agg = self.runner.aggregate_results()
        assert "mean_faithfulness" in agg
        assert "mean_hallucination_rate" in agg

    def test_summary_report(self):
        """Test summary report generation."""
        responses = [
            SystemResponse(
                question="Q1",
                answer="A1",
                system_type="baseline",
                verification_results=[
                    VerificationResult(
                        claim=Claim(claim_id="c1", text="C1", status="supported", confidence=0.9),
                        status="supported",
                        confidence=0.9,
                        reasoning="Supported.",
                    ),
                ],
            )
        ]
        self.runner.evaluate_batch(responses)
        report = self.runner.summary_report()
        assert "TRUTHGUARD EVALUATION REPORT" in report
        assert "Faithfulness" in report

    def test_empty_aggregate(self):
        """Test aggregation with no results."""
        agg = self.runner.aggregate_results()
        assert agg == {}

    def test_empty_report(self):
        """Test report with no results."""
        report = self.runner.summary_report()
        assert "No evaluation results" in report


class TestQAPair:
    """Tests for QAPair dataclass."""

    def test_creation(self):
        """Test QAPair creation."""
        pair = QAPair(
            question="What is CERN?",
            ground_truth_answer="CERN is a nuclear research organization.",
            ground_truth_claims=["CERN is European.", "CERN does nuclear research."],
        )
        assert pair.question == "What is CERN?"
        assert len(pair.ground_truth_claims) == 2

    def test_empty_claims(self):
        """Test QAPair with no claims."""
        pair = QAPair(
            question="Test?",
            ground_truth_answer="Answer.",
        )
        assert pair.ground_truth_claims == []
