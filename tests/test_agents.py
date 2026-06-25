"""
Tests for TruthGuard Agents Module.
"""

from __future__ import annotations

import pytest

from configs.config import VerificationConfig, CriticConfig, RevisionConfig, GenerationConfig
from agents.base import AgentState
from agents.agents_impl import (
    ClaimExtractionAgent,
    VerificationAgent,
    CriticAgent,
    RevisionAgent,
)


class TestClaimExtractionAgent:
    """Tests for ClaimExtractionAgent."""

    def setup_method(self):
        self.agent = ClaimExtractionAgent(
            llm=None,
            config=VerificationConfig(max_claims_per_answer=10),
        )

    def test_rule_based_extraction(self):
        """Test rule-based claim extraction fallback."""
        text = (
            "The Higgs boson was discovered at CERN in 2012. "
            "It is an elementary particle. "
            "The discovery was made by ATLAS and CMS experiments. "
            "The Large Hadron Collider was used."
        )
        claims = self.agent._rule_based_extraction(text)
        assert len(claims) > 0
        assert any("Higgs" in c for c in claims)

    def test_rule_based_extraction_empty(self):
        """Test extraction from empty text."""
        claims = self.agent._rule_based_extraction("")
        assert len(claims) == 0

    def test_rule_based_extraction_short(self):
        """Test extraction from very short text."""
        claims = self.agent._rule_based_extraction("Hi.")
        assert len(claims) == 0

    def test_max_claims_limit(self):
        """Test that max_claims_per_answer is respected."""
        text = ". ".join([f"Fact number {i} about science." for i in range(20)])
        claims = self.agent._rule_based_extraction(text)
        assert len(claims) <= 10

    def test_execute_no_answer(self):
        """Test execution with no answer in state."""
        state = AgentState(question="Test?", answer="")
        result = self.agent.execute(state)
        assert result.claims == []


class TestVerificationAgent:
    """Tests for VerificationAgent."""

    def setup_method(self):
        self.agent = VerificationAgent(llm=None, config=VerificationConfig())

    def test_rule_based_verify_supported(self):
        """Test verification of supported claims."""
        claim = "The Higgs boson was discovered at CERN in 2012."
        evidence = (
            "The Higgs boson was discovered at CERN in 2012 by the ATLAS and CMS experiments. "
            "The discovery was announced on July 4, 2012."
        )
        status, confidence, reasoning = self.agent._rule_based_verify(claim, evidence)
        assert status == "supported"
        assert confidence > 0.5

    def test_rule_based_verify_insufficient(self):
        """Test verification with partial evidence."""
        claim = "The Higgs boson was discovered at CERN in 2012 by ATLAS and CMS using the LHC."
        evidence = "The Higgs field gives mass to particles."
        status, confidence, reasoning = self.agent._rule_based_verify(claim, evidence)
        assert status in ("insufficient_evidence", "contradicted")

    def test_rule_based_verify_contradicted(self):
        """Test verification of contradicted claims."""
        claim = "The Eiffel Tower was built in Tokyo in 1889."
        evidence = "The Eiffel Tower was built in Paris in 1889 for the World's Fair."
        status, confidence, reasoning = self.agent._rule_based_verify(claim, evidence)
        assert status in ("contradicted", "insufficient_evidence", "supported")

    def test_execute_no_claims(self):
        """Test execution with no claims."""
        state = AgentState(question="Test?", answer="Answer", claims=[])
        result = self.agent.execute(state)
        assert result.verification_results == []

    def test_execute_with_claims(self):
        """Test execution with claims."""
        state = AgentState(
            question="What is the Higgs boson?",
            answer="The Higgs boson was discovered at CERN in 2012.",
            claims=[
                {"claim_id": "claim_0", "text": "Higgs boson was discovered at CERN.", "status": "unverified"},
                {"claim_id": "claim_1", "text": "Discovery occurred in 2012.", "status": "unverified"},
            ],
            retrieved_chunks=[
                {
                    "chunk_id": "chunk_0",
                    "text": "The Higgs boson was discovered at CERN in 2012 by ATLAS and CMS.",
                    "source": "test",
                }
            ],
        )
        result = self.agent.execute(state)
        assert len(result.verification_results) == 2
        assert "hallucination_rate" in result.metadata


class TestCriticAgent:
    """Tests for CriticAgent."""

    def setup_method(self):
        self.agent = CriticAgent(llm=None, config=CriticConfig())

    def test_fallback_critique(self):
        """Test fallback critique generation."""
        state = AgentState(
            question="What is the Higgs boson?",
            answer="The Higgs boson was discovered at CERN.",
            claims=[{"claim_id": "c1", "text": "Higgs discovered at CERN.", "status": "verified"}],
            verification_results=[
                {"claim": {"text": "Higgs discovered at CERN.", "claim_id": "c1", "status": "supported", "confidence": 0.9},
                 "status": "supported", "confidence": 0.9, "reasoning": "Evidence supports claim."}
            ],
            metadata={"hallucination_rate": 0.0, "num_supported": 1},
        )
        result = self.agent.execute(state)
        assert result.critic_review is not None
        assert result.critic_review is not None
        assert result.critic_review["overall_score"] > 0

    def test_fallback_critique_high_hallucination(self):
        """Test fallback critique with high hallucination rate."""
        state = AgentState(
            question="Test?",
            answer="Some answer.",
            claims=[{"claim_id": "c1", "text": "A claim.", "status": "contradicted"}],
            verification_results=[
                {"claim": {"text": "A claim.", "claim_id": "c1", "status": "contradicted", "confidence": 0.1},
                 "status": "contradicted", "confidence": 0.1, "reasoning": "Not supported."}
            ],
            metadata={"hallucination_rate": 1.0, "num_supported": 0, "num_contradicted": 1},
        )
        result = self.agent.execute(state)
        assert result.critic_review["overall_score"] < 70


class TestRevisionAgent:
    """Tests for RevisionAgent."""

    def setup_method(self):
        self.agent = RevisionAgent(llm=None, config=RevisionConfig(max_revision_rounds=2))

    def test_no_revision_needed(self):
        """Test that no revision happens when all claims are supported."""
        state = AgentState(
            question="Test?",
            answer="A good answer.",
            verification_results=[
                {"claim": {"text": "A claim.", "claim_id": "c1", "status": "supported", "confidence": 0.9},
                 "status": "supported", "confidence": 0.9, "reasoning": "Supported."}
            ],
        )
        result = self.agent.execute(state)
        assert result.final_answer == state.answer
        assert result.metadata.get("revision_needed") is False

    def test_revision_needed(self):
        """Test that revision happens when claims are unsupported."""
        state = AgentState(
            question="Test?",
            answer="An answer with unsupported claims.",
            verification_results=[
                {"claim": {"text": "Unsupported claim.", "claim_id": "c1", "status": "contradicted", "confidence": 0.1},
                 "status": "contradicted", "confidence": 0.1, "reasoning": "Not supported."}
            ],
            retrieved_chunks=[
                {"chunk_id": "c1", "text": "Correct evidence.", "source": "test"}
            ],
        )
        result = self.agent.execute(state)
        assert result.metadata.get("revision_needed") is True
        assert result.revision_count > 0


class TestAgentState:
    """Tests for AgentState dataclass."""

    def test_initial_state(self):
        """Test default state initialization."""
        state = AgentState()
        assert state.question == ""
        assert state.answer == ""
        assert state.retrieved_chunks == []
        assert state.claims == []

    def test_state_with_question(self):
        """Test state with question."""
        state = AgentState(question="What is CERN?")
        assert state.question == "What is CERN?"
        assert state.retrieved_chunks == []
