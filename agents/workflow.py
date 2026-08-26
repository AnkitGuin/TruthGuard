"""
TruthGuard Multi-Agent Workflow

Orchestrates the multi-agent verification pipeline using LangGraph.
Implements three system configurations:
- Baseline RAG (retrieval + generation)
- RAG + Verification (retrieval + generation + claim extraction + verification)
- RAG + Multi-Agent (full pipeline with critic and revision)
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Literal, Optional, Tuple

from agents.base import AgentState

try:
    from langgraph.graph import END, StateGraph
except ImportError:
    END = "__END__"
    class StateGraph:
        """Lightweight fallback for LangGraph StateGraph when langgraph is not installed."""
        def __init__(self, state_schema: Any):
            self.state_schema = state_schema
            self.nodes: Dict[str, Any] = {}
            self.edges: List[Tuple[str, str]] = []
            self.conditional_edges: Dict[str, Tuple[Any, Dict[str, str]]] = {}

        def add_node(self, name: str, action: Any) -> None:
            self.nodes[name] = action

        def add_edge(self, start: str, end: str) -> None:
            self.edges.append((start, end))

        def add_conditional_edges(self, source: str, condition: Any, mapping: Dict[str, str]) -> None:
            self.conditional_edges[source] = (condition, mapping)

        def compile(self) -> Any:
            return CompiledGraph(self.nodes, self.edges, self.conditional_edges)

    class CompiledGraph:
        def __init__(self, nodes: Dict[str, Any], edges: List[Tuple[str, str]], conditional_edges: Dict[str, Tuple[Any, Dict[str, str]]]):
            self.nodes = nodes
            self.edges = edges
            self.conditional_edges = conditional_edges

        def invoke(self, state: AgentState) -> AgentState:
            current_node = "retrieve" if "retrieve" in self.nodes else (list(self.nodes.keys())[0] if self.nodes else END)
            while current_node and current_node != END:
                if current_node in self.nodes:
                    node_fn = self.nodes[current_node]
                    state = node_fn(state)

                if current_node in self.conditional_edges:
                    cond_fn, branch_map = self.conditional_edges[current_node]
                    branch_key = cond_fn(state)
                    next_node = branch_map.get(branch_key, END)
                else:
                    next_node = END
                    for s, e in self.edges:
                        if s == current_node:
                            next_node = e
                            break
                current_node = next_node
            return state
from agents.agents_impl import (
    RetrievalAgent,
    AnswerGenerationAgent,
    ClaimExtractionAgent,
    VerificationAgent,
    CriticAgent,
    RevisionAgent,
)
from agents.llm_wrapper import LLMWrapper
from configs.config import AgentSystem, SystemConfig
from retrieval import RetrievalPipeline
from utils import SystemResponse, EvaluationMetrics, Claim as ClaimData, VerificationResult, CriticReview, RetrievalResult

logger = logging.getLogger("truthguard.workflow")


class TruthGuardWorkflow:
    """
    Main orchestrator for the TruthGuard multi-agent system.
    
    Supports three modes:
    - baseline: Retrieval + Generation only
    - verification: Baseline + Claim Extraction + Verification
    - multi_agent: Full pipeline with Critic + Revision
    """

    def __init__(
        self,
        system_type: str = AgentSystem.MULTI_AGENT,
        config: Optional[SystemConfig] = None,
        retrieval_pipeline: Optional[RetrievalPipeline] = None,
        llm: Optional[LLMWrapper] = None,
    ):
        """
        Initialize the workflow.

        Args:
            system_type: One of 'baseline', 'verification', 'multi_agent'.
            config: System configuration.
            retrieval_pipeline: Pre-configured retrieval pipeline.
            llm: Pre-configured LLM wrapper.
        """
        self.system_type = system_type
        self.config = config or SystemConfig()
        self.retrieval_pipeline = retrieval_pipeline
        self.llm = llm
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow based on system type."""
        graph = StateGraph(AgentState)

        # Always include retrieval and generation
        retrieval_agent = RetrievalAgent(
            retrieval_pipeline=self.retrieval_pipeline,
            top_k=self.config.retrieval.top_k,
        )
        generation_agent = AnswerGenerationAgent(
            llm=self.llm,
            config=self.config.generation,
        )

        graph.add_node("retrieve", retrieval_agent.execute)
        graph.add_node("generate", generation_agent.execute)

        graph.add_edge("retrieve", "generate")

        if self.system_type == AgentSystem.VERIFICATION:
            claim_agent = ClaimExtractionAgent(
                llm=self.llm,
                config=self.config.verification,
            )
            verification_agent = VerificationAgent(
                llm=self.llm,
                config=self.config.verification,
            )

            graph.add_node("extract_claims", claim_agent.execute)
            graph.add_node("verify_claims", verification_agent.execute)

            graph.add_edge("generate", "extract_claims")
            graph.add_edge("extract_claims", "verify_claims")
            graph.add_edge("verify_claims", END)

            return graph.compile()

        elif self.system_type == AgentSystem.MULTI_AGENT:
            claim_agent = ClaimExtractionAgent(
                llm=self.llm,
                config=self.config.verification,
            )
            verification_agent = VerificationAgent(
                llm=self.llm,
                config=self.config.verification,
            )
            critic_agent = CriticAgent(
                llm=self.llm,
                config=self.config.critic,
            )
            revision_agent = RevisionAgent(
                llm=self.llm,
                config=self.config.revision,
            )

            graph.add_node("extract_claims", claim_agent.execute)
            graph.add_node("verify_claims", verification_agent.execute)
            graph.add_node("critique", critic_agent.execute)

            def should_revise(state: AgentState) -> Literal["revise", "end"]:
                """Decision node: whether to revise based on critic score."""
                confidence = state.metadata.get("confidence_score", 0)
                threshold = self.config.critic.confidence_threshold
                if confidence < threshold and state.revision_count < self.config.revision.max_revision_rounds:
                    return "revise"
                return "end"

            graph.add_node("revise", revision_agent.execute)

            graph.add_edge("generate", "extract_claims")
            graph.add_edge("extract_claims", "verify_claims")
            graph.add_edge("verify_claims", "critique")
            graph.add_conditional_edges("critique", should_revise, {"revise": "revise", "end": END})
            graph.add_edge("revise", END)

            return graph.compile()

        else:  # baseline
            graph.add_edge("generate", END)
            return graph.compile()

    def run(self, question: str) -> SystemResponse:
        """
        Run the full pipeline for a given question.

        Args:
            question: The user's question.

        Returns:
            SystemResponse with answer, claims, verification results, etc.
        """
        start_time = time.time()
        logger.info(f"Running {self.system_type} pipeline for question: {question[:80]}...")

        initial_state = AgentState(question=question)

        try:
            final_state = self.graph.invoke(initial_state)
        except Exception as e:
            logger.error(f"Workflow execution failed: {e}")
            final_state = AgentState(
                question=question,
                answer=f"Error processing question: {e}",
                metadata={"error": str(e)},
            )

        processing_time = time.time() - start_time

        # Build the response
        answer = final_state.final_answer or final_state.answer or "No answer generated."
        
        response = SystemResponse(
            question=question,
            answer=answer,
            system_type=self.system_type,
            processing_time=round(processing_time, 2),
            revision_count=final_state.revision_count,
        )

        # Populate claims
        for claim_dict in final_state.claims:
            response.claims.append(ClaimData(
                claim_id=claim_dict.get("claim_id", "unknown"),
                text=claim_dict.get("text", ""),
                status=claim_dict.get("status", "unverified"),
            ))

        # Populate verification results
        for vr_dict in final_state.verification_results:
            claim_data = vr_dict.get("claim", {})
            claim_obj = ClaimData(
                claim_id=claim_data.get("claim_id", "unknown"),
                text=claim_data.get("text", ""),
                status=claim_data.get("status", "unverified"),
                confidence=claim_data.get("confidence", 0.0),
            )
            response.verification_results.append(VerificationResult(
                claim=claim_obj,
                status=vr_dict.get("status", "unknown"),
                confidence=vr_dict.get("confidence", 0.0),
                reasoning=vr_dict.get("reasoning", ""),
            ))

        # Populate critic review
        if final_state.critic_review:
            cr = final_state.critic_review
            response.critic_review = CriticReview(
                overall_score=cr.get("overall_score", 0),
                faithfulness_score=cr.get("faithfulness_score", 0),
                completeness_score=cr.get("completeness_score", 0),
                relevance_score=cr.get("relevance_score", 0),
                citation_quality=cr.get("citation_quality", 0),
                logical_consistency=cr.get("logical_consistency", 0),
                strengths=cr.get("strengths", []),
                weaknesses=cr.get("weaknesses", []),
                suggestions=cr.get("suggestions", []),
            )

        # Populate retrieved chunks
        for chunk_dict in final_state.retrieved_chunks:
            response.retrieved_chunks.append(RetrievalResult(
                chunk_id=chunk_dict.get("chunk_id", "unknown"),
                text=chunk_dict.get("text", ""),
                source=chunk_dict.get("source", "unknown"),
                score=chunk_dict.get("score", 0.0),
                metadata=chunk_dict.get("metadata", {}),
            ))

        # Extract citations from answer
        response.citations = self._extract_citations(answer)

        # Set metadata from final state
        response.hallucination_rate = final_state.metadata.get("hallucination_rate", 0.0)
        response.confidence_score = final_state.metadata.get("confidence_score", 0.0)

        logger.info(f"Pipeline complete in {processing_time:.2f}s")
        return response

    def _extract_citations(self, text: str) -> List[str]:
        """Extract citation references from the answer text."""
        import re
        return re.findall(r'\[chunk_\d+\]', text)

    def get_metrics(self, response: SystemResponse, ground_truth: Optional[str] = None) -> EvaluationMetrics:
        """Compute evaluation metrics for a response."""
        from evaluation import EvaluationFramework
        evaluator = EvaluationFramework()
        return evaluator.compute_metrics(response, ground_truth)
