"""
TruthGuard Agent Implementations

Implements all six agents:
1. Retrieval Agent
2. Answer Generation Agent
3. Claim Extraction Agent
4. Verification Agent
5. Critic Agent
6. Revision Agent
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

from configs.config import VerificationConfig, CriticConfig, RevisionConfig, GenerationConfig
from agents.base import BaseAgent, AgentState
from agents.llm_wrapper import LLMWrapper
from retrieval import RetrievalPipeline
from utils import Claim, RetrievalResult

logger = logging.getLogger("truthguard.agents")

# ---- Prompt Templates ----

ANSWER_GENERATION_PROMPT = """You are a research assistant that answers questions based ONLY on the provided evidence.

Question: {question}

Evidence (retrieved chunks):
{evidence}

Instructions:
1. Answer the question using ONLY the information in the evidence above.
2. Cite your sources using the format [chunk_id] after each factual statement.
3. If the evidence does not contain enough information, say so explicitly.
4. Do not fabricate information or make assumptions beyond the evidence.
5. Be precise and factual.

Answer:"""

CLAIM_EXTRACTION_PROMPT = """Extract all individual factual claims from the following text. 
Each claim should be a single, atomic statement that can be independently verified.

Text: {text}

Return your response as a JSON array of claim strings. Example:
["Claim 1 text", "Claim 2 text", "Claim 3 text"]

Claims:"""

VERIFICATION_PROMPT = """You are a fact-checking agent. Verify whether the following claim is supported by the provided evidence.

Claim: {claim}

Evidence: {evidence}

Classify the claim as one of:
- "supported": The evidence clearly supports the claim.
- "contradicted": The evidence contradicts the claim.
- "insufficient_evidence": There is not enough evidence to verify the claim.

Return your response as JSON:
{{"status": "supported|contradicted|insufficient_evidence", "confidence": 0.0-1.0, "reasoning": "brief explanation"}}

Response:"""

CRITIC_PROMPT = """You are a quality assurance critic. Review the following answer for quality, accuracy, and evidence-based reasoning.

Question: {question}
Answer: {answer}
Extracted Claims: {claims}
Verification Results: {verification_results}
Retrieved Evidence: {evidence}

Evaluate the answer on the following criteria (score 0-100 each):
1. Faithfulness: How well the answer stays grounded in the evidence.
2. Completeness: How thoroughly the answer addresses the question.
3. Relevance: How relevant the answer is to the question.
4. Citation Quality: How well citations map to evidence.
5. Logical Consistency: Whether the reasoning is sound.

Return your response as JSON:
{{
  "overall_score": 0-100,
  "faithfulness_score": 0-100,
  "completeness_score": 0-100,
  "relevance_score": 0-100,
  "citation_quality": 0-100,
  "logical_consistency": 0-100,
  "strengths": ["strength 1", "strength 2"],
  "weaknesses": ["weakness 1", "weakness 2"],
  "suggestions": ["suggestion 1", "suggestion 2"]
}}

Critique:"""

REVISION_PROMPT = """You are a revision agent. Improve the following answer based on the critique and verification results.

Original Answer: {answer}

Unsupported Claims: {unsupported_claims}

Critique: {critique}

Retrieved Evidence: {evidence}

Instructions:
1. Remove or correct any claims that were not supported by evidence.
2. Strengthen citations.
3. Improve clarity and accuracy.
4. Stay strictly grounded in the provided evidence.
5. If the evidence is insufficient, acknowledge the limitations.

Revised Answer:"""


class RetrievalAgent(BaseAgent):
    """
    Agent 1: Retrieval Agent
    
    Handles document retrieval, ranking, and evidence collection.
    """

    def __init__(self, retrieval_pipeline: Optional[RetrievalPipeline] = None, 
                 top_k: int = 5, name: str = "RetrievalAgent"):
        super().__init__(name=name)
        self.retrieval_pipeline = retrieval_pipeline
        self.top_k = top_k

    def execute(self, state: AgentState) -> AgentState:
        """Retrieve relevant chunks for the given question."""
        if self.retrieval_pipeline is None:
            self._log("No retrieval pipeline configured", "warning")
            state.metadata["retrieval_status"] = "no_pipeline"
            return state

        self._log(f"Retrieving evidence for question: {state.question[:80]}...")

        try:
            results = self.retrieval_pipeline.search(state.question, top_k=self.top_k)
            
            state.retrieved_chunks = []
            for r in results:
                chunk_dict = {
                    "chunk_id": r.chunk_id,
                    "text": r.text,
                    "source": r.source,
                    "score": r.score,
                    "metadata": r.metadata
                }
                state.retrieved_chunks.append(chunk_dict)

            state.metadata["num_retrieved"] = len(results)
            state.metadata["retrieval_status"] = "success"
            self._log(f"Retrieved {len(results)} chunks")
        except Exception as e:
            self._log(f"Retrieval failed: {e}", "error")
            state.metadata["retrieval_status"] = f"error: {e}"

        return state

    def set_pipeline(self, pipeline: RetrievalPipeline) -> None:
        """Attach a retrieval pipeline."""
        self.retrieval_pipeline = pipeline


class AnswerGenerationAgent(BaseAgent):
    """
    Agent 2: Answer Generation Agent
    
    Generates answers from retrieved evidence with citations.
    """

    def __init__(self, llm: Optional[LLMWrapper] = None,
                 config: Optional[GenerationConfig] = None,
                 name: str = "AnswerGenerationAgent"):
        super().__init__(llm=llm, name=name)
        self.config = config or GenerationConfig()

    def execute(self, state: AgentState) -> AgentState:
        """Generate an answer based on retrieved chunks."""
        self._log("Generating answer from evidence")

        if not state.retrieved_chunks:
            state.answer = "No relevant evidence was found to answer this question."
            state.metadata["generation_status"] = "no_evidence"
            return state

        # Format evidence with chunk IDs
        evidence_text = ""
        for i, chunk in enumerate(state.retrieved_chunks):
            evidence_text += f"[chunk_{i}] {chunk['text']}\n\n"

        prompt = ANSWER_GENERATION_PROMPT.format(
            question=state.question,
            evidence=evidence_text
        )

        if self.llm and self.llm.is_loaded:
            try:
                response = self.llm.generate(
                    prompt=prompt,
                    temperature=self.config.temperature,
                    max_new_tokens=self.config.max_new_tokens,
                    top_p=self.config.top_p,
                )
                state.answer = response.text
                state.metadata["generation_status"] = "success"
                self._log("Answer generated successfully")
            except Exception as e:
                self._log(f"Generation failed: {e}", "error")
                state.answer = f"Error generating answer: {str(e)}"
                state.metadata["generation_status"] = f"error: {e}"
        else:
            # Fallback: construct answer from top evidence
            state.answer = self._construct_fallback_answer(state.question, state.retrieved_chunks)
            state.metadata["generation_status"] = "fallback"

        return state

    def _construct_fallback_answer(self, question: str, chunks: List[Dict]) -> str:
        """Construct a simple answer from chunks when LLM is unavailable."""
        top_chunks = chunks[:3]
        answer_parts = [f"Based on the retrieved evidence for '{question}':\n"]
        for i, chunk in enumerate(top_chunks):
            cid = chunk.get("chunk_id", f"chunk_{i}")
            text = chunk.get("text", "")[:300]
            answer_parts.append(f"[{cid}] {text}")
        return "\n\n".join(answer_parts)


class ClaimExtractionAgent(BaseAgent):
    """
    Agent 3: Claim Extraction Agent
    
    Extracts individual factual claims from generated answers.
    """

    def __init__(self, llm: Optional[LLMWrapper] = None,
                 config: Optional[VerificationConfig] = None,
                 name: str = "ClaimExtractionAgent"):
        super().__init__(llm=llm, name=name)
        self.config = config or VerificationConfig()

    def execute(self, state: AgentState) -> AgentState:
        """Extract claims from the generated answer."""
        self._log("Extracting factual claims")

        if not state.answer:
            state.claims = []
            return state

        prompt = CLAIM_EXTRACTION_PROMPT.format(text=state.answer)

        claims_list: List[str] = []

        if self.llm and self.llm.is_loaded:
            try:
                response = self.llm.generate_json(
                    prompt=prompt,
                    temperature=self.config.claim_extraction_temperature,
                    max_new_tokens=256,
                )
                raw_claims = response if isinstance(response, list) else response.get("claims", [])
                claims_list = [str(c).strip() for c in raw_claims if str(c).strip()]
            except Exception as e:
                self._log(f"LLM claim extraction failed: {e}. Using rule-based fallback.", "warning")
                claims_list = self._rule_based_extraction(state.answer)
        else:
            claims_list = self._rule_based_extraction(state.answer)

        # Limit number of claims
        claims_list = claims_list[:self.config.max_claims_per_answer]

        # Convert to Claim objects
        state.claims = [
            {
                "claim_id": f"claim_{i}",
                "text": claim_text,
                "status": "unverified",
            }
            for i, claim_text in enumerate(claims_list)
        ]

        self._log(f"Extracted {len(state.claims)} claims")
        return state

    def _rule_based_extraction(self, text: str) -> List[str]:
        """Extract claims using heuristic rules when LLM is unavailable."""
        claims = []
        
        # Split on sentence boundaries
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        for sentence in sentences:
            sentence = sentence.strip()
            # Skip very short sentences, citations-only, and meta-text
            if len(sentence) < 15:
                continue
            if sentence.startswith("[chunk_") or sentence.startswith("Based on"):
                continue
            # Remove citation markers
            clean = re.sub(r'\[chunk_\d+\]', '', sentence).strip()
            if clean:
                claims.append(clean)
        
        # If too many claims, take the most substantial ones
        if len(claims) > self.config.max_claims_per_answer:
            claims = sorted(claims, key=len, reverse=True)[:self.config.max_claims_per_answer]
        
        return claims


class VerificationAgent(BaseAgent):
    """
    Agent 4: Verification Agent
    
    Verifies each extracted claim against retrieved evidence.
    """

    def __init__(self, llm: Optional[LLMWrapper] = None,
                 config: Optional[VerificationConfig] = None,
                 name: str = "VerificationAgent"):
        super().__init__(llm=llm, name=name)
        self.config = config or VerificationConfig()

    def execute(self, state: AgentState) -> AgentState:
        """Verify each claim against the evidence."""
        self._log(f"Verifying {len(state.claims)} claims")

        if not state.claims:
            state.verification_results = []
            return state

        # Build evidence context
        evidence_text = ""
        for chunk in state.retrieved_chunks:
            evidence_text += f"- [{chunk.get('chunk_id', 'unknown')}] {chunk.get('text', '')[:500]}\n\n"

        verification_results = []

        for claim_dict in state.claims:
            claim_text = claim_dict.get("text", "")

            prompt = VERIFICATION_PROMPT.format(
                claim=claim_text,
                evidence=evidence_text
            )

            if self.llm and self.llm.is_loaded:
                try:
                    result = self.llm.generate_json(
                        prompt=prompt,
                        temperature=self.config.verification_temperature,
                        max_new_tokens=256,
                    )
                    status = result.get("status", "insufficient_evidence")
                    confidence = float(result.get("confidence", 0.5))
                    reasoning = result.get("reasoning", "")
                except Exception as e:
                    self._log(f"Verification failed for claim: {e}", "warning")
                    status = "insufficient_evidence"
                    confidence = 0.0
                    reasoning = f"Verification error: {e}"
            else:
                # Rule-based verification fallback
                status, confidence, reasoning = self._rule_based_verify(claim_text, evidence_text)

            claim_obj = Claim(
                claim_id=claim_dict.get("claim_id", "unknown"),
                text=claim_text,
                status=status,
                confidence=confidence,
            )

            verification_results.append({
                "claim": claim_obj.to_dict(),
                "status": status,
                "confidence": confidence,
                "reasoning": reasoning,
            })

        state.verification_results = verification_results

        # Compute hallucination rate
        total = len(verification_results)
        if total > 0:
            unsupported = sum(
                1 for v in verification_results 
                if v["status"] in ("contradicted", "insufficient_evidence")
            )
            state.metadata["hallucination_rate"] = unsupported / total
            state.metadata["num_supported"] = sum(
                1 for v in verification_results if v["status"] == "supported"
            )
            state.metadata["num_contradicted"] = sum(
                1 for v in verification_results if v["status"] == "contradicted"
            )
            state.metadata["num_insufficient"] = sum(
                1 for v in verification_results if v["status"] == "insufficient_evidence"
            )
        else:
            state.metadata["hallucination_rate"] = 0.0

        self._log(f"Verification complete. Hallucination rate: {state.metadata.get('hallucination_rate', 0):.2f}")
        return state

    def _rule_based_verify(self, claim: str, evidence: str) -> tuple:
        """Simple rule-based claim verification fallback."""
        claim_lower = claim.lower()
        evidence_lower = evidence.lower()
        
        # Check for keyword overlap
        claim_words = set(re.findall(r'\b\w+\b', claim_lower))
        evidence_words = set(re.findall(r'\b\w+\b', evidence_lower))
        
        if not claim_words:
            return ("insufficient_evidence", 0.0, "Empty claim")
        
        overlap = claim_words & evidence_words
        overlap_ratio = len(overlap) / len(claim_words)
        
        if overlap_ratio > 0.6:
            return ("supported", min(overlap_ratio, 1.0), 
                    f"High keyword overlap: {overlap_ratio:.2f}")
        elif overlap_ratio > 0.3:
            return ("insufficient_evidence", overlap_ratio,
                    f"Partial keyword overlap: {overlap_ratio:.2f}")
        else:
            return ("contradicted", overlap_ratio,
                    f"Low keyword overlap: {overlap_ratio:.2f}")


class CriticAgent(BaseAgent):
    """
    Agent 5: Critic Agent
    
    Reviews answer quality and produces a confidence score.
    """

    def __init__(self, llm: Optional[LLMWrapper] = None,
                 config: Optional[CriticConfig] = None,
                 name: str = "CriticAgent"):
        super().__init__(llm=llm, name=name)
        self.config = config or CriticConfig()

    def execute(self, state: AgentState) -> AgentState:
        """Critique the answer and produce a confidence score."""
        self._log("Running critic review")

        # Format verification results for the prompt
        vr_text = ""
        for vr in state.verification_results:
            vr_text += f"- Claim: {vr['claim']['text']}\n  Status: {vr['status']}\n  Confidence: {vr['confidence']}\n\n"

        evidence_text = ""
        for chunk in state.retrieved_chunks:
            evidence_text += f"[{chunk.get('chunk_id', 'unknown')}] {chunk.get('text', '')[:400]}\n\n"

        prompt = CRITIC_PROMPT.format(
            question=state.question,
            answer=state.answer,
            claims=json.dumps(state.claims, indent=2),
            verification_results=vr_text,
            evidence=evidence_text,
        )

        if self.llm and self.llm.is_loaded:
            try:
                review = self.llm.generate_json(
                    prompt=prompt,
                    temperature=0.0,
                    max_new_tokens=512,
                )
                state.critic_review = review
                overall_score = float(review.get("overall_score", 50))
                state.metadata["confidence_score"] = overall_score
            except Exception as e:
                self._log(f"Critic review failed: {e}", "warning")
                state.critic_review = self._fallback_critique(state)
                state.metadata["confidence_score"] = state.critic_review.get("overall_score", 50)
        else:
            state.critic_review = self._fallback_critique(state)
            state.metadata["confidence_score"] = state.critic_review.get("overall_score", 50)

        self._log(f"Critic score: {state.metadata.get('confidence_score', 'N/A')}")
        return state

    def _fallback_critique(self, state: AgentState) -> Dict[str, Any]:
        """Simple heuristic-based critique when LLM is unavailable."""
        hallucination_rate = state.metadata.get("hallucination_rate", 1.0)
        num_claims = len(state.claims)
        num_supported = state.metadata.get("num_supported", 0)
        
        faithfulness = (1.0 - hallucination_rate) * 100 if num_claims > 0 else 50.0
        completeness = min(100, (num_supported / max(1, num_claims)) * 100)
        relevance = 70.0  # Baseline
        citation_quality = 60.0
        logical_consistency = 65.0
        overall = (faithfulness * 0.35 + completeness * 0.25 + relevance * 0.15 +
                   citation_quality * 0.15 + logical_consistency * 0.10)

        return {
            "overall_score": round(overall, 1),
            "faithfulness_score": round(faithfulness, 1),
            "completeness_score": round(completeness, 1),
            "relevance_score": round(relevance, 1),
            "citation_quality": round(citation_quality, 1),
            "logical_consistency": round(logical_consistency, 1),
            "strengths": ["Answer is grounded in retrieved evidence"],
            "weaknesses": ["Limited analysis depth", "Some claims may lack strong support"],
            "suggestions": ["Add more specific citations", "Elaborate on unsupported claims"],
        }


class RevisionAgent(BaseAgent):
    """
    Agent 6: Revision Agent
    
    Revises answers to remove hallucinations and improve accuracy.
    """

    def __init__(self, llm: Optional[LLMWrapper] = None,
                 config: Optional[RevisionConfig] = None,
                 name: str = "RevisionAgent"):
        super().__init__(llm=llm, name=name)
        self.config = config or RevisionConfig()

    def execute(self, state: AgentState) -> AgentState:
        """Revise the answer based on verification results and critique."""
        self._log("Running revision agent")

        # Identify unsupported claims
        unsupported_claims = []
        for vr in state.verification_results:
            if vr["status"] in ("contradicted", "insufficient_evidence"):
                unsupported_claims.append(vr["claim"]["text"])

        if not unsupported_claims:
            state.final_answer = state.answer
            state.metadata["revision_needed"] = False
            self._log("No revision needed - all claims supported")
            return state

        # Format critique
        critique_text = json.dumps(state.critic_review, indent=2) if state.critic_review else "No critique available"

        # Format evidence
        evidence_text = ""
        for chunk in state.retrieved_chunks:
            evidence_text += f"[{chunk.get('chunk_id', 'unknown')}] {chunk.get('text', '')[:500]}\n\n"

        for round_num in range(self.config.max_revision_rounds):
            self._log(f"Revision round {round_num + 1}/{self.config.max_revision_rounds}")

            prompt = REVISION_PROMPT.format(
                answer=state.answer if round_num == 0 else state.final_answer,
                unsupported_claims="\n".join(f"- {c}" for c in unsupported_claims),
                critique=critique_text,
                evidence=evidence_text,
            )

            if self.llm and self.llm.is_loaded:
                try:
                    response = self.llm.generate(
                        prompt=prompt,
                        temperature=self.config.revision_temperature,
                        max_new_tokens=512,
                    )
                    state.final_answer = response.text
                except Exception as e:
                    self._log(f"Revision generation failed: {e}", "warning")
                    state.final_answer = state.answer
            else:
                state.final_answer = self._rule_based_revision(
                    state.answer, unsupported_claims
                )

            state.revision_count += 1

            # Re-extract claims and re-verify if LLM is available
            if self.llm and self.llm.is_loaded and round_num < self.config.max_revision_rounds - 1:
                temp_state = AgentState(
                    question=state.question,
                    retrieved_chunks=state.retrieved_chunks,
                    answer=state.final_answer,
                )
                extractor = ClaimExtractionAgent(llm=self.llm)
                temp_state = extractor.execute(temp_state)
                
                verifier = VerificationAgent(llm=self.llm)
                verifier.config = state.metadata.get("verification_config", None)
                temp_state = verifier.execute(temp_state)

                # Check if improvement was achieved
                new_hr = temp_state.metadata.get("hallucination_rate", 1.0)
                old_hr = state.metadata.get("hallucination_rate", 1.0)

                if new_hr <= old_hr:
                    state.verification_results = temp_state.verification_results
                    state.metadata["hallucination_rate"] = new_hr
                    if new_hr == 0.0:
                        self._log("All claims now supported after revision")
                        break

        state.metadata["revision_needed"] = True
        self._log(f"Revision complete. Total rounds: {state.revision_count}")
        return state

    def _rule_based_revision(self, answer: str, unsupported_claims: List[str]) -> str:
        """Simple rule-based revision when LLM is unavailable."""
        revised = answer
        for claim in unsupported_claims:
            # Remove sentences containing unsupported claims
            sentences = re.split(r'(?<=[.!?])\s+', revised)
            filtered = []
            for s in sentences:
                claim_words = set(claim.lower().split())
                sent_words = set(s.lower().split())
                if len(claim_words & sent_words) / max(len(claim_words), 1) < 0.5:
                    filtered.append(s)
            revised = " ".join(filtered) if filtered else answer[:200] + " (revised for accuracy)"
        return revised
