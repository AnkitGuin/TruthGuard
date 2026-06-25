"""
TruthGuard Agent Base

Abstract base class for all agents in the multi-agent system.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from agents.llm_wrapper import LLMWrapper

logger = logging.getLogger("truthguard.agents")


@dataclass
class AgentState:
    """State object passed between agents in the LangGraph workflow."""
    question: str = ""
    retrieved_chunks: List[Dict[str, Any]] = field(default_factory=list)
    answer: str = ""
    claims: List[Dict[str, Any]] = field(default_factory=list)
    verification_results: List[Dict[str, Any]] = field(default_factory=list)
    critic_review: Optional[Dict[str, Any]] = None
    final_answer: str = ""
    revision_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseAgent(ABC):
    """Abstract base class for all TruthGuard agents."""

    def __init__(self, llm: Optional[LLMWrapper] = None, name: str = "BaseAgent"):
        """
        Initialize agent.

        Args:
            llm: LLM wrapper instance.
            name: Agent name for logging.
        """
        self.llm = llm
        self.name = name
        self.logger = logging.getLogger(f"truthguard.agents.{name}")

    @abstractmethod
    def execute(self, state: AgentState) -> AgentState:
        """
        Execute the agent's logic.

        Args:
            state: Current agent state.

        Returns:
            Updated agent state.
        """
        pass

    def _log(self, message: str, level: str = "info") -> None:
        """Log agent activity."""
        getattr(self.logger, level)(f"[{self.name}] {message}")
