"""
TruthGuard Configuration
"""
from __future__ import annotations
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml

class EmbeddingModel(str, Enum):
    ALL_MINI_LM_L6_V2 = "sentence-transformers/all-MiniLM-L6-v2"
    ALL_MPNET_BASE_V2 = "sentence-transformers/all-mpnet-base-v2"
    E5_SMALL_V2 = "intfloat/e5-small-v2"

class GenerationModel(str, Enum):
    LLAMA_3_8B = "meta-llama/Meta-Llama-3-8B-Instruct"
    QWEN_25_3B = "Qwen/Qwen2.5-3B-Instruct"
    QWEN_25_7B = "Qwen/Qwen2.5-7B-Instruct"
    MISTRAL_7B = "mistralai/Mistral-7B-Instruct-v0.3"

class VectorStore(str, Enum):
    FAISS = "faiss"
    CHROMA = "chroma"

class AgentSystem(str, Enum):
    BASELINE = "baseline"
    VERIFICATION = "verification"
    MULTI_AGENT = "multi_agent"

class ClaimStatus(str, Enum):
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    INSUFFICIENT = "insufficient_evidence"

@dataclass
class RetrievalConfig:
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    vector_store: str = "faiss"
    chunk_size: int = 512
    chunk_overlap: int = 128
    top_k: int = 5
    max_chunk_length: int = 4096

@dataclass
class GenerationConfig:
    model: str = "Qwen/Qwen2.5-3B-Instruct"
    temperature: float = 0.3
    max_new_tokens: int = 512
    top_p: float = 0.95
    do_sample: bool = True
    device_map: str = "auto"
    load_in_4bit: bool = True
    torch_dtype: str = "float16"

@dataclass
class VerificationConfig:
    min_confidence_threshold: float = 0.6
    max_claims_per_answer: int = 10
    claim_extraction_temperature: float = 0.1
    verification_temperature: float = 0.0

@dataclass
class CriticConfig:
    scoring_range: tuple = (0, 100)
    confidence_threshold: float = 70.0

@dataclass
class RevisionConfig:
    max_revision_rounds: int = 2
    revision_temperature: float = 0.2

@dataclass
class FinetuningConfig:
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    learning_rate: float = 2e-4
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    fp16: bool = True
    bf16: bool = False
    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    max_seq_length: int = 2048

@dataclass
class ExperimentConfig:
    datasets: List[str] = field(default_factory=lambda: ["arxiv_sample", "tech_docs"])
    num_questions: int = 50
    systems: List[str] = field(default_factory=lambda: ["baseline", "verification", "multi_agent"])
    metrics: List[str] = field(default_factory=lambda: [
        "faithfulness", "citation_accuracy", "context_precision",
        "context_recall", "answer_correctness", "hallucination_rate"
    ])

@dataclass
class SystemConfig:
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    verification: VerificationConfig = field(default_factory=VerificationConfig)
    critic: CriticConfig = field(default_factory=CriticConfig)
    revision: RevisionConfig = field(default_factory=RevisionConfig)
    finetuning: FinetuningConfig = field(default_factory=FinetuningConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    project_root: str = str(Path(__file__).parent.parent)
    data_dir: str = str(Path(__file__).parent.parent / "data")
    models_dir: str = str(Path(__file__).parent.parent / "models")
    results_dir: str = str(Path(__file__).parent.parent / "results" / "experiments")

    @classmethod
    def from_yaml(cls, path: str) -> "SystemConfig":
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls(
            retrieval=RetrievalConfig(**data.get("retrieval", {})),
            generation=GenerationConfig(**data.get("generation", {})),
            verification=VerificationConfig(**data.get("verification", {})),
            critic=CriticConfig(**data.get("critic", {})),
            revision=RevisionConfig(**data.get("revision", {})),
            finetuning=FinetuningConfig(**data.get("finetuning", {})),
            experiment=ExperimentConfig(**data.get("experiment", {})),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "retrieval": {k: v for k, v in self.retrieval.__dict__.items()},
            "generation": {k: v for k, v in self.generation.__dict__.items()},
            "verification": {k: v for k, v in self.verification.__dict__.items()},
            "critic": {k: v for k, v in self.critic.__dict__.items()},
            "revision": {k: v for k, v in self.revision.__dict__.items()},
            "finetuning": {k: v for k, v in self.finetuning.__dict__.items()},
            "experiment": {k: v for k, v in self.experiment.__dict__.items()},
        }

    def save_yaml(self, path: str) -> None:
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, indent=2)