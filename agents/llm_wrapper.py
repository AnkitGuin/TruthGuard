"""
TruthGuard LLM Wrapper

Provides a unified interface for interacting with open-source LLMs.
Supports HuggingFace Transformers with PEFT for efficient inference.
"""

from __future__ import annotations

import gc
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from configs.config import GenerationConfig, FinetuningConfig

logger = logging.getLogger("truthguard.llm")


@dataclass
class LLMResponse:
    """Response from the LLM."""
    text: str
    usage: Dict[str, int] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


class LLMWrapper:
    """
    Unified wrapper for open-source language models.
    Handles model loading, tokenization, and generation with resource management.
    """

    def __init__(
        self,
        config: Optional[GenerationConfig] = None,
        finetuning_config: Optional[FinetuningConfig] = None,
        adapter_path: Optional[str] = None,
        max_memory_mb: int = 4096,
    ):
        """
        Initialize LLM wrapper.

        Args:
            config: Generation configuration.
            finetuning_config: Fine-tuning configuration (for LoRA).
            adapter_path: Path to a PEFT adapter checkpoint.
            max_memory_mb: Maximum memory to use for model (MB).
        """
        self.config = config or GenerationConfig()
        self.finetuning_config = finetuning_config or FinetuningConfig()
        self.adapter_path = adapter_path
        self.max_memory_mb = max_memory_mb

        self._model = None
        self._tokenizer = None
        self._pipe = None
        self._loaded = False
        self._adapter_loaded = False

    def load_model(self) -> None:
        """Load the model and tokenizer."""
        if self._loaded:
            return

        model_name = self.config.model
        logger.info(f"Loading model: {model_name}")

        torch_dtype = getattr(torch, self.config.torch_dtype, torch.float16)

        quantization_config = None
        if self.config.load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch_dtype,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
            except ImportError:
                logger.warning("bitsandbytes not installed. Loading without quantization.")
                quantization_config = None

        load_kwargs = {
            "torch_dtype": torch_dtype,
            "device_map": self.config.device_map,
            "trust_remote_code": True,
        }
        if quantization_config is not None:
            load_kwargs["quantization_config"] = quantization_config

        self._model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
        self._tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        self._loaded = True

        if self.adapter_path and os.path.exists(self.adapter_path):
            self._load_adapter()

        logger.info(f"Model loaded successfully: {model_name}")

    def _load_adapter(self) -> None:
        """Load a PEFT adapter."""
        if self._adapter_loaded or not self._loaded:
            return

        try:
            from peft import PeftModel
            self._model = PeftModel.from_pretrained(self._model, self.adapter_path)
            self._adapter_loaded = True
            logger.info(f"PEFT adapter loaded from {self.adapter_path}")
        except ImportError:
            logger.warning("peft not installed. Skipping adapter load.")

    def _ensure_pipeline(self) -> None:
        """Ensure the generation pipeline is ready."""
        if not self._loaded:
            self.load_model()

        if self._pipe is None:
            self._pipe = pipeline(
                "text-generation",
                model=self._model,
                tokenizer=self._tokenizer,
                torch_dtype=getattr(torch, self.config.torch_dtype, torch.float16),
                device_map=self.config.device_map,
            )

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        **kwargs,
    ) -> LLMResponse:
        """
        Generate a response from the model.

        Args:
            prompt: The user prompt.
            system_prompt: Optional system prompt.
            max_new_tokens: Override for max new tokens.
            temperature: Override for temperature.
            top_p: Override for top_p.

        Returns:
            LLMResponse with generated text and metadata.
        """
        self._ensure_pipeline()

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        formatted_prompt = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        gen_kwargs = {
            "max_new_tokens": max_new_tokens or self.config.max_new_tokens,
            "temperature": temperature if temperature is not None else self.config.temperature,
            "top_p": top_p if top_p is not None else self.config.top_p,
            "do_sample": self.config.do_sample if temperature > 0 else False,
            "return_full_text": False,
            "pad_token_id": self._tokenizer.eos_token_id,
        }
        gen_kwargs.update(kwargs)

        try:
            outputs = self._pipe(formatted_prompt, **gen_kwargs)
            generated_text = outputs[0]["generated_text"].strip()
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            generated_text = f"Error generating response: {e}"

        token_count = len(self._tokenizer.encode(formatted_prompt)) + len(
            self._tokenizer.encode(generated_text)
        )

        return LLMResponse(
            text=generated_text,
            usage={"prompt_tokens": token_count, "completion_tokens": len(generated_text.split())},
        )

    def generate_json(
        self,
        prompt: str,
        system_prompt: str = "",
        max_new_tokens: Optional[int] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Generate and parse a JSON response."""
        response = self.generate(
            prompt, system_prompt=system_prompt, max_new_tokens=max_new_tokens, **kwargs
        )
        text = response.text.strip()

        # Clean markdown code blocks if present
        if text.startswith("```"):
            text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text.rsplit("\n", 1)[0]

        import json as _json

        try:
            return _json.loads(text)
        except _json.JSONDecodeError:
            # Try to extract JSON from text
            start = text.find("{")
            end = text.rfind("}") + 1
            if start != -1 and end != 0:
                try:
                    return _json.loads(text[start:end])
                except _json.JSONDecodeError:
                    pass
            return {"error": "Failed to parse JSON", "raw_text": text}

    def unload(self) -> None:
        """Free model memory."""
        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        if self._pipe is not None:
            del self._pipe
            self._pipe = None

        self._loaded = False
        self._adapter_loaded = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("Model unloaded, memory freed")

    @property
    def is_loaded(self) -> bool:
        return self._loaded
