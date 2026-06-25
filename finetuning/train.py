"""
TruthGuard LoRA Fine-Tuning Script

Fine-tunes Qwen 2.5 3B (or compatible models) using LoRA/QLoRA
on a scientific QA dataset for improved hallucination detection.

Usage:
    python train.py \
        --model_name Qwen/Qwen2.5-3B-Instruct \
        --data_path data/training_data.json \
        --output_dir models/truthguard_lora \
        --num_train_epochs 3 \
        --learning_rate 2e-4 \
        --batch_size 4 \
        --gradient_accumulation 4
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from datasets import Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)

from configs.config import FinetuningConfig

logger = logging.getLogger("truthguard.finetuning")


# Prompt template for scientific QA fine-tuning
TRAINING_PROMPT_TEMPLATE = """<|system|>
You are TruthGuard, a scientific fact-checking assistant. Your task is to answer questions accurately based on evidence and identify hallucinations.
<|user|>
Question: {question}

Context:
{context}

Please answer the question factually and cite evidence from the context.
<|assistant|>
{answer}
"""


@dataclass
class TrainingDataPoint:
    """A single training example."""
    question: str
    context: str
    answer: str
    claims: Optional[List[str]] = None
    verification_status: Optional[List[str]] = None


def load_training_data(data_path: str) -> List[TrainingDataPoint]:
    """
    Load training data from JSON file.
    
    Expected format:
    [
        {
            "question": "...",
            "context": "...",
            "answer": "...",
            "claims": ["...", "..."],
            "verification_status": ["supported", "contradicted", ...]
        },
        ...
    ]
    
    Args:
        data_path: Path to the JSON training data file.
    
    Returns:
        List of TrainingDataPoint objects.
    """
    with open(data_path, "r") as f:
        raw_data = json.load(f)
    
    data_points = []
    for item in raw_data:
        dp = TrainingDataPoint(
            question=item.get("question", ""),
            context=item.get("context", ""),
            answer=item.get("answer", ""),
            claims=item.get("claims"),
            verification_status=item.get("verification_status"),
        )
        data_points.append(dp)
    
    logger.info(f"Loaded {len(data_points)} training examples from {data_path}")
    return data_points


def prepare_dataset(
    data_points: List[TrainingDataPoint],
    tokenizer: AutoTokenizer,
    max_seq_length: int = 2048,
) -> Dataset:
    """
    Prepare training dataset from data points.
    
    Args:
        data_points: List of training examples.
        tokenizer: The tokenizer to use.
        max_seq_length: Maximum sequence length for tokenization.
    
    Returns:
        HuggingFace Dataset.
    """
    texts = []
    for dp in data_points:
        prompt = TRAINING_PROMPT_TEMPLATE.format(
            question=dp.question,
            context=dp.context[:2000],  # Truncate context if too long
            answer=dp.answer,
        )
        texts.append(prompt)
    
    # Tokenize
    tokenized = tokenizer(
        texts,
        truncation=True,
        max_length=max_seq_length,
        padding="max_length",
        return_tensors=None,
    )
    
    # Create HF dataset
    dataset = Dataset.from_dict(tokenized)
    dataset = dataset.rename_column("input_ids", "labels")
    
    return dataset


def create_qa_dataset_from_papers(
    papers_dir: str,
    output_path: str,
    num_samples: int = 1000,
    chunk_size: int = 512,
) -> str:
    """
    Automatically generate a QA dataset from research papers.
    
    Extracts chunks from papers and creates synthetic QA pairs
    for training.
    
    Args:
        papers_dir: Directory containing paper text files.
        output_path: Where to save the generated dataset.
        num_samples: Number of QA pairs to generate.
        chunk_size: Size of text chunks.
    
    Returns:
        Path to the generated dataset file.
    """
    from pypdf import PdfReader
    
    all_chunks = []
    
    # Load papers
    for root, dirs, files in os.walk(papers_dir):
        for file in files:
            if file.endswith(".pdf"):
                filepath = os.path.join(root, file)
                try:
                    reader = PdfReader(filepath)
                    for page in reader.pages:
                        text = page.extract_text()
                        if text:
                            # Split into chunks
                            for i in range(0, len(text), chunk_size):
                                chunk = text[i:i + chunk_size].strip()
                                if len(chunk) > 100:
                                    all_chunks.append(chunk)
                except Exception as e:
                    logger.warning(f"Failed to load {filepath}: {e}")
    
    logger.info(f"Extracted {len(all_chunks)} chunks from papers")
    
    # Generate QA pairs (simplified - in production, use LLM-based generation)
    dataset = []
    for i, chunk in enumerate(all_chunks[:num_samples]):
        # Create simple QA pairs from chunk content
        sentences = chunk.split(". ")
        if len(sentences) < 2:
            continue
        
        # Use the first sentence as basis for question
        first_sentence = sentences[0].strip()
        if len(first_sentence) < 20:
            continue
        
        # Generate a question-answer pair
        question = f"What is stated about the following topic: {first_sentence[:80]}?"
        answer = f"Based on the evidence: {' '.join(sentences[:3])}"
        
        dataset.append({
            "question": question,
            "context": chunk,
            "answer": answer,
            "claims": [s.strip() + "." for s in sentences[:3] if len(s.strip()) > 10],
            "verification_status": ["supported"] * min(3, len(sentences)),
        })
    
    # Save dataset
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(dataset, f, indent=2)
    
    logger.info(f"Generated {len(dataset)} QA pairs, saved to {output_path}")
    return output_path


def load_model_and_tokenizer(
    model_name: str,
    finetuning_config: Optional[FinetuningConfig] = None,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Load the base model and tokenizer with quantization.
    
    Args:
        model_name: HuggingFace model name.
        finetuning_config: Fine-tuning configuration.
    
    Returns:
        Tuple of (model, tokenizer).
    """
    config = finetuning_config or FinetuningConfig()
    
    logger.info(f"Loading model: {model_name}")
    
    torch_dtype = torch.float16 if config.fp16 else torch.bfloat16 if config.bf16 else torch.float32
    
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch_dtype,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True,
    )
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model.config.use_cache = False
    model.config.pretraining_tp = 1
    
    return model, tokenizer


def apply_lora(
    model: AutoModelForCausalLM,
    finetuning_config: Optional[FinetuningConfig] = None,
) -> AutoModelForCausalLM:
    """
    Apply LoRA adapters to the model.
    
    Args:
        model: The base model.
        finetuning_config: Fine-tuning configuration.
    
    Returns:
        Model with LoRA adapters applied.
    """
    config = finetuning_config or FinetuningConfig()
    
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    
    # Prepare model for k-bit training
    model = prepare_model_for_kbit_training(model)
    
    # LoRA configuration
    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    return model


def train_model(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    train_dataset: Dataset,
    eval_dataset: Optional[Dataset] = None,
    output_dir: str = "models/truthguard_lora",
    finetuning_config: Optional[FinetuningConfig] = None,
) -> Trainer:
    """
    Train the model with LoRA adapters.
    
    Args:
        model: The model to train.
        tokenizer: The tokenizer.
        train_dataset: Training dataset.
        eval_dataset: Optional evaluation dataset.
        output_dir: Where to save the model.
        finetuning_config: Fine-tuning configuration.
    
    Returns:
        Trained Trainer object.
    """
    config = finetuning_config or FinetuningConfig()
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        fp16=config.fp16,
        bf16=config.bf16,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        eval_steps=config.eval_steps if eval_dataset else None,
        evaluation_strategy="steps" if eval_dataset else "no",
        save_strategy="steps",
        save_total_limit=3,
        load_best_model_at_end=True if eval_dataset else False,
        report_to="none",
        remove_unused_columns=True,
        gradient_checkpointing=True,
    )
    
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )
    
    logger.info("Starting training...")
    train_result = trainer.train()
    logger.info(f"Training complete. Loss: {train_result.training_loss:.4f}")
    
    # Save the final model
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info(f"Model saved to {output_dir}")
    
    return trainer


def compare_models(
    base_model_name: str,
    adapter_path: str,
    test_prompts: List[str],
    max_new_tokens: int = 256,
) -> Dict[str, List[str]]:
    """
    Compare base model vs fine-tuned model on test prompts.
    
    Args:
        base_model_name: The base model name.
        adapter_path: Path to the LoRA adapter.
        test_prompts: List of test prompts.
        max_new_tokens: Maximum tokens to generate.
    
    Returns:
        Dictionary with 'base' and 'finetuned' response lists.
    """
    from transformers import pipeline
    from peft import PeftModel
    
    results = {"base": [], "finetuned": []}
    
    torch_dtype = torch.float16
    
    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch_dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load fine-tuned model
    ft_model = PeftModel.from_pretrained(base_model, adapter_path)
    
    base_pipe = pipeline(
        "text-generation",
        model=base_model,
        tokenizer=tokenizer,
        torch_dtype=torch_dtype,
        device_map="auto",
    )
    
    ft_pipe = pipeline(
        "text-generation",
        model=ft_model,
        tokenizer=tokenizer,
        torch_dtype=torch_dtype,
        device_map="auto",
    )
    
    for prompt in tqdm(test_prompts, desc="Comparing models"):
        messages = [{"role": "user", "content": prompt}]
        text_input = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        
        # Base model
        base_output = base_pipe(
            text_input,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_full_text=False,
        )
        results["base"].append(base_output[0]["generated_text"].strip())
        
        # Fine-tuned model
        ft_output = ft_pipe(
            text_input,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_full_text=False,
        )
        results["finetuned"].append(ft_output[0]["generated_text"].strip())
    
    return results


def main():
    """Main training entry point."""
    parser = argparse.ArgumentParser(description="Train TruthGuard LoRA model")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-3B-Instruct",
                        help="Base model name")
    parser.add_argument("--data_path", type=str, default="data/training_data.json",
                        help="Path to training data JSON")
    parser.add_argument("--output_dir", type=str, default="models/truthguard_lora",
                        help="Output directory for fine-tuned model")
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation", type=int, default=4)
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--generate_data", action="store_true",
                        help="Generate training data from papers")
    parser.add_argument("--papers_dir", type=str, default="data/papers",
                        help="Directory of papers for data generation")
    
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    # Optionally generate training data
    if args.generate_data:
        create_qa_dataset_from_papers(
            papers_dir=args.papers_dir,
            output_path=args.data_path,
        )
    
    # Load data
    if not os.path.exists(args.data_path):
        logger.error(f"Training data not found at {args.data_path}")
        logger.error("Run with --generate_data first or provide a valid data path")
        sys.exit(1)
    
    data_points = load_training_data(args.data_path)
    
    # Load model and tokenizer
    config = FinetuningConfig(
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        max_seq_length=args.max_seq_length,
    )
    
    model, tokenizer = load_model_and_tokenizer(args.model_name, config)
    
    # Apply LoRA
    model = apply_lora(model, config)
    
    # Prepare dataset
    train_dataset = prepare_dataset(data_points, tokenizer, config.max_seq_length)
    
    # Split train/eval
    split = train_dataset.train_test_split(test_size=0.1)
    train_ds = split["train"]
    eval_ds = split["test"]
    
    # Train
    trainer = train_model(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        output_dir=args.output_dir,
        finetuning_config=config,
    )
    
    logger.info(f"Training complete. Model saved to {args.output_dir}")
    logger.info(f"Final eval loss: {trainer.evaluate().get('eval_loss', 'N/A')}")


if __name__ == "__main__":
    main()
