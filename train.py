#!/usr/bin/env python
"""
TruthGuard LoRA Fine-Tuning Entry Point

Fine-tunes Qwen 2.5 3B (or compatible models) on a scientific QA dataset
for improved hallucination detection.

Usage:
    python train.py \
        --model_name Qwen/Qwen2.5-3B-Instruct \
        --data_path data/training_data.json \
        --output_dir models/truthguard_lora \
        --num_train_epochs 3 \
        --learning_rate 2e-4 \
        --batch_size 4
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from finetuning.train import main

if __name__ == "__main__":
    main()
