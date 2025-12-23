"""
Mini-DESA: Minimal Implementation of Decoupled Search and Answering

A lightweight implementation of DESA (https://arxiv.org/abs/2510.04695)
for training LLMs to search and answer questions.
"""

from .trainer import GRPOTrainer, SFTTrainer, TrainerConfig
from .rewards import RecallReward, OutcomeReward, create_reward_fn
from .retriever import Retriever, SimpleRetriever, create_retriever
from .utils import (
    detect_device,
    load_jsonl,
    save_jsonl,
    load_model,
    make_prompt,
    get_preset_config,
    SYSTEM_PROMPT,
)

__version__ = "0.1.0"
__all__ = [
    "GRPOTrainer",
    "SFTTrainer",
    "TrainerConfig",
    "RecallReward",
    "OutcomeReward",
    "create_reward_fn",
    "Retriever",
    "SimpleRetriever",
    "create_retriever",
    "detect_device",
    "load_jsonl",
    "save_jsonl",
    "load_model",
    "make_prompt",
    "get_preset_config",
    "SYSTEM_PROMPT",
]
