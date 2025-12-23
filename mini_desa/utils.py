"""
Mini-DESA Utilities

Device detection, data loading, and helpers.
"""

import json
import torch
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass


@dataclass
class DeviceConfig:
    """Device configuration."""
    device: str
    dtype: torch.dtype
    device_map: Optional[str] = None


def detect_device() -> DeviceConfig:
    """
    Auto-detect the best available device.
    
    Note: MPS (Apple Silicon) has tensor size limits that cause issues
    during training. We use CPU for MPS machines for stability.
    
    Returns:
        DeviceConfig with device, dtype, and device_map
    """
    if torch.cuda.is_available():
        return DeviceConfig(
            device="cuda",
            dtype=torch.bfloat16,
            device_map="auto"
        )
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        # MPS has tensor size limits (2^32 bytes) that cause crashes
        # Use CPU for stability during training
        print("Note: MPS detected but using CPU for training stability")
        return DeviceConfig(
            device="cpu",
            dtype=torch.float32,
            device_map=None
        )
    else:
        return DeviceConfig(
            device="cpu",
            dtype=torch.float32,
            device_map=None
        )


def load_jsonl(path: str) -> List[Dict]:
    """Load JSONL file."""
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def save_jsonl(data: List[Dict], path: str):
    """Save data to JSONL file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def load_model(
    model_name: str,
    device_config: Optional[DeviceConfig] = None,
    gradient_checkpointing: bool = True,
):
    """
    Load model and tokenizer.
    
    Args:
        model_name: HuggingFace model name or local path
        device_config: Device configuration
        gradient_checkpointing: Enable gradient checkpointing for memory
        
    Returns:
        (model, tokenizer) tuple
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    if device_config is None:
        device_config = detect_device()
    
    print(f"Loading {model_name}...")
    print(f"Device: {device_config.device}, dtype: {device_config.dtype}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    
    model_kwargs = {"torch_dtype": device_config.dtype}
    if device_config.device_map:
        model_kwargs["device_map"] = device_config.device_map
    
    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    
    # Move to device if no device_map
    if not device_config.device_map:
        model = model.to(device_config.device)
    
    # Pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Gradient checkpointing
    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    
    print(f"Loaded {model.num_parameters() / 1e9:.2f}B parameters")
    
    return model, tokenizer


# System prompt for DESA
SYSTEM_PROMPT = """You answer questions by searching a knowledge base.

Format your response as:
<search>search keywords</search>
<answer>your answer</answer>

Example:
Q: When was Einstein born?
<search>Einstein born</search>
<answer>March 14, 1879</answer>

Always use both <search> and <answer> tags."""


def make_prompt(question: str, tokenizer, system_prompt: str = SYSTEM_PROMPT) -> str:
    """
    Create a prompt for the model.
    
    Args:
        question: User question
        tokenizer: HuggingFace tokenizer
        system_prompt: System prompt to use
        
    Returns:
        Formatted prompt string
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Q: {question}"}
    ]
    return tokenizer.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True
    )


def get_preset_config(preset: str) -> Dict:
    """
    Get configuration for training preset.
    
    Args:
        preset: "local", "colab", or "cloud"
        
    Returns:
        Configuration dictionary
    """
    presets = {
        "local": {
            "model": "Qwen/Qwen2.5-0.5B-Instruct",
            "steps": 150,
            "sft": True,
            "lr": 1e-5,
        },
        "colab": {
            "model": "Qwen/Qwen2.5-3B-Instruct",
            "steps": 150,
            "sft": False,
            "lr": 1e-5,
        },
        "cloud": {
            "model": "Qwen/Qwen2.5-7B-Instruct",
            "steps": 200,
            "sft": False,
            "lr": 5e-6,
        },
    }
    
    if preset not in presets:
        raise ValueError(f"Unknown preset: {preset}. Choose from: {list(presets.keys())}")
    
    return presets[preset]
