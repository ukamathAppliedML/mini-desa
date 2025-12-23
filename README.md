# Mini-DESA

**Decoupled Search and Answering for Training LLM Search Agents**

A minimal implementation of reinforcement learning methods for training language models to search and answer questions, combining ideas from two papers:

- **[DESA](https://arxiv.org/abs/2510.04695)** (Wang et al., 2024): Two-stage training with decoupled rewards — recall reward for search, outcome reward for answering
- **[Search-R1](https://arxiv.org/abs/2503.09516)** (Jin et al., 2025): GRPO algorithm, multi-hop iterative search, hop cost penalty, and learned STOP action

---

## Overview

Standard retrieval-augmented generation (RAG) uses frozen language models with external retrievers. This project implements a different paradigm: **training the LLM itself to search effectively** using reinforcement learning with shaped rewards.

**From DESA:** The key insight is *reward decoupling*. When training with only outcome rewards (correct/incorrect answer), the model cannot distinguish whether failures stem from poor search or poor reasoning. By separating training into two stages with distinct reward signals, each skill can be learned independently.

**From Search-R1:** The GRPO (Group Relative Policy Optimization) algorithm provides the RL backbone, while multi-hop search with terminal rewards enables complex reasoning chains. A small hop cost and learned STOP action teach the model to search efficiently.

---

## Method

### Two-Stage Training Pipeline

```
┌─────────────────────────────────────────────────────────────────────┐
│                         DESA Training Pipeline                       │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌─────────────┐         ┌─────────────┐         ┌─────────────┐   │
│  │  SFT Warmup │ ──────▶ │   Stage 1   │ ──────▶ │   Stage 2   │   │
│  │  (Optional) │         │   Recall    │         │   Outcome   │   │
│  └─────────────┘         └─────────────┘         └─────────────┘   │
│                                                                     │
│  Learn action format     Learn to retrieve      Learn to answer    │
│  <search>, <answer>      documents with         correctly from     │
│  <stop/>                 the answer             retrieved context  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

**Stage 1: Recall Reward**

The model learns to generate search queries that retrieve documents containing the answer:

```
R_recall(trajectory) = 1{answer ∈ retrieved_documents}
```

This teaches search behavior—when to search, what queries to generate, how many hops are needed—without requiring correct answer extraction.

**Stage 2: Outcome Reward**

Starting from the Stage 1 checkpoint, the model learns to extract and synthesize answers:

```
R_outcome(trajectory) = 1{normalize(prediction) == normalize(gold_answer)}
```

Search behavior is now established, so learning focuses on reasoning and answer generation.

### Multi-Hop Search

For complex questions requiring multiple retrieval steps:

```
┌──────────────────────────────────────────────────────────────┐
│                    Multi-Hop Trajectory                       │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  Question: "Who directed the film starring the actor born   │
│             in Springfield who played a doctor?"            │
│                                                              │
│  ┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐  │
│  │  Hop 1  │───▶│  Hop 2  │───▶│  Hop 3  │───▶│ Answer  │  │
│  │ "actor  │    │ "films  │    │  <stop/>│    │ Extract │  │
│  │  born   │    │  with   │    │         │    │  from   │  │
│  │ Spring- │    │  [name]"│    │         │    │ evidence│  │
│  │  field" │    │         │    │         │    │         │  │
│  └─────────┘    └─────────┘    └─────────┘    └─────────┘  │
│       │              │              │                       │
│       ▼              ▼              ▼                       │
│  [evidence_1]   [evidence_2]   (sufficient)                │
│                                                              │
│  Reward = recall(union(evidence)) - hop_cost × num_hops    │
│                                                              │
└──────────────────────────────────────────────────────────────┘
```

The model generates `<search>query</search>` to retrieve more documents or `<stop/>` when sufficient evidence is gathered. A small per-hop penalty encourages efficiency.

### REINFORCE on Query Tokens

Standard approaches only train the answer generation. We apply policy gradients directly to search query tokens:

```python
# During rollout: capture log-probabilities of generated query tokens
completion, token_ids, logprobs = generate_with_logprobs(prompt)

# During update: canonical REINFORCE with EMA baseline
advantage = reward - baseline_ema
policy_loss = -advantage * logprobs.sum()
```

This enables the model to learn better search behavior, not just better answering given evidence.

### SFT Warmup

Before RL training, supervised fine-tuning teaches the action format:

```
Input:  Question: When was Einstein born?
Output: <search>Einstein birth date</search>

Input:  [Evidence about Einstein] Question: When was Einstein born?  
Output: <answer>March 14, 1879</answer>
```

This provides a reasonable policy initialization for subsequent RL optimization.

---

## Installation

```bash
git clone https://github.com/ukamathAppliedML/mini-desa.git
cd mini-desa
pip install -e .
```

**Dependencies:**
- Python 3.10+
- PyTorch 2.0+
- transformers, accelerate
- rank_bm25 (for BM25 retrieval)
- sentence-transformers (for dense retrieval, optional)

---

## Quick Start

### Training

```bash
# Two-stage training with multi-hop search
python train.py \
    --model Qwen/Qwen2.5-3B-Instruct \
    --retriever e5 \
    --multi_hop \
    --max_hops 2 \
    --sft \
    --steps 150

# Single-hop training (faster)
python train.py \
    --model Qwen/Qwen2.5-3B-Instruct \
    --retriever bm25 \
    --steps 150
```

### Inference

```bash
python inference.py \
    --model ./checkpoints/final \
    --corpus data/corpus.jsonl \
    --multi_hop \
    --question "When was Einstein born?"
```

### Presets

```bash
python train.py --preset local   # 0.5B model, CPU (testing only)
python train.py --preset colab   # 3B model, T4/L4 GPU  
python train.py --preset cloud   # 7B model, A100 GPU
```

---

## Configuration

### Retriever Options

| Type | Method | Use Case |
|------|--------|----------|
| `bm25` | Sparse lexical matching | Fast, exact keyword matching |
| `e5` | Dense semantic embeddings | Synonym handling, semantic similarity |
| `hybrid` | BM25 + E5 score fusion | Best overall accuracy |

```bash
python train.py --retriever bm25     # Default
python train.py --retriever e5       # Requires sentence-transformers
python train.py --retriever hybrid   # Combined scoring
```

### Training Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--model` | HuggingFace model identifier | `Qwen/Qwen2.5-3B-Instruct` |
| `--retriever` | Retriever type: bm25, e5, hybrid | `bm25` |
| `--corpus` | Path to corpus JSONL file | `data/corpus.jsonl` |
| `--train_data` | Path to training data JSONL | `data/train.jsonl` |
| `--steps` | Training steps per stage | `150` |
| `--lr` | Learning rate | `1e-5` |
| `--sft` | Enable SFT warmup | `False` |
| `--multi_hop` | Enable multi-hop search | `False` |
| `--max_hops` | Maximum retrieval iterations | `2` |
| `--hop_cost` | Per-hop reward penalty | `0.01` |
| `--evidence_k` | Documents retrieved per hop | `3` |

### Programmatic Configuration

```python
from mini_desa import TrainerConfig, GRPOTrainer, create_retriever

config = TrainerConfig(
    steps=150,
    learning_rate=1e-5,
    reward_threshold=0.3,
    
    # Multi-hop settings
    multi_hop=True,
    max_hops=2,
    hop_cost=0.01,
    evidence_k=3,
    
    # REINFORCE settings
    baseline_ema_decay=0.99,
)

retriever = create_retriever("e5")
retriever.index(corpus)

trainer = GRPOTrainer(model, tokenizer, reward_fn, config, retriever)
trainer.train(train_data)
```

---

## Data Format

### Corpus (documents to search)

```jsonl
{"id": "doc_001", "title": "Albert Einstein", "text": "Albert Einstein was born on March 14, 1879 in Ulm, Germany..."}
{"id": "doc_002", "title": "Theory of Relativity", "text": "Einstein published the theory of special relativity in 1905..."}
```

### Training Data (question-answer pairs)

```jsonl
{"question": "When was Einstein born?", "answers": ["March 14, 1879", "1879"]}
{"question": "When was special relativity published?", "answers": ["1905"]}
```

---

## Project Structure

```
mini-desa/
├── train.py                    # Training entry point
├── inference.py                # Inference and evaluation
├── mini_desa/
│   ├── __init__.py
│   ├── trainer.py              # GRPOTrainer with REINFORCE
│   ├── retriever.py            # BM25, E5, Hybrid retrievers
│   ├── rewards.py              # Recall and outcome reward functions
│   └── utils.py                # Model loading, data utilities
├── data/
│   ├── corpus.jsonl            # Example corpus
│   └── train.jsonl             # Example training data
├──notebooks
│   └── mini_desa_multihop_squad.ipynb # Multi-hop 
└── scripts/
    └── train_*.sh              # Training scripts for different environments
```

---

## Implementation Summary

### Components from DESA Paper

| Component | Description | Implementation |
|-----------|-------------|----------------|
| Two-stage training | Separate search and answer learning | Stage 1 (recall) → Stage 2 (outcome) |
| Recall reward | Binary reward for retrieval success | `1 if answer in docs else 0` |
| Outcome reward | Binary reward for correct answer | Normalized exact match |
| Reward decoupling | Different rewards per stage | Configured via `reward_fn` parameter |

### Components from Search-R1 Paper

| Component | Description | Implementation |
|-----------|-------------|----------------|
| GRPO algorithm | Group relative policy optimization | Advantage-weighted policy gradient |
| Multi-hop search | Iterative retrieval with refinement | Inner loop with terminal reward |
| Hop cost penalty | Discourage unnecessary searches | `-0.01 × num_hops` |
| STOP action | Learn when to stop searching | `<stop/>` token generation |

### Additional Enhancements

| Feature | Description |
|---------|-------------|
| SFT warmup | Supervised pre-training on action format |
| EMA baseline | Moving average baseline reduces REINFORCE variance |
| Direct logprob usage | Canonical REINFORCE with stored generation logprobs |
| Dense retrieval (E5) | Semantic matching for better recall |
| Hybrid retrieval | Score fusion of sparse and dense methods |
| Configurable retrievers | Runtime selection of retrieval method |



## Experimental Results

Results on SQuAD-derived QA with Qwen2.5-3B:

| Configuration | Stage 1 Reward | Stage 2 Reward | Held-out Accuracy |
|---------------|----------------|----------------|-------------------|
| BM25, 200 samples | 87.6% | 79.5% | 60.0% |
| E5, 300 samples | 90.3% | 81.2% | 73.3% |

**Observations:**
- Dense retrieval (E5) improves semantic matching significantly
- Training data diversity matters more than model size beyond 3B
- REINFORCE on query tokens enables learning search behavior
- Two-stage training outperforms single-stage by 6-7%

---

## Notebooks

| Notebook | Description | Hardware |
|----------|-------------|----------|
| `mini_desa_multihop_squad.ipynb` | Multi-hop with REINFORCE | A100 GPU (Colab Pro) |

---

## Citation

```bibtex
@article{wang2024desa,
  title={Beyond Outcome Reward: Decoupling Search and Answering for Reasoning},
  author={Wang, Yiding and Wei, Zhepei and Zhu, Xinyu and Meng, Yu},
  journal={arXiv preprint arXiv:2510.04695},
  year={2024}
}

@article{zheng2025searchr1,
  title={Search-R1: Training LLMs to Reason and Leverage Search Engines},
  author={Zheng, Bowen and others},
  journal={arXiv preprint arXiv:2503.09516},
  year={2025}
}
```

---

## License

MIT
