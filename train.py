#!/usr/bin/env python3
"""
Mini-DESA Training Script

Train a search agent using two-stage GRPO:
  Stage 1: Recall reward (learn to retrieve)
  Stage 2: Outcome reward (learn to answer)

Usage:
    # Local CPU/MPS (0.5B with SFT)
    python train.py --preset local
    
    # Colab T4/L4 (3B)
    python train.py --preset colab
    
    # Cloud A100 (7B)
    python train.py --preset cloud
    
    # Multi-hop (requires ≥3B model)
    python train.py --preset colab --multi_hop --max_hops 2
    
    # Custom
    python train.py --model Qwen/Qwen2.5-1.5B-Instruct --steps 200
"""

import argparse
from pathlib import Path

from mini_desa import (
    GRPOTrainer,
    SFTTrainer,
    TrainerConfig,
    create_retriever,
    create_reward_fn,
    load_jsonl,
    load_model,
    make_prompt,
    get_preset_config,
)


def main():
    parser = argparse.ArgumentParser(description="Mini-DESA Training")
    
    # Model
    parser.add_argument("--model", type=str, help="Model name or path")
    parser.add_argument("--preset", type=str, choices=["local", "colab", "cloud"],
                       help="Training preset (overrides other args)")
    
    # Data
    parser.add_argument("--corpus", type=str, default="data/corpus.jsonl",
                       help="Path to corpus JSONL")
    parser.add_argument("--train-data", type=str, default="data/train.jsonl",
                       help="Path to training QA JSONL")
    
    # Training
    parser.add_argument("--steps", type=int, default=150, help="Steps per stage")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--sft", action="store_true", help="Enable SFT warmup")
    parser.add_argument("--stage", type=int, choices=[1, 2], 
                       help="Run single stage only")
    
    # Multi-hop options
    parser.add_argument("--multi_hop", action="store_true", 
                       help="Enable multi-hop agentic training (requires ≥3B model)")
    parser.add_argument("--max_hops", type=int, default=2,
                       help="Maximum search hops (default: 2)")
    parser.add_argument("--hop_cost", type=float, default=0.01,
                       help="Penalty per hop (default: 0.01)")
    parser.add_argument("--evidence_k", type=int, default=3,
                       help="Top-k docs per hop (default: 3)")
    
    # Retriever options
    parser.add_argument("--retriever", type=str, default="bm25",
                       choices=["bm25", "e5", "hybrid", "simple"],
                       help="Retriever type (default: bm25)")
    
    # Output
    parser.add_argument("--output-dir", type=str, default="./checkpoints",
                       help="Output directory")
    
    args = parser.parse_args()
    
    # Apply preset
    if args.preset:
        config = get_preset_config(args.preset)
        args.model = args.model or config["model"]
        args.steps = config["steps"]
        args.lr = config["lr"]
        args.sft = config["sft"]
    
    if not args.model:
        args.model = "Qwen/Qwen2.5-0.5B-Instruct"
    
    print("=" * 60)
    print("Mini-DESA Training")
    print("=" * 60)
    print(f"Model: {args.model}")
    print(f"Steps/stage: {args.steps}")
    print(f"SFT warmup: {args.sft}")
    print(f"Multi-hop: {args.multi_hop}")
    if args.multi_hop:
        print(f"  Max hops: {args.max_hops}")
        print(f"  Hop cost: {args.hop_cost}")
        print(f"  Evidence k: {args.evidence_k}")
    print(f"Retriever: {args.retriever}")
    print(f"Output: {args.output_dir}")
    print()
    
    # Load data
    print("Loading data...")
    corpus = load_jsonl(args.corpus)
    train_data = load_jsonl(args.train_data)
    print(f"  Corpus: {len(corpus)} documents")
    print(f"  Training: {len(train_data)} QA pairs")
    
    # Create retriever
    retriever = create_retriever(args.retriever)
    retriever.index(corpus)
    
    # Load model
    model, tokenizer = load_model(args.model)
    
    # Prompt function
    def prompt_fn(question):
        return make_prompt(question, tokenizer)
    
    # SFT warmup (for small models)
    if args.sft and args.stage != 2:
        print("\n" + "=" * 60)
        print("SFT WARMUP")
        print("=" * 60)
        
        if args.multi_hop:
            # Multi-hop SFT - teach multi-hop format
            import torch
            from tqdm import tqdm
            import random
            
            optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
            model.train()
            device = next(model.parameters()).device
            
            for epoch in range(3):
                random.shuffle(train_data)
                total_loss = 0
                progress = tqdm(train_data, desc=f"SFT Epoch {epoch+1}/3")
                
                for item in progress:
                    question = item["question"]
                    answer = item["answers"][0] if isinstance(item["answers"], list) else item["answers"]
                    query = " ".join([w for w in question.split() if len(w) > 3][:4])
                    
                    # Multi-hop format - prompt ends with <search>
                    prompt = f"Question: {question}\n\nGenerate search keywords.\n<search>"
                    completion = f"{query}</search>"
                    
                    full_text = prompt + completion
                    enc = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=512).to(device)
                    prompt_len = len(tokenizer(prompt, truncation=True, max_length=400)["input_ids"])
                    labels = enc.input_ids.clone()
                    labels[0, :prompt_len] = -100
                    
                    outputs = model(input_ids=enc.input_ids, labels=labels)
                    loss = outputs.loss
                    
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    total_loss += loss.item()
                    progress.set_postfix({"loss": f"{loss.item():.4f}"})
                
                print(f"Epoch {epoch+1} avg loss: {total_loss/len(train_data):.4f}")
            
            # Save
            import os
            os.makedirs(f"{args.output_dir}/sft", exist_ok=True)
            model.save_pretrained(f"{args.output_dir}/sft")
            tokenizer.save_pretrained(f"{args.output_dir}/sft")
            print("Multi-hop SFT complete!")
            
            # Reload
            model, tokenizer = load_model(f"{args.output_dir}/sft")
        else:
            # Single-hop SFT
            sft_trainer = SFTTrainer(model, tokenizer, epochs=3)
            sft_stats = sft_trainer.train(
                train_data=train_data,
                prompt_fn=prompt_fn,
                output_dir=f"{args.output_dir}/sft"
            )
            print(f"SFT complete. Avg loss: {sft_stats['avg_loss']:.4f}")
            
            # Reload from SFT checkpoint for GRPO
            model, tokenizer = load_model(f"{args.output_dir}/sft")
    
    # Create config
    config = TrainerConfig(
        steps=args.steps,
        learning_rate=args.lr,
        multi_hop=args.multi_hop,
        max_hops=args.max_hops,
        hop_cost=args.hop_cost,
        evidence_k=args.evidence_k,
    )
    
    # Stage 1: Recall Reward
    if args.stage is None or args.stage == 1:
        print("\n" + "=" * 60)
        stage_name = "Multi-Hop Recall" if args.multi_hop else "Recall"
        print(f"STAGE 1: {stage_name} Reward")
        print("=" * 60)
        
        recall_reward = create_reward_fn("recall", retriever)
        
        trainer = GRPOTrainer(
            model, tokenizer, recall_reward, config,
            retriever=retriever if args.multi_hop else None
        )
        stats = trainer.train(
            train_data=train_data,
            prompt_fn=prompt_fn,
            output_dir=f"{args.output_dir}/stage1"
        )
        trainer.save(f"{args.output_dir}/stage1")
        
        msg = f"Stage 1 complete. Avg reward: {stats['final_reward']:.3f}"
        if args.multi_hop:
            msg += f", Avg hops: {stats['avg_hops']:.1f}"
        print(msg)
    
    # Stage 2: Outcome Reward
    if args.stage is None or args.stage == 2:
        print("\n" + "=" * 60)
        stage_name = "Multi-Hop Outcome" if args.multi_hop else "Outcome"
        print(f"STAGE 2: {stage_name} Reward")
        print("=" * 60)
        
        # Load stage 1 model if running both stages
        if args.stage is None:
            model, tokenizer = load_model(f"{args.output_dir}/stage1")
        
        outcome_reward = create_reward_fn("outcome")
        config.learning_rate = args.lr / 10  # Lower LR for stage 2
        
        trainer = GRPOTrainer(
            model, tokenizer, outcome_reward, config,
            retriever=retriever if args.multi_hop else None
        )
        stats = trainer.train(
            train_data=train_data,
            prompt_fn=prompt_fn,
            output_dir=f"{args.output_dir}/stage2"
        )
        trainer.save(f"{args.output_dir}/final")
        
        msg = f"Stage 2 complete. Avg reward: {stats['final_reward']:.3f}"
        if args.multi_hop:
            msg += f", Avg hops: {stats['avg_hops']:.1f}"
        print(msg)
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"\nModel saved to: {args.output_dir}/final")
    print(f"\nTest with:")
    print(f"  python inference.py --model {args.output_dir}/final --corpus {args.corpus}")
    if args.multi_hop:
        print(f"  python inference.py --model {args.output_dir}/final --corpus {args.corpus} --multi_hop")


if __name__ == "__main__":
    main()
