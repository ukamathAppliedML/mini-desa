"""
Mini-DESA Trainer Module

GRPO (Group Relative Policy Optimization) training for search agents.
Supports both single-hop and multi-hop training via config.multi_hop flag.
"""

import torch
import random
import re
from tqdm import tqdm
from typing import List, Dict, Callable, Optional, Tuple
from dataclasses import dataclass


@dataclass
class TrainerConfig:
    """Training configuration."""
    steps: int = 150
    learning_rate: float = 1e-5
    max_new_tokens: int = 80
    temperature: float = 0.8
    reward_threshold: float = 0.3
    max_prompt_length: int = 512
    max_completion_length: int = 100
    log_interval: int = 30
    save_interval: int = 150
    gradient_clip: float = 1.0
    # Multi-hop options (off by default)
    multi_hop: bool = False
    # REINFORCE options
    baseline_ema_decay: float = 0.99  # EMA decay for moving baseline
    max_hops: int = 2
    hop_cost: float = 0.01
    evidence_k: int = 3


class GRPOTrainer:
    """
    Simple GRPO trainer for DESA.
    
    Works on CPU, MPS, and CUDA without external dependencies.
    Supports both single-hop and multi-hop training via config.multi_hop flag.
    
    Multi-hop follows the reviewer's design: a small inner loop inside the recall
    stage, not a separate trainer class.
    """
    
    def __init__(
        self,
        model,
        tokenizer,
        reward_fn: Callable,
        config: Optional[TrainerConfig] = None,
        retriever=None,  # Required for multi-hop
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.reward_fn = reward_fn
        self.config = config or TrainerConfig()
        self.retriever = retriever
        self.device = next(model.parameters()).device
        
        # Validate multi-hop setup
        if self.config.multi_hop and retriever is None:
            raise ValueError("retriever required for multi_hop=True")
        
        # MPS has tensor size limits - use CPU for generation
        self.use_cpu_for_gen = str(self.device) == "mps"
        if self.use_cpu_for_gen:
            print("Note: Using CPU for generation (MPS tensor size limit)")
    
    def _generate(self, prompt: str, max_tokens: int = None) -> str:
        """Generate completion from prompt."""
        config = self.config
        max_tokens = max_tokens or config.max_new_tokens
        
        if self.use_cpu_for_gen:
            self.model.to("cpu")
            device = "cpu"
        else:
            device = self.device
        
        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=True,
            max_length=config.max_prompt_length
        ).to(device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=config.temperature,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        
        return self.tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True
        )
    
    def _build_hop_prompt(self, question: str, evidence: List[Dict]) -> str:
        """Build prompt for multi-hop search (reviewer's design)."""
        if not evidence:
            return f"Question: {question}\n\nGenerate search keywords.\n<search>"
        
        evidence_text = "\n".join([
            f"- {d.get('title', 'Doc')}: {d['text'][:200]}"
            for d in evidence[-self.config.evidence_k*2:]
        ])
        return f"""Question: {question}

Known information:
{evidence_text}

If more search is needed, generate:
<search>keywords</search>
If enough information is present, generate:
<stop/>
"""
    
    def _generate_with_logprobs(self, prompt: str, max_tokens: int = 40) -> Tuple[str, torch.Tensor, torch.Tensor]:
        """
        Generate completion AND capture token logprobs for policy gradient.
        
        Returns:
            completion: Generated text
            input_ids: Generated token IDs
            logprobs: Log probabilities of generated tokens
        """
        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=True,
            max_length=self.config.max_prompt_length
        )
        
        device = "cpu" if self.use_cpu_for_gen else self.device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        if self.use_cpu_for_gen:
            self.model.to("cpu")
        
        prompt_len = inputs["input_ids"].shape[1]
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=self.config.temperature,
                top_p=0.9,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                output_scores=True,
                return_dict_in_generate=True,
            )
        
        generated_ids = outputs.sequences[0, prompt_len:]
        completion = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        # Compute logprobs from scores
        if outputs.scores:
            logprobs_list = []
            for i, scores in enumerate(outputs.scores):
                probs = torch.softmax(scores[0], dim=-1)
                token_id = generated_ids[i].item()
                logprob = torch.log(probs[token_id] + 1e-10)
                logprobs_list.append(logprob)
            logprobs = torch.stack(logprobs_list) if logprobs_list else torch.tensor([0.0])
        else:
            logprobs = torch.tensor([0.0])
        
        return completion, generated_ids, logprobs
    
    def _run_multihop_trajectory(self, question: str, answers: List[str], collect_grads: bool = True) -> Dict:
        """
        Run multi-hop search trajectory with optional gradient collection.
        
        Following reviewer's design:
        - Inner loop for hops
        - Terminal recall reward on union(evidence)
        - Small negative hop cost
        - REINFORCE on query tokens (when collect_grads=True)
        
        Reviewer fix: Only add to hop_data for VALID queries (not empty/duplicates)
        """
        config = self.config
        evidence = []
        total_hop_penalty = 0.0
        queries_used = set()
        num_hops = 0
        
        # For REINFORCE: track (prompt, generated_ids, logprobs) for each VALID hop
        hop_data = []
        
        for hop in range(config.max_hops):
            prompt = self._build_hop_prompt(question, evidence)
            
            if collect_grads:
                completion, gen_ids, logprobs = self._generate_with_logprobs(prompt, max_tokens=40)
            else:
                completion = self._generate(prompt, max_tokens=40)
                gen_ids, logprobs = None, None
            
            # Check for STOP
            if "<stop" in completion.lower():
                # Include STOP action in hop_data (it's a valid terminal action)
                if collect_grads and logprobs is not None:
                    hop_data.append({
                        "prompt": prompt,
                        "generated_ids": gen_ids,
                        "logprobs": logprobs,
                        "completion": completion,
                        "valid": True,
                    })
                break
            
            # Extract query
            search_match = re.search(r'<search>(.*?)</search>', completion, re.DOTALL)
            if search_match:
                query = search_match.group(1).strip()
            else:
                # Fallback: take first line before any tags
                query = completion.split('\n')[0].split('<')[0].strip()
            
            # Check if query is valid
            is_valid = query and len(query) >= 2 and query.lower() not in queries_used
            
            if not is_valid:
                # Invalid query - don't add to hop_data, apply small penalty
                total_hop_penalty -= config.hop_cost * 0.5  # Smaller penalty for wasted generation
                continue
            
            # Valid query - add to hop_data for REINFORCE
            if collect_grads and logprobs is not None:
                hop_data.append({
                    "prompt": prompt,
                    "generated_ids": gen_ids,
                    "logprobs": logprobs,
                    "completion": completion,
                    "valid": True,
                })
            
            queries_used.add(query.lower())
            docs = self.retriever.search(query, k=config.evidence_k)
            evidence.extend(docs)
            total_hop_penalty -= config.hop_cost
            num_hops += 1
        
        # Compute recall reward on union of evidence
        recall_reward = 0.0
        if evidence:
            combined_text = " ".join([d.get('text', '') for d in evidence]).lower()
            for ans in answers:
                if ans.lower() in combined_text:
                    recall_reward = 1.0
                    break
        
        total_reward = recall_reward + total_hop_penalty
        
        return {
            "evidence": evidence,
            "reward": total_reward,
            "num_hops": num_hops,
            "queries": list(queries_used),
            "hop_data": hop_data,  # Only valid actions for REINFORCE
        }
        
    def train(
        self,
        train_data: List[Dict],
        prompt_fn: Callable = None,
        output_dir: str = "./checkpoints",
    ) -> Dict:
        """
        Train the model using GRPO.
        
        Args:
            train_data: List of {"question": str, "answers": List[str]}
            prompt_fn: Function to create prompt from question (optional for multi-hop)
            output_dir: Where to save checkpoints
            
        Returns:
            Training statistics
        """
        config = self.config
        optimizer = torch.optim.AdamW(
            self.model.parameters(), 
            lr=config.learning_rate,
            betas=(0.9, 0.95)
        )
        
        total_reward = 0
        total_hops = 0
        update_count = 0
        stats = {"rewards": [], "updates": [], "hops": []}
        
        # EMA baseline for REINFORCE (reviewer suggestion: moving baseline reduces variance)
        baseline_ema = config.reward_threshold  # Initialize to threshold
        
        desc = "MultiHop Training" if config.multi_hop else "Training"
        progress = tqdm(range(config.steps), desc=desc)
        
        for step in progress:
            item = random.choice(train_data)
            question = item["question"]
            answers = item.get("answers", [item.get("answer", "")])
            
            self.model.eval()
            
            if config.multi_hop:
                # ===== MULTI-HOP PATH WITH REINFORCE ON QUERIES =====
                result = self._run_multihop_trajectory(question, answers, collect_grads=True)
                reward = result["reward"]
                num_hops = result["num_hops"]
                evidence = result["evidence"]
                hop_data = result.get("hop_data", [])
                
                total_hops += num_hops
                stats["hops"].append(num_hops)
                
                # Update EMA baseline (reviewer suggestion)
                baseline_ema = config.baseline_ema_decay * baseline_ema + (1 - config.baseline_ema_decay) * reward
                
                if reward > config.reward_threshold:
                    if self.use_cpu_for_gen:
                        self.model.to(self.device)
                    
                    self.model.train()
                    optimizer.zero_grad()
                    
                    # Compute advantage using EMA baseline (lower variance than static threshold)
                    advantage = reward - baseline_ema
                    
                    total_loss = torch.tensor(0.0, device=self.device, requires_grad=False)
                    
                    # Part 1: REINFORCE on query tokens using STORED LOGPROBS
                    # (reviewer fix: use stored logprobs directly, not re-encoding)
                    for hop_info in hop_data:
                        logprobs = hop_info.get("logprobs")
                        
                        if logprobs is not None and len(logprobs) > 0:
                            # Canonical REINFORCE: loss = -advantage * sum(logprobs)
                            # logprobs are already log probabilities from generation
                            logprobs = logprobs.to(self.device)
                            policy_loss = -advantage * logprobs.sum()
                            total_loss = total_loss + policy_loss
                    
                    # Part 2: SFT on evidence→answer (learn to answer)
                    if evidence:
                        evidence_text = "\n".join([
                            f"- {d.get('title', 'Doc')}: {d['text'][:300]}"
                            for d in evidence[:config.evidence_k*2]
                        ])
                        train_prompt = f"Evidence:\n{evidence_text}\n\nQuestion: {question}\n<answer>"
                        train_completion = f"{answers[0]}</answer>"
                        
                        full_text = train_prompt + train_completion
                        enc = self.tokenizer(
                            full_text, return_tensors="pt", truncation=True,
                            max_length=config.max_prompt_length + config.max_completion_length
                        ).to(self.device)
                        
                        prompt_len = len(self.tokenizer(
                            train_prompt, truncation=True, 
                            max_length=config.max_prompt_length
                        )["input_ids"])
                        labels = enc.input_ids.clone()
                        labels[0, :prompt_len] = -100
                        
                        outputs = self.model(input_ids=enc.input_ids, labels=labels)
                        answer_loss = outputs.loss * reward
                        total_loss = total_loss + answer_loss
                        
                        del outputs, enc, labels
                    
                    # Backprop combined loss
                    if isinstance(total_loss, torch.Tensor) and (total_loss.requires_grad or total_loss.grad_fn is not None):
                        total_loss.backward()
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), config.gradient_clip)
                        optimizer.step()
                        update_count += 1
                    
                    del total_loss
                    
            else:
                # ===== SINGLE-HOP PATH (original) =====
                # Default prompt_fn if not provided
                if prompt_fn is None:
                    prompt = f"Question: {question}\n\nGenerate a search query.\n<search>"
                else:
                    prompt = prompt_fn(question)
                
                inputs = self.tokenizer(
                    prompt, return_tensors="pt", truncation=True,
                    max_length=config.max_prompt_length
                )
                
                if self.use_cpu_for_gen:
                    self.model.to("cpu")
                    inputs = {k: v.to("cpu") for k, v in inputs.items()}
                else:
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=config.max_new_tokens,
                        do_sample=True,
                        temperature=config.temperature,
                        pad_token_id=self.tokenizer.pad_token_id,
                    )
                
                completion = self.tokenizer.decode(
                    outputs[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True
                )
                
                reward = self.reward_fn(completion, answers)
                
                if reward > config.reward_threshold:
                    if self.use_cpu_for_gen:
                        self.model.to(self.device)
                    
                    self.model.train()
                    
                    full_text = prompt + completion
                    enc = self.tokenizer(
                        full_text, return_tensors="pt", truncation=True,
                        max_length=config.max_prompt_length + config.max_completion_length
                    ).to(self.device)
                    
                    labels = enc.input_ids.clone()
                    prompt_len = len(self.tokenizer(prompt, truncation=True, max_length=config.max_prompt_length)["input_ids"])
                    labels[0, :prompt_len] = -100
                    
                    outputs = self.model(input_ids=enc.input_ids, labels=labels)
                    loss = outputs.loss * reward
                    
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), config.gradient_clip)
                    optimizer.step()
                    
                    update_count += 1
                    del outputs, loss, enc, labels
            
            total_reward += reward
            stats["rewards"].append(reward)
            stats["updates"].append(step)
            
            # Memory cleanup
            if step % 10 == 0:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            
            # Logging
            if (step + 1) % config.log_interval == 0:
                avg_reward = total_reward / (step + 1)
                postfix = {"reward": f"{avg_reward:.3f}", "updates": update_count}
                if config.multi_hop:
                    postfix["hops"] = f"{total_hops/(step+1):.1f}"
                progress.set_postfix(postfix)
        
        # Ensure model on original device
        if self.use_cpu_for_gen:
            self.model.to(self.device)
        
        stats["final_reward"] = total_reward / config.steps
        stats["total_updates"] = update_count
        if config.multi_hop:
            stats["avg_hops"] = total_hops / config.steps
        
        return stats
    
    def save(self, output_dir: str):
        """Save model and tokenizer."""
        import os
        os.makedirs(output_dir, exist_ok=True)
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)


class SFTTrainer:
    """
    Supervised Fine-Tuning trainer for small models.
    
    Teaches the <search>/<answer> format before GRPO.
    """
    
    def __init__(
        self,
        model,
        tokenizer,
        epochs: int = 3,
        learning_rate: float = 2e-5,
        batch_size: int = 2,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.device = next(model.parameters()).device
        
        # MPS has issues - use CPU for SFT
        if str(self.device) == "mps":
            print("Note: Using CPU for SFT (MPS stability)")
            self.model.to("cpu")
            self.device = "cpu"
    
    def train(
        self,
        train_data: List[Dict],
        prompt_fn: Callable,
        output_dir: str = "./checkpoints/sft",
    ) -> Dict:
        """
        Train model to output <search>/<answer> format.
        
        Args:
            train_data: List of {"question": str, "answers": List[str]}
            prompt_fn: Function to create prompt
            output_dir: Where to save model
        """
        # Create SFT examples
        examples = []
        for item in train_data:
            question = item["question"]
            answer = item["answers"][0] if isinstance(item["answers"], list) else item["answers"]
            
            # Create search query from question keywords
            query = " ".join([w for w in question.split() if len(w) > 3][:4])
            
            prompt = prompt_fn(question)
            completion = f"<search>{query}</search>\n<answer>{answer}</answer>"
            
            examples.append({"prompt": prompt, "completion": completion})
        
        # Training
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate)
        self.model.train()
        
        total_loss = 0
        steps = 0
        
        for epoch in range(self.epochs):
            random.shuffle(examples)
            progress = tqdm(examples, desc=f"SFT Epoch {epoch+1}/{self.epochs}")
            
            for ex in progress:
                full_text = ex["prompt"] + ex["completion"]
                enc = self.tokenizer(
                    full_text, 
                    return_tensors="pt", 
                    truncation=True, 
                    max_length=512
                ).to(self.device)
                
                # Mask prompt
                prompt_len = len(self.tokenizer(ex["prompt"], truncation=True, max_length=400)["input_ids"])
                labels = enc.input_ids.clone()
                labels[0, :prompt_len] = -100
                
                outputs = self.model(input_ids=enc.input_ids, labels=labels)
                loss = outputs.loss
                
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                
                total_loss += loss.item()
                steps += 1
                
                progress.set_postfix({"loss": f"{loss.item():.4f}"})
        
        # Save
        import os
        os.makedirs(output_dir, exist_ok=True)
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        
        return {"avg_loss": total_loss / steps}
