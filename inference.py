#!/usr/bin/env python3
"""
Mini-DESA Inference

Run retrieve-then-read inference with a trained model.

Usage:
    python inference.py --model ./checkpoints/final --corpus data/corpus.jsonl \
        --question "When was Einstein born?"
    
    # Interactive mode
    python inference.py --model ./checkpoints/final --corpus data/corpus.jsonl --interactive
    
    # Multi-hop inference
    python inference.py --model ./checkpoints/final --corpus data/corpus.jsonl \
        --question "..." --multi_hop --max_hops 2
"""

import argparse
import re
import torch
from typing import Dict, List

from mini_desa import (
    create_retriever,
    load_jsonl,
    load_model,
)


class DESAInference:
    """
    DESA inference with retrieve-then-read.
    
    1. Model generates search query
    2. System retrieves documents
    3. Model generates answer from documents
    """
    
    def __init__(self, model, tokenizer, retriever):
        self.model = model
        self.tokenizer = tokenizer
        self.retriever = retriever
        self.device = next(model.parameters()).device
        
        # MPS has tensor size limits - model should be on CPU
        if str(self.device) == "mps":
            print("Note: Moving model to CPU for inference stability")
            self.model.to("cpu")
            self.device = "cpu"
    
    def query(self, question: str, verbose: bool = True) -> Dict:
        """
        Answer a question using retrieve-then-read.
        
        Args:
            question: User question
            verbose: Print intermediate steps
            
        Returns:
            Dict with answer, search_query, and retrieved_docs
        """
        self.model.eval()
        
        # Step 1: Generate search query
        search_prompt = f"Generate search keywords for: {question}\n<search>"
        inputs = self.tokenizer(search_prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=30,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        
        search_response = self.tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:], 
            skip_special_tokens=True
        )
        
        # Extract query
        match = re.search(r'(.*?)</search>', search_response)
        search_query = match.group(1).strip() if match else question
        
        if verbose:
            print(f"Search: {search_query}")
        
        # Step 2: Retrieve documents
        docs = self.retriever.search(search_query, k=3)
        
        if verbose:
            print(f"Found {len(docs)} docs")
            for d in docs[:2]:
                print(f"  -> {d.get('title', 'Doc')}: {d['text'][:50]}...")
        
        if not docs:
            return {
                "question": question,
                "answer": "No documents found",
                "search_query": search_query,
                "docs": [],
            }
        
        # Step 3: Generate answer from documents
        context = "\n".join([
            f"{d.get('title', 'Document')}: {d['text']}" 
            for d in docs
        ])
        
        answer_prompt = f"Documents:\n{context}\n\nQuestion: {question}\n<answer>"
        inputs = self.tokenizer(
            answer_prompt, 
            return_tensors="pt", 
            truncation=True, 
            max_length=1500
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=50,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        
        answer_response = self.tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:], 
            skip_special_tokens=True
        )
        
        # Extract answer
        match = re.search(r'(.*?)</answer>', answer_response)
        answer = match.group(1).strip() if match else answer_response.split('\n')[0]
        
        if verbose:
            print(f"Answer: {answer}")
        
        return {
            "question": question,
            "answer": answer,
            "search_query": search_query,
            "docs": docs,
        }


class MultiHopDESAInference:
    """
    Multi-hop DESA inference with iterative retrieval.
    
    1. Model generates search query
    2. System retrieves documents
    3. Model decides: search more or stop
    4. Repeat until STOP or max_hops
    5. Model generates answer from all evidence
    """
    
    def __init__(self, model, tokenizer, retriever, max_hops: int = 2, evidence_k: int = 3):
        self.model = model
        self.tokenizer = tokenizer
        self.retriever = retriever
        self.max_hops = max_hops
        self.evidence_k = evidence_k
        self.device = next(model.parameters()).device
        
        if str(self.device) == "mps":
            print("Note: Moving model to CPU for inference stability")
            self.model.to("cpu")
            self.device = "cpu"
    
    def _generate(self, prompt: str, max_tokens: int = 50) -> str:
        """Generate completion."""
        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=2048
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        
        return self.tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True
        )
    
    def query(self, question: str, verbose: bool = True) -> Dict:
        """
        Answer using multi-hop retrieval.
        """
        self.model.eval()
        
        evidence_buffer = []
        trajectory = []
        queries_used = set()
        
        if verbose:
            print(f"Question: {question}")
            print("-" * 40)
        
        for hop in range(self.max_hops):
            if verbose:
                print(f"\n[Hop {hop + 1}/{self.max_hops}]")
            
            # Build prompt (reviewer's design with "Known information")
            if evidence_buffer:
                evidence_text = "\n".join([
                    f"- {d.get('title', 'Doc')}: {d['text'][:200]}"
                    for i, d in enumerate(evidence_buffer[-self.evidence_k*2:])
                ])
                prompt = f"""Question: {question}

Known information:
{evidence_text}

If more search is needed, generate:
<search>keywords</search>
If enough information is present, generate:
<stop/>
"""
            else:
                prompt = f"Question: {question}\n\nGenerate search keywords.\n<search>"
            
            # Generate
            completion = self._generate(prompt, max_tokens=40)
            
            # Check for STOP
            if "<stop" in completion.lower():
                if verbose:
                    print("  Action: STOP")
                trajectory.append(("stop", None))
                break
            
            # Extract query
            match = re.search(r'<search>(.*?)</search>', completion, re.DOTALL)
            if match:
                query = match.group(1).strip()
            else:
                query = completion.split('\n')[0].split('<')[0].strip()
            
            if verbose:
                print(f"  Search: {query}")
            
            # Skip empty/repeated queries
            if not query or len(query) < 2 or query.lower() in queries_used:
                if verbose:
                    print("  (skipping)")
                continue
            queries_used.add(query.lower())
            
            # Retrieve
            docs = self.retriever.search(query, k=self.evidence_k)
            evidence_buffer.extend(docs)
            trajectory.append(("search", {"query": query, "docs": docs}))
            
            if verbose:
                print(f"  Retrieved: {len(docs)} docs")
                for d in docs[:2]:
                    print(f"    -> {d.get('title', 'Doc')}: {d['text'][:40]}...")
        
        # Generate final answer
        if verbose:
            print(f"\n[Answer]")
        
        if evidence_buffer:
            evidence_text = "\n".join([
                f"- {d.get('title', 'Doc')}: {d['text'][:400]}"
                for d in evidence_buffer[:self.evidence_k * self.max_hops]
            ])
            answer_prompt = f"""Evidence:
{evidence_text}

Question: {question}
<answer>"""
        else:
            answer_prompt = f"Question: {question}\n<answer>"
        
        answer_completion = self._generate(answer_prompt, max_tokens=60)
        
        match = re.search(r'(.*?)</answer>', answer_completion)
        answer = match.group(1).strip() if match else answer_completion.split('\n')[0]
        
        if verbose:
            print(f"  {answer}")
        
        return {
            "question": question,
            "answer": answer,
            "trajectory": trajectory,
            "evidence": evidence_buffer,
            "num_hops": len([t for t in trajectory if t[0] == "search"]),
        }


def main():
    parser = argparse.ArgumentParser(description="Mini-DESA Inference")
    parser.add_argument("--model", type=str, required=True, help="Model path")
    parser.add_argument("--corpus", type=str, required=True, help="Corpus JSONL")
    parser.add_argument("--question", type=str, help="Question to answer")
    parser.add_argument("--interactive", action="store_true", help="Interactive mode")
    
    # Multi-hop options
    parser.add_argument("--multi_hop", action="store_true", help="Enable multi-hop inference")
    parser.add_argument("--max_hops", type=int, default=2, help="Maximum hops (default: 2)")
    parser.add_argument("--evidence_k", type=int, default=3, help="Docs per hop (default: 3)")
    
    args = parser.parse_args()
    
    # Load model
    model, tokenizer = load_model(args.model, gradient_checkpointing=False)
    
    # Load corpus and create retriever
    corpus = load_jsonl(args.corpus)
    retriever = create_retriever()
    retriever.index(corpus)
    print(f"Indexed {len(corpus)} documents")
    
    # Create inference engine
    if args.multi_hop:
        print(f"Multi-hop mode: max_hops={args.max_hops}, evidence_k={args.evidence_k}")
        engine = MultiHopDESAInference(
            model, tokenizer, retriever, 
            max_hops=args.max_hops, 
            evidence_k=args.evidence_k
        )
    else:
        engine = DESAInference(model, tokenizer, retriever)
    
    if args.interactive:
        print("\nInteractive mode - type 'quit' to exit")
        print("=" * 50)
        
        while True:
            question = input("\nQuestion: ").strip()
            if question.lower() in ("quit", "exit", "q"):
                break
            if question:
                result = engine.query(question)
                print(f"\n>>> {result['answer']}")
    
    elif args.question:
        print()
        result = engine.query(args.question)
        print(f"\n>>> {result['answer']}")
    
    else:
        # Default test
        print("\nRunning default tests...")
        test_questions = [
            "When was Einstein born?",
            "Who created Python?",
            "What is the speed of light?",
        ]
        
        for q in test_questions:
            print(f"\n{'='*50}")
            print(f"Q: {q}")
            result = engine.query(q)
            print(f">>> {result['answer']}")


if __name__ == "__main__":
    main()
