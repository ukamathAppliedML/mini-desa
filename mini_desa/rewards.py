"""
Mini-DESA Reward Functions

Implements recall and outcome rewards for DESA training.
"""

import re
from typing import List, Optional
from .retriever import Retriever


class RecallReward:
    """
    Stage 1: Recall Reward
    
    Rewards the model for generating search queries that retrieve
    documents containing the answer.
    """
    
    def __init__(self, retriever: Retriever, format_bonus: float = 0.15):
        self.retriever = retriever
        self.format_bonus = format_bonus
    
    def __call__(self, completion: str, answers: List[str]) -> float:
        """
        Compute recall reward.
        
        Args:
            completion: Model output
            answers: List of acceptable answers
            
        Returns:
            Reward value (0.0 - 1.3)
        """
        reward = 0.0
        
        # Parse completion
        search_match = re.search(r'<search>(.*?)</search>', completion, re.DOTALL)
        answer_match = re.search(r'<answer>(.*?)</answer>', completion, re.DOTALL)
        
        # Format bonus
        if search_match:
            reward += self.format_bonus
        if answer_match:
            reward += self.format_bonus
        
        # Recall reward: did retrieval find relevant content?
        if search_match:
            query = search_match.group(1).strip()
            docs = self.retriever.search(query, k=3)
            
            if docs:
                combined_text = " ".join([d.get("text", "") for d in docs]).lower()
                
                # Check if any answer appears in retrieved docs
                for ans in answers:
                    if ans.lower() in combined_text:
                        reward += 1.0
                        break
                else:
                    # Partial credit for retrieving something
                    reward += 0.3
        
        return reward


class OutcomeReward:
    """
    Stage 2: Outcome Reward
    
    Rewards the model for generating correct answers.
    """
    
    def __init__(self, format_bonus: float = 0.15):
        self.format_bonus = format_bonus
    
    def __call__(self, completion: str, answers: List[str]) -> float:
        """
        Compute outcome reward.
        
        Args:
            completion: Model output
            answers: List of acceptable answers
            
        Returns:
            Reward value (0.0 - 1.3)
        """
        reward = 0.0
        
        # Parse completion
        search_match = re.search(r'<search>(.*?)</search>', completion, re.DOTALL)
        answer_match = re.search(r'<answer>(.*?)</answer>', completion, re.DOTALL)
        
        # Format bonus
        if search_match:
            reward += self.format_bonus
        if answer_match:
            reward += self.format_bonus
        
        # Outcome reward: is the answer correct?
        if answer_match:
            pred = answer_match.group(1).strip().lower()
            
            for ans in answers:
                ans_lower = ans.lower()
                if ans_lower in pred or pred in ans_lower:
                    reward += 1.0
                    break
        
        return reward


def create_reward_fn(
    reward_type: str,
    retriever: Optional[Retriever] = None,
    format_bonus: float = 0.15,
):
    """
    Factory function to create reward functions.
    
    Args:
        reward_type: "recall" or "outcome"
        retriever: BM25 retriever (required for recall)
        format_bonus: Bonus for using correct format
    """
    if reward_type == "recall":
        if retriever is None:
            raise ValueError("Retriever required for recall reward")
        return RecallReward(retriever, format_bonus)
    elif reward_type == "outcome":
        return OutcomeReward(format_bonus)
    else:
        raise ValueError(f"Unknown reward type: {reward_type}")
