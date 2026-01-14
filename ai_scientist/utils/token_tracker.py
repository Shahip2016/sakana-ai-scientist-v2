"""
Token Tracker - Track token usage across LLM calls for cost estimation.

This module provides a singleton TokenTracker that records all API calls
and their token usage for monitoring and cost analysis.
"""

import json
import threading
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Dict, List, Optional, Any
from functools import wraps


@dataclass
class TokenUsage:
    """Record of token usage for a single API call."""
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    call_type: str = "chat"
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Interaction:
    """Record of a complete LLM interaction."""
    model: str
    messages: List[Dict[str, str]]
    response: str
    token_usage: TokenUsage
    duration_seconds: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


class TokenTracker:
    """
    Singleton class to track token usage across all LLM calls.
    
    Thread-safe implementation for parallel agent execution.
    """
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        self._usage_records: List[TokenUsage] = []
        self._interactions: List[Interaction] = []
        self._usage_lock = threading.Lock()
        self._model_costs = {
            # OpenAI pricing (per 1M tokens)
            "gpt-4o": {"input": 2.50, "output": 10.00},
            "gpt-4o-2024-05-13": {"input": 2.50, "output": 10.00},
            "gpt-4o-2024-08-06": {"input": 2.50, "output": 10.00},
            "gpt-4o-2024-11-20": {"input": 2.50, "output": 10.00},
            "gpt-4o-mini": {"input": 0.15, "output": 0.60},
            "gpt-4o-mini-2024-07-18": {"input": 0.15, "output": 0.60},
            "gpt-4.1": {"input": 2.00, "output": 8.00},
            "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
            "o1": {"input": 15.00, "output": 60.00},
            "o1-2024-12-17": {"input": 15.00, "output": 60.00},
            "o1-preview": {"input": 15.00, "output": 60.00},
            "o1-preview-2024-09-12": {"input": 15.00, "output": 60.00},
            "o1-mini": {"input": 3.00, "output": 12.00},
            "o1-mini-2024-09-12": {"input": 3.00, "output": 12.00},
            "o3-mini": {"input": 1.10, "output": 4.40},
            "o3-mini-2025-01-31": {"input": 1.10, "output": 4.40},
            # Anthropic Claude (via Bedrock)
            "claude-3-5-sonnet": {"input": 3.00, "output": 15.00},
            "anthropic.claude-3-5-sonnet-20241022-v2:0": {"input": 3.00, "output": 15.00},
            "claude-3-opus": {"input": 15.00, "output": 75.00},
            "claude-3-haiku": {"input": 0.25, "output": 1.25},
            # Gemini
            "gemini-2.0-flash": {"input": 0.075, "output": 0.30},
            "gemini-2.5-pro": {"input": 1.25, "output": 5.00},
        }
        self._initialized = True
    
    def record_usage(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        call_type: str = "chat",
        metadata: Optional[Dict[str, Any]] = None
    ) -> TokenUsage:
        """Record token usage for an API call."""
        usage = TokenUsage(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            call_type=call_type,
            metadata=metadata or {}
        )
        
        with self._usage_lock:
            self._usage_records.append(usage)
        
        return usage
    
    def record_interaction(
        self,
        model: str,
        messages: List[Dict[str, str]],
        response: str,
        token_usage: TokenUsage,
        duration_seconds: float = 0.0,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Interaction:
        """Record a complete LLM interaction."""
        interaction = Interaction(
            model=model,
            messages=messages,
            response=response,
            token_usage=token_usage,
            duration_seconds=duration_seconds,
            metadata=metadata or {}
        )
        
        with self._usage_lock:
            self._interactions.append(interaction)
        
        return interaction
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of token usage by model."""
        with self._usage_lock:
            summary = {
                "total_calls": len(self._usage_records),
                "total_prompt_tokens": 0,
                "total_completion_tokens": 0,
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
                "by_model": {}
            }
            
            for usage in self._usage_records:
                summary["total_prompt_tokens"] += usage.prompt_tokens
                summary["total_completion_tokens"] += usage.completion_tokens
                summary["total_tokens"] += usage.total_tokens
                
                # Get model base name for cost lookup
                model_key = self._get_model_key(usage.model)
                
                if usage.model not in summary["by_model"]:
                    summary["by_model"][usage.model] = {
                        "calls": 0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "estimated_cost_usd": 0.0
                    }
                
                model_summary = summary["by_model"][usage.model]
                model_summary["calls"] += 1
                model_summary["prompt_tokens"] += usage.prompt_tokens
                model_summary["completion_tokens"] += usage.completion_tokens
                model_summary["total_tokens"] += usage.total_tokens
                
                # Calculate cost
                if model_key in self._model_costs:
                    costs = self._model_costs[model_key]
                    cost = (
                        (usage.prompt_tokens / 1_000_000) * costs["input"] +
                        (usage.completion_tokens / 1_000_000) * costs["output"]
                    )
                    model_summary["estimated_cost_usd"] += cost
                    summary["estimated_cost_usd"] += cost
            
            return summary
    
    def get_interactions(self) -> List[Dict[str, Any]]:
        """Get all recorded interactions."""
        with self._usage_lock:
            return [
                {
                    "model": i.model,
                    "messages": i.messages,
                    "response": i.response[:500] + "..." if len(i.response) > 500 else i.response,
                    "token_usage": asdict(i.token_usage),
                    "duration_seconds": i.duration_seconds,
                    "metadata": i.metadata
                }
                for i in self._interactions
            ]
    
    def _get_model_key(self, model: str) -> str:
        """Get the base model key for cost lookup."""
        # Handle Bedrock models
        if "anthropic" in model.lower():
            if "sonnet" in model.lower():
                return "claude-3-5-sonnet"
            elif "opus" in model.lower():
                return "claude-3-opus"
            elif "haiku" in model.lower():
                return "claude-3-haiku"
        
        # Handle versioned OpenAI models
        for base_model in self._model_costs:
            if model.startswith(base_model):
                return base_model
        
        return model
    
    def reset(self):
        """Reset all tracking data."""
        with self._usage_lock:
            self._usage_records.clear()
            self._interactions.clear()
    
    def save_to_file(self, filepath: str):
        """Save tracking data to a JSON file."""
        data = {
            "summary": self.get_summary(),
            "interactions": self.get_interactions()
        }
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)


# Global singleton instance
token_tracker = TokenTracker()


def track_token_usage(func):
    """
    Decorator to automatically track token usage from LLM API responses.
    
    The decorated function should return a tuple of (response, usage_info)
    where usage_info is a dict with 'prompt_tokens' and 'completion_tokens'.
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        import time
        start_time = time.time()
        
        result = func(*args, **kwargs)
        
        duration = time.time() - start_time
        
        # Extract usage info if available
        if isinstance(result, tuple) and len(result) >= 2:
            response, usage_info = result[0], result[1]
            if isinstance(usage_info, dict) and "prompt_tokens" in usage_info:
                model = kwargs.get("model", args[0] if args else "unknown")
                token_tracker.record_usage(
                    model=model,
                    prompt_tokens=usage_info.get("prompt_tokens", 0),
                    completion_tokens=usage_info.get("completion_tokens", 0),
                    metadata={"duration_seconds": duration}
                )
        
        return result
    
    return wrapper
