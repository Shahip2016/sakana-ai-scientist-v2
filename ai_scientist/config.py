"""
Configuration module for AI Scientist.

Centralizes environment variable loading, model definitions, and pricing information.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

@dataclass
class ModelConfig:
    """Configuration for a specific LLM model."""
    name: str
    input_cost_per_m: float  # Cost per million input tokens
    output_cost_per_m: float # Cost per million output tokens
    family: str              # "openai", "anthropic", "bedrock", "gemini", "ollama"
    supports_vision: bool = False
    max_tokens: int = 4096
    
    @property
    def is_reasoning(self) -> bool:
        """Check if this is a reasoning model (o1, o3, etc)."""
        return "o1" in self.name or "o3" in self.name

class Config:
    """Global configuration singleton."""
    
    # Model Definitions & Pricing (USD per 1M tokens)
    MODELS: Dict[str, ModelConfig] = {
        # OpenAI
        "gpt-4o": ModelConfig("gpt-4o", 2.50, 10.00, "openai", True),
        "gpt-4o-2024-05-13": ModelConfig("gpt-4o-2024-05-13", 2.50, 10.00, "openai", True),
        "gpt-4o-2024-08-06": ModelConfig("gpt-4o-2024-08-06", 2.50, 10.00, "openai", True),
        "gpt-4o-mini": ModelConfig("gpt-4o-mini", 0.15, 0.60, "openai", True),
        "o1": ModelConfig("o1", 15.00, 60.00, "openai"),
        "o1-mini": ModelConfig("o1-mini", 3.00, 12.00, "openai"),
        "o3-mini": ModelConfig("o3-mini", 1.10, 4.40, "openai"),
        
        # Anthropic
        "claude-3-5-sonnet-20241022": ModelConfig("claude-3-5-sonnet-20241022", 3.00, 15.00, "anthropic", True),
        "claude-3-opus-20240229": ModelConfig("claude-3-opus-20240229", 15.00, 75.00, "anthropic", True),
        "claude-3-haiku-20240307": ModelConfig("claude-3-haiku-20240307", 0.25, 1.25, "anthropic", True),
        
        # Bedrock
        "bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0": ModelConfig("anthropic.claude-3-5-sonnet-20240620-v1:0", 3.00, 15.00, "bedrock", True),
        
        # Gemini
        "gemini-2.0-flash": ModelConfig("gemini-2.0-flash", 0.075, 0.30, "gemini", True),
        "gemini-1.5-pro": ModelConfig("gemini-1.5-pro", 1.25, 5.00, "gemini", True),
        
        # Ollama (Local - Costs are 0)
        "ollama/llama3": ModelConfig("llama3", 0.0, 0.0, "ollama"),
    }

    @staticmethod
    def get_api_key(family: str) -> Optional[str]:
        """Get API key for a specific model family."""
        if family == "openai":
            return os.environ.get("OPENAI_API_KEY")
        elif family == "anthropic":
            return os.environ.get("ANTHROPIC_API_KEY")
        elif family == "gemini":
            return os.environ.get("GEMINI_API_KEY")
        return None

    @staticmethod
    def get_aws_credentials() -> Dict[str, Optional[str]]:
        """Get AWS credentials for Bedrock."""
        return {
            "aws_access_key_id": os.environ.get("AWS_ACCESS_KEY_ID"),
            "aws_secret_access_key": os.environ.get("AWS_SECRET_ACCESS_KEY"),
            "region_name": os.environ.get("AWS_REGION_NAME", "us-east-1"),
        }

    @classmethod
    def get_model_info(cls, model_name: str) -> Optional[ModelConfig]:
        """Get configuration for a specific model name."""
        # direct match
        if model_name in cls.MODELS:
            return cls.MODELS[model_name]
        
        # prefix match for versioned models
        for name, config in cls.MODELS.items():
            if model_name.startswith(name):
                return config
                
        # Fallback for unknown models - assume OpenAI compatible
        return ModelConfig(model_name, 0, 0, "openai")
