"""
LLM Client - Multi-provider LLM abstraction layer.

Supports:
- OpenAI (GPT-4o, o1, o3-mini, etc.)
- Anthropic Claude via AWS Bedrock
- Google Gemini
- Local models via Ollama
"""

import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import backoff
import openai

from ai_scientist.utils.token_tracker import token_tracker

MAX_NUM_TOKENS = 4096

AVAILABLE_LLMS = [
    # OpenAI models
    "gpt-4o-mini",
    "gpt-4o-mini-2024-07-18",
    "gpt-4o",
    "gpt-4o-2024-05-13",
    "gpt-4o-2024-08-06",
    "gpt-4o-2024-11-20",
    "gpt-4.1",
    "gpt-4.1-2025-04-14",
    "gpt-4.1-mini",
    "gpt-4.1-mini-2025-04-14",
    "o1",
    "o1-2024-12-17",
    "o1-preview",
    "o1-preview-2024-09-12",
    "o1-mini",
    "o1-mini-2024-09-12",
    "o3-mini",
    "o3-mini-2025-01-31",
    # Claude models
    "claude-3-5-sonnet-20240620",
    "claude-3-5-sonnet-20241022",
    # Anthropic Claude models via Amazon Bedrock
    "bedrock/anthropic.claude-3-sonnet-20240229-v1:0",
    "bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0",
    "bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0",
    "bedrock/anthropic.claude-3-haiku-20240307-v1:0",
    "bedrock/anthropic.claude-3-opus-20240229-v1:0",
    # Direct Anthropic API
    "anthropic.claude-3-5-sonnet-20241022-v2:0",
    # Google Gemini models
    "gemini-2.0-flash",
    "gemini-2.5-flash-preview-04-17",
    "gemini-2.5-pro-preview-03-25",
    # Local models via Ollama
    "ollama/qwen3:8b",
    "ollama/qwen3:32b",
    "ollama/deepseek-r1:8b",
    "ollama/deepseek-r1:32b",
    "ollama/deepseek-r1:70b",
]


def get_model_family(model: str) -> str:
    """Determine the model family for API routing."""
    model_lower = model.lower()
    
    if model_lower.startswith("bedrock/"):
        return "bedrock"
    elif model_lower.startswith("ollama/"):
        return "ollama"
    elif "anthropic" in model_lower or "claude" in model_lower:
        return "anthropic"
    elif model_lower.startswith("gemini"):
        return "gemini"
    else:
        return "openai"


def create_client(model: str) -> Tuple[Any, str]:
    """
    Create an LLM client for the specified model.
    
    Returns:
        Tuple of (client, model_name) where client is the API client
        and model_name is the model identifier to use with that client.
    """
    family = get_model_family(model)
    
    if family == "openai":
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set")
        client = openai.OpenAI(api_key=api_key)
        return client, model
    
    elif family == "bedrock":
        # Use Anthropic's Bedrock integration
        try:
            import anthropic
        except ImportError:
            raise ImportError("Please install anthropic[bedrock]: pip install anthropic[bedrock]")
        
        # Extract model ID from bedrock/ prefix
        model_id = model.replace("bedrock/", "")
        
        client = anthropic.AnthropicBedrock(
            aws_access_key=os.environ.get("AWS_ACCESS_KEY_ID"),
            aws_secret_key=os.environ.get("AWS_SECRET_ACCESS_KEY"),
            aws_region=os.environ.get("AWS_REGION_NAME", "us-east-1"),
        )
        return client, model_id
    
    elif family == "anthropic":
        try:
            import anthropic
        except ImportError:
            raise ImportError("Please install anthropic: pip install anthropic")
        
        # Check if we should use Bedrock
        if os.environ.get("AWS_ACCESS_KEY_ID"):
            client = anthropic.AnthropicBedrock(
                aws_access_key=os.environ.get("AWS_ACCESS_KEY_ID"),
                aws_secret_key=os.environ.get("AWS_SECRET_ACCESS_KEY"),
                aws_region=os.environ.get("AWS_REGION_NAME", "us-east-1"),
            )
        else:
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError("ANTHROPIC_API_KEY or AWS credentials not set")
            client = anthropic.Anthropic(api_key=api_key)
        return client, model
    
    elif family == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable not set")
        # Use OpenAI-compatible endpoint for Gemini
        client = openai.OpenAI(
            api_key=api_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
        )
        return client, model
    
    elif family == "ollama":
        # Use OpenAI-compatible endpoint for Ollama
        model_name = model.replace("ollama/", "")
        client = openai.OpenAI(
            api_key="ollama",  # Ollama doesn't require a real API key
            base_url="http://localhost:11434/v1/"
        )
        return client, model_name
    
    else:
        raise ValueError(f"Unknown model family for model: {model}")


@backoff.on_exception(
    backoff.expo,
    (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError),
    max_tries=5,
    max_time=120
)
def get_response_from_llm(
    messages: List[Dict[str, str]],
    model: str,
    client: Any = None,
    system_message: Optional[str] = None,
    temperature: float = 1.0,
    max_tokens: int = MAX_NUM_TOKENS,
    json_mode: bool = False,
    function_spec: Optional[Dict[str, Any]] = None,
    seed: Optional[int] = None,
) -> Tuple[str, Dict[str, int]]:
    """
    Get a response from an LLM.
    
    Args:
        messages: List of message dicts with 'role' and 'content'
        model: Model identifier
        client: Optional pre-created client
        system_message: Optional system message to prepend
        temperature: Sampling temperature
        max_tokens: Maximum tokens in response
        json_mode: Whether to request JSON output
        function_spec: Optional function calling specification
        seed: Optional random seed for reproducibility
    
    Returns:
        Tuple of (response_text, usage_dict)
    """
    start_time = time.time()
    
    if client is None:
        client, model = create_client(model)
    
    family = get_model_family(model)
    
    # Build message list
    full_messages = []
    if system_message:
        full_messages.append({"role": "system", "content": system_message})
    full_messages.extend(messages)
    
    # Handle o1/o3 models (no system message, no temperature)
    is_reasoning_model = any(x in model.lower() for x in ["o1", "o3"])
    
    if is_reasoning_model:
        # o1/o3 models don't support system messages - prepend to first user message
        if system_message and full_messages:
            for i, msg in enumerate(full_messages):
                if msg["role"] == "user":
                    full_messages[i]["content"] = f"{system_message}\n\n{msg['content']}"
                    break
            # Remove system messages
            full_messages = [m for m in full_messages if m["role"] != "system"]
        temperature = 1.0  # o1/o3 models require temperature=1
    
    try:
        if family in ["openai", "gemini", "ollama"]:
            response = _query_openai_compatible(
                client=client,
                model=model,
                messages=full_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
                function_spec=function_spec,
                seed=seed,
                is_reasoning_model=is_reasoning_model,
            )
        elif family in ["anthropic", "bedrock"]:
            response = _query_anthropic(
                client=client,
                model=model,
                messages=full_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
            )
        else:
            raise ValueError(f"Unsupported model family: {family}")
        
        # Extract response text and usage
        response_text, usage = response
        
        # Track token usage
        duration = time.time() - start_time
        token_tracker.record_usage(
            model=model,
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            metadata={"duration_seconds": duration}
        )
        
        return response_text, usage
    
    except Exception as e:
        print(f"Error querying LLM: {e}")
        raise


def _query_openai_compatible(
    client: Any,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    max_tokens: int,
    json_mode: bool = False,
    function_spec: Optional[Dict[str, Any]] = None,
    seed: Optional[int] = None,
    is_reasoning_model: bool = False,
) -> Tuple[str, Dict[str, int]]:
    """Query OpenAI-compatible APIs."""
    
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
    }
    
    # o1/o3 models have specific constraints
    if not is_reasoning_model:
        kwargs["temperature"] = temperature
    
    if json_mode and not is_reasoning_model:
        kwargs["response_format"] = {"type": "json_object"}
    
    if function_spec and not is_reasoning_model:
        kwargs["tools"] = [{
            "type": "function",
            "function": function_spec
        }]
        kwargs["tool_choice"] = {"type": "function", "function": {"name": function_spec["name"]}}
    
    if seed is not None:
        kwargs["seed"] = seed
    
    response = client.chat.completions.create(**kwargs)
    
    # Extract content
    choice = response.choices[0]
    if function_spec and choice.message.tool_calls:
        response_text = choice.message.tool_calls[0].function.arguments
    else:
        response_text = choice.message.content or ""
    
    # Extract usage
    usage = {
        "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
        "completion_tokens": response.usage.completion_tokens if response.usage else 0,
    }
    
    return response_text, usage


def _query_anthropic(
    client: Any,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    max_tokens: int,
    json_mode: bool = False,
) -> Tuple[str, Dict[str, int]]:
    """Query Anthropic Claude APIs."""
    
    # Extract system message
    system_message = None
    anthropic_messages = []
    
    for msg in messages:
        if msg["role"] == "system":
            system_message = msg["content"]
        else:
            anthropic_messages.append({
                "role": msg["role"],
                "content": msg["content"]
            })
    
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": anthropic_messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    
    if system_message:
        kwargs["system"] = system_message
    
    response = client.messages.create(**kwargs)
    
    # Extract content
    response_text = ""
    for block in response.content:
        if hasattr(block, "text"):
            response_text += block.text
    
    # Extract usage
    usage = {
        "prompt_tokens": response.usage.input_tokens if response.usage else 0,
        "completion_tokens": response.usage.output_tokens if response.usage else 0,
    }
    
    return response_text, usage


def get_batch_responses_from_llm(
    messages: List[Dict[str, str]],
    model: str,
    client: Any = None,
    system_message: Optional[str] = None,
    temperature: float = 1.0,
    max_tokens: int = MAX_NUM_TOKENS,
    n: int = 1,
) -> List[Tuple[str, Dict[str, int]]]:
    """
    Get N responses from a single message, used for ensembling.
    
    Args:
        messages: List of message dicts
        model: Model identifier
        client: Optional pre-created client
        system_message: Optional system message
        temperature: Sampling temperature
        max_tokens: Maximum tokens in response
        n: Number of responses to generate
    
    Returns:
        List of (response_text, usage_dict) tuples
    """
    results = []
    
    for _ in range(n):
        response, usage = get_response_from_llm(
            messages=messages,
            model=model,
            client=client,
            system_message=system_message,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        results.append((response, usage))
    
    return results


def extract_json_from_response(response: str) -> Optional[Dict[str, Any]]:
    """
    Extract JSON from an LLM response.
    
    Handles:
    - Raw JSON
    - JSON in markdown code blocks
    - JSON mixed with other text
    """
    # Try to parse directly
    try:
        return json.loads(response)
    except json.JSONDecodeError:
        pass
    
    # Try to extract from markdown code blocks
    json_patterns = [
        r"```json\s*([\s\S]*?)\s*```",
        r"```\s*([\s\S]*?)\s*```",
        r"\{[\s\S]*\}",
    ]
    
    for pattern in json_patterns:
        matches = re.findall(pattern, response)
        for match in matches:
            try:
                # Clean up the match
                cleaned = match.strip()
                if not cleaned.startswith("{"):
                    # Find the first { and last }
                    start = cleaned.find("{")
                    end = cleaned.rfind("}") + 1
                    if start >= 0 and end > start:
                        cleaned = cleaned[start:end]
                return json.loads(cleaned)
            except json.JSONDecodeError:
                continue
    
    return None


def extract_code_from_response(response: str) -> Optional[str]:
    """
    Extract code from an LLM response.
    
    Handles Python code blocks in markdown format.
    """
    patterns = [
        r"```python\s*([\s\S]*?)\s*```",
        r"```py\s*([\s\S]*?)\s*```",
        r"```\s*([\s\S]*?)\s*```",
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, response)
        if matches:
            return matches[0].strip()
    
    # If no code blocks, check if the entire response looks like code
    if response.strip().startswith(("import ", "from ", "def ", "class ")):
        return response.strip()
    
    return None
