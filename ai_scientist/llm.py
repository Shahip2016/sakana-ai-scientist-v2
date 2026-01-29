"""
LLM Client - Multi-provider LLM abstraction layer.

Supports:
- OpenAI (GPT-4o, o1, o3-mini, etc.)
- Anthropic Claude (Direct & via AWS Bedrock)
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
from ai_scientist.config import Config
from ai_scientist.utils.token_tracker import token_tracker

MAX_NUM_TOKENS = 4096

def create_client(model: str) -> Tuple[Any, str]:
    """
    Create an LLM client for the specified model.
    
    Args:
        model: The model identifier string.
        
    Returns:
        Tuple of (client, model_name) where client is the API client
        and model_name is the actual model ID to use.
    """
    model_config = Config.get_model_info(model)
    family = model_config.family
    
    if family == "openai":
        api_key = Config.get_api_key("openai")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set")
        return openai.OpenAI(api_key=api_key), model
    
    elif family == "bedrock":
        try:
            import anthropic
        except ImportError:
            raise ImportError("Please install anthropic[bedrock]: pip install anthropic[bedrock]")
        
        creds = Config.get_aws_credentials()
        client = anthropic.AnthropicBedrock(
            aws_access_key=creds["aws_access_key_id"],
            aws_secret_key=creds["aws_secret_access_key"],
            aws_region=creds["region_name"],
        )
        # Extract actual model ID for bedrock if needed, or use mapped name
        model_id = model.replace("bedrock/", "")
        return client, model_id
    
    elif family == "anthropic":
        try:
            import anthropic
        except ImportError:
            raise ImportError("Please install anthropic: pip install anthropic")
            
        api_key = Config.get_api_key("anthropic")
        if not api_key:
            # Fallback to Bedrock if keys missing but AWS creds exist? 
            # For now strict check based on family.
            raise ValueError("ANTHROPIC_API_KEY not set")
            
        return anthropic.Anthropic(api_key=api_key), model
    
    elif family == "gemini":
        api_key = Config.get_api_key("gemini")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable not set")
        
        return openai.OpenAI(
            api_key=api_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
        ), model
    
    elif family == "ollama":
        model_name = model.replace("ollama/", "")
        return openai.OpenAI(
            api_key="ollama",
            base_url="http://localhost:11434/v1/"
        ), model_name
        
    else:
        raise ValueError(f"Unknown model family: {family} for model {model}")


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
    Get a response from an LLM with automatic retries and token tracking.
    """
    start_time = time.time()
    
    if client is None:
        client, model = create_client(model)
        
    model_config = Config.get_model_info(model)
    family = model_config.family
    is_reasoning = model_config.is_reasoning

    # Prepare messages
    full_messages = []
    if system_message:
        if is_reasoning:
            # Prepend system message to first user message for reasoning models
            first_user_found = False
            for msg in messages:
                if msg["role"] == "user" and not first_user_found:
                    full_messages.append({
                        "role": "user", 
                        "content": f"{system_message}\n\n{msg['content']}"
                    })
                    first_user_found = True
                else:
                    full_messages.append(msg)
            # If no user message was found (rare), just append the original messages
            if not first_user_found:
                 full_messages.extend(messages)
        else:
            full_messages.append({"role": "system", "content": system_message})
            full_messages.extend(messages)
    else:
        full_messages.extend(messages)

    # Force temperature 1.0 for reasoning models
    if is_reasoning:
        temperature = 1.0

    try:
        if family in ["openai", "gemini", "ollama"]:
            response_text, usage = _query_openai_compatible(
                client=client,
                model=model,
                messages=full_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
                function_spec=function_spec,
                seed=seed,
                is_reasoning_model=is_reasoning,
            )
        elif family in ["anthropic", "bedrock"]:
            response_text, usage = _query_anthropic(
                client=client,
                model=model,
                messages=full_messages, # _query_anthropic handles system msg separation
                temperature=temperature,
                max_tokens=max_tokens,
                system_message=system_message if not is_reasoning else None
            )
        else:
            raise ValueError(f"Unsupported family: {family}")

        # Track usage
        duration = time.time() - start_time
        token_tracker.record_usage(
            model=model,
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            metadata={"duration_seconds": duration}
        )
        
        return response_text, usage

    except Exception as e:
        print(f"LLM Error ({model}): {str(e)}")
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
    
    kwargs = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
    }
    
    if not is_reasoning_model:
        kwargs["temperature"] = temperature
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if function_spec:
            kwargs["tools"] = [{"type": "function", "function": function_spec}]
            kwargs["tool_choice"] = {"type": "function", "function": {"name": function_spec["name"]}}
            
    if seed is not None:
        kwargs["seed"] = seed
        
    response = client.chat.completions.create(**kwargs)
    choice = response.choices[0]
    
    # Handle function calls
    if hasattr(choice.message, 'tool_calls') and choice.message.tool_calls:
        response_text = choice.message.tool_calls[0].function.arguments
    else:
        response_text = choice.message.content or ""
        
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
    system_message: Optional[str] = None,
    json_mode: bool = False,
) -> Tuple[str, Dict[str, int]]:
    
    # Filter out system messages from messages list as they are passed separately
    anthropic_msgs = [m for m in messages if m["role"] != "system"]
    
    kwargs = {
        "model": model,
        "messages": anthropic_msgs,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    
    if system_message:
        kwargs["system"] = system_message
        
    response = client.messages.create(**kwargs)
    
    response_text = ""
    for block in response.content:
        if hasattr(block, "text"):
            response_text += block.text
            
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
    """Get multiple responses for ensembling."""
    results = []
    for _ in range(n):
        # Sequential for now, could be parallelized
        results.append(get_response_from_llm(
            messages=messages,
            model=model,
            client=client,
            system_message=system_message,
            temperature=temperature,
            max_tokens=max_tokens
        ))
    return results


def extract_json_from_response(response: str) -> Optional[Dict[str, Any]]:
    """Robust JSON extraction from LLM response."""
    try:
        return json.loads(response)
    except json.JSONDecodeError:
        pass
        
    # Look for markdown code blocks first
    patterns = [
        r"```json\s*([\s\S]*?)\s*```",
        r"```\s*(\{[\s\S]*\})\s*```",
        r"(\{[\s\S]*\})", 
    ]
    
    for pattern in patterns:
        match = re.search(pattern, response)
        if match:
            try:
                # Clean potential trailing commas or comments if needed (simple cleanup)
                content = match.group(1).strip()
                return json.loads(content)
            except json.JSONDecodeError:
                continue
                
    return None


def extract_code_from_response(response: str) -> Optional[str]:
    """Extract Python code from LLM response."""
    patterns = [
        r"```python\s*([\s\S]*?)\s*```",
        r"```py\s*([\s\S]*?)\s*```",
        r"```\s*([\s\S]*?)\s*```",
    ]
    
    for pattern in patterns:
        match = re.search(pattern, response)
        if match:
            return match.group(1).strip()
            
    # Heuristic: checks if strictly code
    if response.strip().startswith(("import ", "def ", "class ", "from ")):
        return response.strip()
        
    return None
