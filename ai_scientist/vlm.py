"""
VLM Client - Vision-Language Model abstraction for image analysis.

Supports image-based queries for figure review, plot analysis, and visual feedback.
"""

import base64
import mimetypes
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import openai
from ai_scientist.config import Config
from ai_scientist.llm import create_client, get_model_family
from ai_scientist.utils.token_tracker import token_tracker


def encode_image_to_base64(image_path: Union[str, Path]) -> str:
    """
    Encode an image file to base64 string.
    """
    image_path = Path(image_path)
    
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    with open(image_path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("utf-8")


def get_image_media_type(image_path: Union[str, Path]) -> str:
    """
    Get the media type for an image file using mimetypes.
    """
    image_path = Path(image_path)
    mime_type, _ = mimetypes.guess_type(image_path)
    return mime_type or "image/png"


def query_vlm(
    prompt: str,
    image_paths: List[Union[str, Path]],
    model: str = "gpt-4o",
    client: Any = None,
    system_message: Optional[str] = None,
    temperature: float = 0.5,
    max_tokens: int = 4096,
    detail: str = "auto",
) -> Tuple[str, Dict[str, int]]:
    """
    Query a Vision-Language Model with images.
    """
    if client is None:
        client, model = create_client(model)
        
    model_config = Config.get_model_info(model)
    family = model_config.family

    if not model_config.supports_vision:
        raise ValueError(f"Model {model} does not support vision capabilities.")

    # Build content with images
    content: List[Dict[str, Any]] = []
    
    # Add images
    for image_path in image_paths:
        image_path = Path(image_path)
        if not image_path.exists():
            print(f"Warning: Image not found: {image_path}")
            continue
        
        base64_image = encode_image_to_base64(image_path)
        media_type = get_image_media_type(image_path)
        
        if family in ["openai", "gemini"]:
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:{media_type};base64,{base64_image}",
                    "detail": detail
                }
            })
        elif family in ["anthropic", "bedrock"]:
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": base64_image,
                }
            })
    
    # Add text prompt
    content.append({"type": "text", "text": prompt})
    
    # Build messages
    messages = [{"role": "user", "content": content}]
    
    try:
        if family in ["openai", "gemini"]:
            response_text, usage = _query_openai_vlm(
                client=client,
                model=model,
                messages=messages,
                system_message=system_message,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        elif family in ["anthropic", "bedrock"]:
            response_text, usage = _query_anthropic_vlm(
                client=client,
                model=model,
                messages=messages,
                system_message=system_message,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        else:
            raise ValueError(f"VLM not supported for family: {family}")
        
        # Track token usage
        token_tracker.record_usage(
            model=model,
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            call_type="vlm",
            metadata={"num_images": len(image_paths)}
        )
        
        return response_text, usage
    
    except Exception as e:
        print(f"Error querying VLM: {e}")
        raise


def _query_openai_vlm(
    client: Any,
    model: str,
    messages: List[Dict[str, Any]],
    system_message: Optional[str],
    temperature: float,
    max_tokens: int,
) -> Tuple[str, Dict[str, int]]:
    
    full_messages = []
    if system_message:
        full_messages.append({"role": "system", "content": system_message})
    full_messages.extend(messages)
    
    response = client.chat.completions.create(
        model=model,
        messages=full_messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    
    response_text = response.choices[0].message.content or ""
    usage = {
        "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
        "completion_tokens": response.usage.completion_tokens if response.usage else 0,
    }
    
    return response_text, usage


def _query_anthropic_vlm(
    client: Any,
    model: str,
    messages: List[Dict[str, Any]],
    system_message: Optional[str],
    temperature: float,
    max_tokens: int,
) -> Tuple[str, Dict[str, int]]:
    
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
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


def analyze_plots(
    plot_paths: List[Union[str, Path]],
    analysis_prompt: str,
    model: str = "gpt-4o",
    client: Any = None,
) -> Tuple[str, Dict[str, int]]:
    """
    Analyze experiment plots using a VLM.
    """
    system_message = """You are an expert data scientist analyzing experimental results.
    Carefully examine the provided plots and provide detailed, actionable insights.
    Focus on:
    - Key trends and patterns
    - Anomalies or unexpected results
    - Comparisons between different conditions
    - Statistical significance where applicable
    - Recommendations for future experiments"""
    
    return query_vlm(
        prompt=analysis_prompt,
        image_paths=plot_paths,
        model=model,
        client=client,
        system_message=system_message,
        temperature=0.3,
        max_tokens=4096,
    )


def review_figure(
    figure_path: Union[str, Path],
    caption: Optional[str] = None,
    model: str = "gpt-4o",
    client: Any = None,
) -> Dict[str, Any]:
    """
    Review a figure for publication quality.
    """
    prompt = f"""Review this scientific figure for publication quality.

{"Caption: " + caption if caption else "No caption provided."}

Provide feedback on:
1. Clarity and readability (score 1-10)
2. Proper labeling of axes and legends
3. Color choices and accessibility
4. Data presentation effectiveness
5. Caption accuracy and completeness
6. Suggestions for improvement

Format your response as JSON with keys: clarity_score, labeling_score, 
color_score, presentation_score, overall_score, strengths, weaknesses, suggestions"""

    system_message = """You are a scientific figure reviewer helping researchers 
    improve the quality of their visualizations for publication."""
    
    response, usage = query_vlm(
        prompt=prompt,
        image_paths=[figure_path],
        model=model,
        client=client,
        system_message=system_message,
        temperature=0.3,
    )
    
    # Try to parse as JSON
    try:
        import json
        import re
        # Extract JSON from response
        json_match = re.search(r'\{[\s\S]*\}', response)
        if json_match:
            return json.loads(json_match.group())
        return json.loads(response)
    except (json.JSONDecodeError, AttributeError):
        pass
    
    # Return raw response if JSON parsing fails
    return {"raw_feedback": response, "usage": usage}
