"""
Base Tool - Abstract base class for all tools.

Tools provide external capabilities to the AI Scientist agent,
such as literature search, web access, code execution, etc.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class ToolResult:
    """
    Result of a tool execution.
    
    Attributes:
        success: Whether the execution was successful
        output: Text output (standard out or result content)
        error: Error message if failed
        metadata: Additional structured data
    """
    success: bool
    output: str
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseTool(ABC):
    """
    Abstract base class for all AI Scientist tools.
    
    Each tool must implement:
    - name: Unique identifier for the tool
    - description: What the tool does (for LLM prompting)
    - execute: Perform the tool's action
    """
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Return the tool's unique name."""
        pass
    
    @property
    @abstractmethod
    def description(self) -> str:
        """Return a description of what the tool does."""
        pass
    
    @abstractmethod
    def execute(self, **kwargs) -> ToolResult:
        """
        Execute the tool with the given arguments.
        
        Args:
            **kwargs: Tool-specific arguments
        
        Returns:
            ToolResult with success status and output
        """
        pass
    
    def get_schema(self) -> Dict[str, Any]:
        """
        Get the JSON schema for the tool's arguments.
        
        Override in subclasses to provide argument schema.
        
        Returns:
            JSON schema dict
        """
        return {
            "type": "object",
            "properties": {},
            "required": []
        }
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name})"
