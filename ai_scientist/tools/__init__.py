"""
Tools package for AI Scientist v2.

Contains tool abstractions for external service integrations.
"""

from .base_tool import BaseTool
from .semantic_scholar import SemanticScholarSearchTool

__all__ = ["BaseTool", "SemanticScholarSearchTool"]
