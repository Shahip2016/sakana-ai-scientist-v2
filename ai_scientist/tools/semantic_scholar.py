"""
Semantic Scholar Tool - Literature search and novelty checking.

Provides integration with the Semantic Scholar API for:
- Searching papers by query
- Getting paper details
- Checking novelty of research ideas
"""

import os
import time
from typing import Any, Dict, List, Optional
import requests

from .base_tool import BaseTool, ToolResult


class SemanticScholarSearchTool(BaseTool):
    """
    Tool for searching and retrieving academic papers from Semantic Scholar.
    """
    
    BASE_URL = "https://api.semanticscholar.org/graph/v1"
    SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the Semantic Scholar tool.
        
        Args:
            api_key: Optional S2 API key for higher rate limits
        """
        self.api_key = api_key or os.environ.get("S2_API_KEY")
        self._last_request_time = 0
        self._min_request_interval = 1.0  # seconds between requests
    
    @property
    def name(self) -> str:
        return "SearchSemanticScholar"
    
    @property
    def description(self) -> str:
        return """Search for academic papers on Semantic Scholar.
        
Provide a search query to find relevant papers. Returns paper titles, 
abstracts, authors, citation counts, and publication years.

Use this tool to:
- Check if similar research has been done
- Find related work for literature review
- Verify the novelty of research ideas
- Gather citations for paper writing"""
    
    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query for finding papers"
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of results (default: 10)",
                    "default": 10
                },
                "year": {
                    "type": "string",
                    "description": "Filter by year range (e.g., '2020-2024')"
                }
            },
            "required": ["query"]
        }
    
    def execute(self, **kwargs) -> ToolResult:
        """
        Execute a paper search.
        
        Args:
            query: Search query string
            limit: Maximum number of results
            year: Optional year filter
        
        Returns:
            ToolResult with search results
        """
        query = kwargs.get("query", "")
        limit = kwargs.get("limit", 10)
        year = kwargs.get("year")
        
        if not query:
            return ToolResult(
                success=False,
                output="",
                error="Query parameter is required"
            )
        
        try:
            papers = self.search_papers(query, limit=limit, year=year)
            
            if not papers:
                return ToolResult(
                    success=True,
                    output="No papers found for the given query.",
                    metadata={"num_results": 0}
                )
            
            # Format results
            output_lines = [f"Found {len(papers)} relevant papers:\n"]
            
            for i, paper in enumerate(papers, 1):
                output_lines.append(f"\n{i}. {paper.get('title', 'Unknown Title')}")
                
                authors = paper.get("authors", [])
                if authors:
                    author_names = [a.get("name", "") for a in authors[:3]]
                    if len(authors) > 3:
                        author_names.append("et al.")
                    output_lines.append(f"   Authors: {', '.join(author_names)}")
                
                if paper.get("year"):
                    output_lines.append(f"   Year: {paper['year']}")
                
                if paper.get("citationCount"):
                    output_lines.append(f"   Citations: {paper['citationCount']}")
                
                if paper.get("abstract"):
                    abstract = paper["abstract"][:300]
                    if len(paper["abstract"]) > 300:
                        abstract += "..."
                    output_lines.append(f"   Abstract: {abstract}")
                
                if paper.get("url"):
                    output_lines.append(f"   URL: {paper['url']}")
            
            return ToolResult(
                success=True,
                output="\n".join(output_lines),
                metadata={"num_results": len(papers), "papers": papers}
            )
        
        except Exception as e:
            return ToolResult(
                success=False,
                output="",
                error=f"Search failed: {str(e)}"
            )
    
    def _rate_limit(self):
        """Enforce rate limiting between requests."""
        elapsed = time.time() - self._last_request_time
        if elapsed < self._min_request_interval:
            time.sleep(self._min_request_interval - elapsed)
        self._last_request_time = time.time()
    
    def _get_headers(self) -> Dict[str, str]:
        """Get request headers with optional API key."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["x-api-key"] = self.api_key
        return headers
    
    def search_papers(
        self,
        query: str,
        limit: int = 10,
        year: Optional[str] = None,
        fields: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for papers by query.
        
        Args:
            query: Search query
            limit: Maximum number of results
            year: Optional year filter (e.g., "2020-2024")
            fields: Fields to include in response
        
        Returns:
            List of paper dicts
        """
        self._rate_limit()
        
        if fields is None:
            fields = [
                "paperId",
                "title",
                "abstract",
                "authors",
                "year",
                "citationCount",
                "url",
                "venue",
                "publicationTypes"
            ]
        
        params = {
            "query": query,
            "limit": min(limit, 100),  # API max is 100
            "fields": ",".join(fields)
        }
        
        if year:
            params["year"] = year
        
        try:
            response = requests.get(
                self.SEARCH_URL,
                params=params,
                headers=self._get_headers(),
                timeout=30
            )
            
            if response.status_code == 429:
                # Rate limited - wait and retry
                time.sleep(5)
                response = requests.get(
                    self.SEARCH_URL,
                    params=params,
                    headers=self._get_headers(),
                    timeout=30
                )
            
            response.raise_for_status()
            data = response.json()
            
            return data.get("data", [])
        
        except requests.exceptions.RequestException as e:
            print(f"Semantic Scholar search error: {e}")
            return []
    
    def get_paper_details(self, paper_id: str) -> Optional[Dict[str, Any]]:
        """
        Get detailed information about a specific paper.
        
        Args:
            paper_id: Semantic Scholar paper ID
        
        Returns:
            Paper details dict or None
        """
        self._rate_limit()
        
        fields = [
            "paperId",
            "title",
            "abstract",
            "authors",
            "year",
            "citationCount",
            "referenceCount",
            "url",
            "venue",
            "publicationTypes",
            "citations",
            "references"
        ]
        
        url = f"{self.BASE_URL}/paper/{paper_id}"
        params = {"fields": ",".join(fields)}
        
        try:
            response = requests.get(
                url,
                params=params,
                headers=self._get_headers(),
                timeout=30
            )
            response.raise_for_status()
            return response.json()
        
        except requests.exceptions.RequestException as e:
            print(f"Error getting paper details: {e}")
            return None
    
    def check_novelty(
        self,
        idea_title: str,
        idea_abstract: str,
        threshold: int = 5
    ) -> Dict[str, Any]:
        """
        Check if a research idea is novel by searching for similar papers.
        
        Args:
            idea_title: Title of the research idea
            idea_abstract: Abstract/description of the idea
            threshold: Number of similar papers to consider "not novel"
        
        Returns:
            Dict with novelty assessment
        """
        # Search using title
        title_results = self.search_papers(idea_title, limit=10)
        
        # Also search using key terms from abstract
        # Extract key phrases (simplified approach)
        abstract_words = idea_abstract.split()[:15]
        abstract_query = " ".join(abstract_words)
        abstract_results = self.search_papers(abstract_query, limit=10)
        
        # Combine and deduplicate
        seen_ids = set()
        all_papers = []
        
        for paper in title_results + abstract_results:
            paper_id = paper.get("paperId")
            if paper_id and paper_id not in seen_ids:
                seen_ids.add(paper_id)
                all_papers.append(paper)
        
        # Assess novelty
        highly_similar = []
        somewhat_similar = []
        
        for paper in all_papers:
            paper_title = paper.get("title", "").lower()
            paper_abstract = paper.get("abstract", "").lower()
            
            # Simple similarity check (could be improved with embeddings)
            title_words = set(idea_title.lower().split())
            paper_title_words = set(paper_title.split())
            title_overlap = len(title_words & paper_title_words) / max(len(title_words), 1)
            
            if title_overlap > 0.5:
                highly_similar.append(paper)
            elif title_overlap > 0.2:
                somewhat_similar.append(paper)
        
        is_novel = len(highly_similar) < threshold
        
        return {
            "is_novel": is_novel,
            "confidence": "high" if len(highly_similar) == 0 else "medium" if is_novel else "low",
            "highly_similar_papers": highly_similar,
            "somewhat_similar_papers": somewhat_similar,
            "total_related_found": len(all_papers),
            "recommendation": (
                "This idea appears to be novel. Proceed with development."
                if is_novel else
                "Similar work exists. Consider differentiating your approach or citing these works."
            )
        }
    
    def get_citations_for_paper(self, paper_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """
        Get papers that cite a given paper.
        
        Args:
            paper_id: Semantic Scholar paper ID
            limit: Maximum number of citations to return
        
        Returns:
            List of citing paper dicts
        """
        self._rate_limit()
        
        url = f"{self.BASE_URL}/paper/{paper_id}/citations"
        params = {
            "limit": min(limit, 100),
            "fields": "paperId,title,authors,year,citationCount"
        }
        
        try:
            response = requests.get(
                url,
                params=params,
                headers=self._get_headers(),
                timeout=30
            )
            response.raise_for_status()
            data = response.json()
            return [item.get("citingPaper", {}) for item in data.get("data", [])]
        
        except requests.exceptions.RequestException as e:
            print(f"Error getting citations: {e}")
            return []
    
    def get_references_for_paper(self, paper_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """
        Get papers referenced by a given paper.
        
        Args:
            paper_id: Semantic Scholar paper ID
            limit: Maximum number of references to return
        
        Returns:
            List of referenced paper dicts
        """
        self._rate_limit()
        
        url = f"{self.BASE_URL}/paper/{paper_id}/references"
        params = {
            "limit": min(limit, 100),
            "fields": "paperId,title,authors,year,citationCount"
        }
        
        try:
            response = requests.get(
                url,
                params=params,
                headers=self._get_headers(),
                timeout=30
            )
            response.raise_for_status()
            data = response.json()
            return [item.get("citedPaper", {}) for item in data.get("data", [])]
        
        except requests.exceptions.RequestException as e:
            print(f"Error getting references: {e}")
            return []
