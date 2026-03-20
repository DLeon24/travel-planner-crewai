# ============================================================================
# CUSTOM TOOL FOR CREWAI
# ============================================================================
# Tools are the "skills" we give to agents.
# This tool searches for internet information using DuckDuckGo.
# ============================================================================

from crewai.tools import BaseTool  # Base class for custom tools
from typing import Type
from pydantic import BaseModel, Field  # Validates input parameters
from ddgs import DDGS  # DuckDuckGo search engine (free, no API key)


# STEP 1: Define input schema
# ===========================
# Pydantic validates that the agent sends correct parameters
class InternetSearchToolInput(BaseModel):
    """Defines which parameters the tool accepts."""
    query: str = Field(..., description="Search query to find information on the internet.")


# STEP 2: Create the tool inheriting from BaseTool
# ================================================
class InternetSearchTool(BaseTool):
    # `name` is how the agent identifies the tool
    name: str = "Internet Search"
    
    # `description` is CRUCIAL: the LLM reads it to decide when to use the tool
    description: str = (
        "Tool for searching up-to-date internet information about travel destinations, "
        "restaurants, attractions, flights, accommodations, and any other travel-related data. "
        "Provides current and relevant results."
    )
    
    # `args_schema` defines expected parameters
    args_schema: Type[BaseModel] = InternetSearchToolInput

    # STEP 3: Implement _run()
    # ========================
    # This method runs when the agent decides to use the tool
    def _run(self, query: str) -> str:
        """
        Runs an internet search and returns formatted results.
        
        Args:
            query: The search query the agent wants to run
            
        Returns:
            str: Text-formatted results the agent can read
        """
        try:
            # Initialize DuckDuckGo and run search
            with DDGS() as ddgs:
                # Fetch up to 5 search results
                results = list(ddgs.text(query, max_results=5))
                
                # If no results, inform the agent
                if not results:
                    return f"No results found for: {query}"
                
                # Format results in a readable way for the agent
                formatted_results = []
                for idx, result in enumerate(results, 1):
                    title = result.get('title', 'Untitled')
                    body = result.get('body', 'No description')  # Snippet/summary
                    href = result.get('href', '')  # Source URL
                    
                    # Format: Number. Title + Description + URL
                    formatted_results.append(
                        f"{idx}. {title}\n"
                        f"   {body}\n"
                        f"   Source: {href}\n"
                    )
                
                # Return all results as one string
                return "\n".join(formatted_results)
                
        except Exception as e:
            # If anything fails, report the error to the agent
            return f"Error while performing search: {str(e)}"
