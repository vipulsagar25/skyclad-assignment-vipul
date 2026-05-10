import os
from typing import List, Dict
from dotenv import load_dotenv
from tavily import TavilyClient

# Load environment variables
load_dotenv()

# Initialize Tavily Client
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
tavily_client = TavilyClient(api_key=TAVILY_API_KEY)

def web_search(query: str) -> List[Dict]:
    """
    Performs a web search using the Tavily API.
    """
    print(f"Web search called for query: {query}")
    try:
        response = tavily_client.search(query=query, max_results=5, search_depth="basic")
        results = response.get("results", [])
        
        formatted_results = []
        for res in results:
            formatted_results.append({
                "title": res.get("title", ""),
                "url": res.get("url", ""),
                "content": res.get("content", ""),
                "score": res.get("score", 0.0)
            })
        return formatted_results
    except Exception as e:
        print(f"Tavily web search failed: {e}")
        return []
