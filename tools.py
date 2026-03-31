import os
from tavily import TavilyClient

def perform_web_search(query: str, max_results: int = 5) -> str:
    """
    Perform a web search using Tavily.
    Returns a formatted string containing snippets and URLs.
    """
    try:
        tavily = TavilyClient(api_key=os.environ.get("TAVILY_API_KEY"))
        # Using the simplified search interface with max_results
        response = tavily.search(query=query, search_depth="basic", max_results=max_results)
        
        results = response.get("results", [])
        if not results:
            return "No results found."
        
        formatted_results = []
        for r in results:
            title = r.get('title', 'No Title')
            href = r.get('url', 'No URL')
            body = r.get('content', 'No Snippet')
            formatted_results.append(f"Title: {title}\nURL: {href}\nSnippet: {body}\n")
            
        return "\n".join(formatted_results)
    except Exception as e:
        return f"Error performing search: {str(e)}"
