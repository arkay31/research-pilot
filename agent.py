from dotenv import load_dotenv
import os
from tavily import TavilyClient
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
import requests
from bs4 import BeautifulSoup

load_dotenv()

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def web_search(query: str) -> str:
    """Search the web for information about a topic."""
    results = tavily.search(query=query, max_results=2)
    output = ""
    for r in results["results"]:
        output += f"\nTitle: {r['title']}\nURL: {r['url']}\nSummary: {r['content'][:200]}\n"
    return output

@tool
def read_url(url: str) -> str:
    """Read and extract the main text content from a webpage URL."""
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        response = requests.get(url, headers=headers, timeout=10)
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
        return text[:1000]
    except Exception as e:
        return f"Error reading URL: {str(e)}"

@tool
def save_finding(finding: str) -> str:
    """Save an important finding to the research scratchpad."""
    with open("scratchpad.txt", "a") as f:
        f.write(finding + "\n---\n")
    return "Saved."

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY")
)

SYSTEM_PROMPT = """You are ResearchPilot. Follow these steps EXACTLY:
1. Call web_search ONCE
2. Call read_url ONCE on the best result
3. Call save_finding ONCE with key points
4. Write your final report

Do NOT call any tool more than once. Stop after 3 tool calls."""

tools = [web_search, read_url, save_finding]
agent = create_react_agent(llm, tools)

def run_agent(query: str):
    if os.path.exists("scratchpad.txt"):
        os.remove("scratchpad.txt")

    print(f"\nResearching: {query}\n")
    print("-" * 50)
    
    messages = {"messages": [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=query)
    ]}
    
    for step in agent.stream(messages, stream_mode="values", config={"recursion_limit": 6}):
        last = step["messages"][-1]
        if hasattr(last, "tool_calls") and last.tool_calls:
            for tc in last.tool_calls:
                print(f"  Tool: {tc['name']}")
                print(f"  Input: {list(tc['args'].values())[0][:80]}\n")
        elif last.type == "ai" and last.content:
            print(f"\nFINAL REPORT:\n\n{last.content}")

    if os.path.exists("scratchpad.txt"):
        print("\n--- SCRATCHPAD ---")
        with open("scratchpad.txt") as f:
            print(f.read())

if __name__ == "__main__":
    run_agent("What are the top 3 use cases for AI agents in 2025?")
