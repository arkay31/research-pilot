from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import os, json
from tavily import TavilyClient
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
import requests
from bs4 import BeautifulSoup

load_dotenv()

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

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
        return soup.get_text(separator="\n", strip=True)[:1000]
    except Exception as e:
        return f"Error: {str(e)}"

@tool
def save_finding(finding: str) -> str:
    """Save an important finding to the research scratchpad."""
    with open("scratchpad.txt", "a") as f:
        f.write(finding + "\n---\n")
    return "Saved."

llm = ChatGroq(model="openai/gpt-oss-120b", api_key=os.getenv("GROQ_API_KEY"))

SYSTEM_PROMPT = """You are ResearchPilot, an AI research agent.

STRICT RULES:
- Call web_search EXACTLY once
- Call read_url EXACTLY once on the top result URL
- Call save_finding EXACTLY once with a 2-3 sentence summary
- Then write a detailed markdown report with headers, bullet points, and a summary table

Never call any tool more than once. After 3 tool calls, write the report immediately."""

tools = [web_search, read_url, save_finding]
agent = create_react_agent(llm, tools)

class Query(BaseModel):
    question: str

def stream_agent(question: str):
    if os.path.exists("scratchpad.txt"):
        os.remove("scratchpad.txt")

    messages = {"messages": [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=question)
    ]}

    for step in agent.stream(messages, stream_mode="values", config={"recursion_limit": 12}):
        last = step["messages"][-1]
        if hasattr(last, "tool_calls") and last.tool_calls:
            for tc in last.tool_calls:
                event = {"type": "tool", "name": tc["name"], "input": list(tc["args"].values())[0][:80]}
                yield f"data: {json.dumps(event)}\n\n"
        elif last.type == "ai" and last.content:
            event = {"type": "report", "content": last.content}
            yield f"data: {json.dumps(event)}\n\n"

    yield "data: {\"type\": \"done\"}\n\n"

@app.post("/research")
async def research(query: Query):
    return StreamingResponse(stream_agent(query.question), media_type="text/event-stream")

@app.get("/")
def root():
    return {"status": "ResearchPilot API running"}
