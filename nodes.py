import os
import asyncio
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from tools import perform_web_search
from state import ResearchState, Finding

# Initialize the LLM
# Note: Ensure you export GEMINI_API_KEY in your .env
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

# --- PLANNER NODE ---
class PlannerOutput(BaseModel):
    sub_questions: list[str] = Field(description="List of 3-5 focused sub-questions that fully cover the topic.")

def planner_node(state: ResearchState) -> dict:
    query = state["query"]
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert research planner. Given a user query, break it down into 3-5 focused sub-questions that together fully cover the topic."),
        ("user", "{query}")
    ])
    # with_structured_output works well with gemini
    chain = prompt | llm.with_structured_output(PlannerOutput)
    result = chain.invoke({"query": query})
    
    print(f"\n[Planner] Generated {len(result.sub_questions)} sub-questions for query: '{query}'")
    for idx, q in enumerate(result.sub_questions, 1):
        print(f"  {idx}. {q}")
    
    # We initialize the other fields
    return {
        "sub_questions": result.sub_questions, 
        "findings": [], # Initializing list to reset if we loop (actually, handled by graph logic)
        "gaps": [], 
        "round": 0
    }

# --- RESEARCHER NODE ---
class ResearcherOutput(BaseModel):
    summary: str = Field(description="Summary of the search results addressing the sub-question")
    sources: list[str] = Field(description="List of URLs or source titles used from the text")
    confidence: float = Field(description="Confidence score from 0.0 to 1.0 based on the quality of sources")

async def _run_researcher(question: str) -> Finding:
    """Helper to run a single research query."""
    print(f"\n[Researcher] Searching the web for: '{question}'...")
    # 1. Search the web
    search_results = perform_web_search(question, max_results=5)
    
    # 2. Read snippets and extract structured summary
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert researcher. Based on the web search results provided, summarize the answer to the user's question. Provide the summary, extract the sources used, and give a confidence score (0.0 - 1.0)."),
        ("user", "Question: {question}\n\nSearch Results:\n{results}")
    ])
    chain = prompt | llm.with_structured_output(ResearcherOutput)
    
    try:
        result = await chain.ainvoke({"question": question, "results": search_results})
        print(f"[Researcher] Successfully summarized findings for: '{question}' (Confidence: {result.confidence})")
        return {
            "question": question,
            "summary": result.summary,
            "sources": result.sources,
            "confidence": result.confidence
        }
    except Exception as e:
        print(f"[Researcher] Error while researching '{question}': {e}")
        return {
            "question": question,
            "summary": f"Failed to perform research: {str(e)}",
            "sources": [],
            "confidence": 0.0
        }

async def researcher_node(state: ResearchState) -> dict:
    sub_questions = state.get("sub_questions", [])
    if not sub_questions:
        return {"findings": []}
    
    # Parallel execution of researchers
    tasks = [_run_researcher(q) for q in sub_questions]
    findings = await asyncio.gather(*tasks)
    
    # We replace findings, not add them (since we run them inside a single node cycle).
    # Since our state uses `operator.add`, returning {"findings": findings} will append.
    # To clear them on a new round, we just let them accumulate and the Critic will judge them all!
    return {"findings": list(findings)}

# --- CRITIC NODE ---
class CriticOutput(BaseModel):
    gaps: list[str] = Field(description="List of identified gaps, contradictions, or missing info. Empty list if none.")
    suggested_questions: list[str] = Field(description="Suggested follow up questions to fill the gaps.")

def critic_node(state: ResearchState) -> dict:
    query = state["query"]
    findings = state.get("findings", [])
    current_round = state.get("round", 0)
    
    findings_str = "\n\n".join(
        [f"Q: {f['question']}\nSummary: {f['summary']}\nSources: {f['sources']}" for f in findings]
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a research critic. Review the original query and the accumulated findings. Are there important gaps, contradictions, or missing angles? Return a JSON array of gap descriptions and suggested follow-up questions, or an empty array if coverage is sufficient."),
        ("user", "Original Query: {query}\n\nAccumulated Findings:\n{findings}")
    ])
    
    print(f"\n[Critic] Reviewing {len(findings)} findings against original query...")
    chain = prompt | llm.with_structured_output(CriticOutput)
    result = chain.invoke({"query": query, "findings": findings_str})
    
    if result.gaps:
        print(f"[Critic] Found {len(result.gaps)} gaps in the research:")
        for idx, gap in enumerate(result.gaps, 1):
            print(f"  {idx}. {gap}")
        print(f"[Critic] Suggesting {len(result.suggested_questions)} new follow-up questions.")
    else:
        print(f"[Critic] No significant gaps found. Existing research is sufficient.")
    
    # Update state: increment round, set new sub_questions for the researcher if there are gaps
    return {
        "gaps": result.gaps,
        "sub_questions": result.suggested_questions,
        "round": current_round + 1
    }

# --- WRITER NODE ---
def writer_node(state: ResearchState) -> dict:
    query = state["query"]
    findings = state.get("findings", [])
    
    print(f"\n[Writer] Synthesizing final report based on {len(findings)} accumulated findings...")
    
    findings_str = "\n\n".join(
        [f"Q: {f['question']}\nSummary: {f['summary']}\nSources: {f['sources']}" for f in findings]
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert technical writer. Produce a comprehensive, structured markdown report with sections, an executive summary, and inline citations based on the accumulated findings. Do NOT hallucinate information not in the findings."),
        ("user", "Primary Topic: {query}\n\nResearch Findings:\n{findings}")
    ])
    
    # We don't need structured output for the final report, just standard text.
    chain = prompt | llm
    result = chain.invoke({"query": query, "findings": findings_str})
    
    return {"report": result.content}
