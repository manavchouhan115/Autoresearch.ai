import asyncio
from dotenv import load_dotenv

# Load env variables (like GEMINI_API_KEY)
load_dotenv()

from langgraph.graph import StateGraph, START, END
from state import ResearchState
from nodes import planner_node, researcher_node, critic_node, writer_node

MAX_ROUNDS = 2

def build_graph():
    workflow = StateGraph(ResearchState)
    
    # Add the nodes
    workflow.add_node("planner", planner_node)
    workflow.add_node("researcher", researcher_node)
    workflow.add_node("critic", critic_node)
    workflow.add_node("writer", writer_node)
    
    # Build the edges
    workflow.add_edge(START, "planner")
    workflow.add_edge("planner", "researcher")
    workflow.add_edge("researcher", "critic")
    
    # Conditional edge for the critic
    def route_after_critic(state: ResearchState) -> str:
        gaps = state.get("gaps", [])
        current_round = state.get("round", 0)
        
        # If the critic found gaps and we have rounds left, go back to researcher
        if gaps and current_round < MAX_ROUNDS:
            print(f"--- Critic found {len(gaps)} gaps. Round {current_round}/{MAX_ROUNDS}. Investigating further... ---")
            return "researcher"
        
        print("--- Critic satisfied or max rounds reached. Proceeding to writer. ---")
        return "writer"
        
    workflow.add_conditional_edges(
        "critic", 
        route_after_critic
    )
    
    workflow.add_edge("writer", END)
    
    return workflow.compile()

async def run_pipeline(query: str):
    app = build_graph()
    
    inputs = {"query": query}
    
    print(f"=== Starting Research Pipeline ===")
    print(f"Query: {query}\n")
    
    # We use stream so we can print progress between nodes
    final_report = None
    # We must use ainvoke because researcher_node is async!
    # With LangGraph, if ANY node is async, we should use ainvoke or astream
    async for event in app.astream(inputs, stream_mode="updates"):
        for node_name, updates in event.items():
            print(f"\n[Completed Node: {node_name}]")
            if "sub_questions" in updates and node_name in ["planner", "critic"]:
                print(f" -> Assigned {len(updates['sub_questions'])} sub-questions.")
            if "findings" in updates:
                print(f" -> Current total findings: {len(updates['findings'])}")
            if "report" in updates:
                final_report = updates["report"]
                
    return final_report

if __name__ == "__main__":
    import sys
    
    query = "The impact of quantum computing on modern cryptography"
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        
    report = asyncio.run(run_pipeline(query))
    
    print("\n" + "="*60)
    print("FINAL REPORT:")
    print("="*60)
    print(report)
