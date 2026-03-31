from typing import List, TypedDict, Annotated
import operator

class Finding(TypedDict):
    question: str
    summary: str
    sources: List[str]
    confidence: float

class ResearchState(TypedDict):
    query: str
    sub_questions: List[str]
    # We use operator.add so parallel researcher nodes can just return their finding
    # and LangGraph will automatically append it to the existing list.
    findings: Annotated[List[Finding], operator.add]
    gaps: List[str]
    report: str
    round: int
