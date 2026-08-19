"""
graph.py
--------
The LangGraph "brain" of the chatbot.

Concepts demonstrated here:
- State: a shared dict that flows through every node
- Nodes: functions that each do one job
- Conditional edges: routing logic (loop back vs finish)
- Checkpointing: per-session memory via MemorySaver + thread_id

Flow:
    START -> retrieve -> generate -> grade
    grade --(insufficient, retries left)--> rewrite_query -> retrieve (loop back)
    grade --(sufficient OR out of retries)--> finalize -> END
"""

from typing import TypedDict, Annotated, List

from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.documents import Document

from ingest import get_vectorstore

MAX_RETRIES = 2

# Runs locally via Ollama - free, no API key needed.
# Make sure you've run: ollama pull llama3.1
llm = ChatOllama(model="llama3.1", temperature=0)


class GraphState(TypedDict):
    # `messages` is the persisted chat history. `add_messages` is a special
    # reducer that appends new messages instead of overwriting the list -
    # this is what makes multi-turn memory work.
    messages: Annotated[list, add_messages]

    question: str          # the user's question this turn
    search_query: str      # query actually used for retrieval (may be rewritten)
    documents: List[Document]
    current_answer: str
    retries: int
    sufficient: bool


# ---- Nodes -----------------------------------------------------------

def retrieve_node(state: GraphState) -> dict:
    """Fetch the most relevant chunks from the vector store."""
    vectorstore = get_vectorstore()
    query = state.get("search_query") or state["question"]
    docs = vectorstore.similarity_search(query, k=4)
    return {"documents": docs}


def generate_node(state: GraphState) -> dict:
    """Ask the LLM to answer using retrieved context + prior chat history."""
    docs = state["documents"]
    context = "\n\n".join(
        f"[Source: {d.metadata.get('source_file', '?')}, chunk {d.metadata.get('chunk_id', '?')}]\n"
        f"{d.page_content}"
        for d in docs
    ) or "No relevant context was found."

    system = SystemMessage(content=(
        "You are a helpful assistant answering questions using ONLY the provided "
        "context and the prior conversation. If the context doesn't contain the "
        "answer, say so honestly instead of guessing. Cite the source file when "
        "you use it.\n\n"
        f"Context:\n{context}"
    ))

    # Prior turns (from persisted memory) + this turn's question
    history = state.get("messages", [])
    response = llm.invoke([system] + history + [HumanMessage(content=state["question"])])

    return {"current_answer": response.content}


def grade_node(state: GraphState) -> dict:
    """Ask the LLM to judge whether the answer actually addresses the question."""
    grading_prompt = (
        f"Question: {state['question']}\n"
        f"Answer: {state['current_answer']}\n\n"
        "Does this answer sufficiently and confidently address the question "
        "using real information (not just an apology that info is missing)? "
        "Reply with only YES or NO."
    )
    result = llm.invoke([HumanMessage(content=grading_prompt)])
    sufficient = "yes" in result.content.strip().lower()

    return {"sufficient": sufficient, "retries": state.get("retries", 0) + 1}


def rewrite_query_node(state: GraphState) -> dict:
    """If the answer was insufficient, ask the LLM to propose a better search query."""
    rewrite_prompt = (
        f"A search for information to answer this question didn't return enough detail:\n"
        f"Question: {state['question']}\n\n"
        "Suggest a better, more specific search query to find the missing information. "
        "Reply with ONLY the query text, nothing else."
    )
    result = llm.invoke([HumanMessage(content=rewrite_prompt)])
    return {"search_query": result.content.strip()}


def finalize_node(state: GraphState) -> dict:
    """
    Commit this turn to persisted chat history. Done as its own step (rather
    than inside generate_node) so retries don't create duplicate messages.
    """
    return {
        "messages": [
            HumanMessage(content=state["question"]),
            AIMessage(content=state["current_answer"]),
        ]
    }


# ---- Routing -----------------------------------------------------------

def route_after_grade(state: GraphState) -> str:
    if state["sufficient"] or state["retries"] >= MAX_RETRIES:
        return "finalize"
    return "rewrite_query"


# ---- Build the graph -----------------------------------------------------------

def build_graph():
    workflow = StateGraph(GraphState)

    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("grade", grade_node)
    workflow.add_node("rewrite_query", rewrite_query_node)
    workflow.add_node("finalize", finalize_node)

    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", "grade")
    workflow.add_conditional_edges(
        "grade",
        route_after_grade,
        {"finalize": "finalize", "rewrite_query": "rewrite_query"},
    )
    workflow.add_edge("rewrite_query", "retrieve")
    workflow.add_edge("finalize", END)

    # MemorySaver keeps state per thread_id in memory (process lifetime only).
    # For production, swap this for a SQLite/Postgres checkpointer so memory
    # survives restarts - see README.
    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)


graph = build_graph()
