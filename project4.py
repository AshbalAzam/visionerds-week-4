import os
import asyncio
from typing import TypedDict, Optional, Literal

from dotenv import load_dotenv
from openai import OpenAI
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langgraph.graph import StateGraph, END

load_dotenv()


def build_vector_store():
    docs = PyPDFLoader(file_path="./test.pdf").load()
    texts = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(docs)
    embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    store = Chroma(collection_name="testing", embedding_function=embedding)
    store.add_documents(texts)
    return store


def RAG(vector_store, query):
    results = vector_store.similarity_search_with_score(query=query, k=5)
    return "\n".join(doc.page_content for doc, _ in results)


def llm_call(system_prompt, user_input):
    client = OpenAI(api_key=os.getenv("GROQ_API_KEY"), base_url=os.getenv("GROQ_BASE_URL"))
    response = client.chat.completions.create(
        messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_input}],
        model=os.getenv("GROQ_MODEL"),
        temperature=0.6,
    )
    return response.choices[0].message.content


def memory(inputs):
    system_prompt = (
        "Merge the current user input and previous summary into one updated summary. "
        "Preserve all prior facts even if not repeated. Say 'this is the beginning of our "
        "conversation' only if Previous Summary is 'No previous summary'. Output only the summary."
    )
    return llm_call(system_prompt, inputs)


async def build_tool_agent():
    llm = ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL"),
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url=os.getenv("OPENROUTER_BASE_URL"),
        max_tokens=2000,
    )
    client = MultiServerMCPClient({
        "filesystem": {"transport": "stdio", "command": "npx",
                        "args": ["-y", "@modelcontextprotocol/server-filesystem", "./"]},
        "websearch": {"transport": "stdio", "command": "npx", "args": ["-y", "duckduckgo-mcp-server"]},
    })
    tools = await client.get_tools()
    return create_agent(model=llm, tools=tools)


class RouterState(TypedDict):
    user_input: str
    summary: str
    rag_context: str
    route: Literal["DOCUMENT", "TOOL"]
    doc_answer: Optional[str]
    doc_confident: bool
    final_answer: Optional[str]
    handed_off: bool


def summarize_node(state: RouterState) -> RouterState:
    call = f"Current User Input:\n{state['user_input']}\n\nPrevious Summary:\n{state['summary'] or 'No previous summary'}"
    state["summary"] = memory(call)
    return state


def make_retrieve_node(vector_store):
    def retrieve_node(state: RouterState) -> RouterState:
        state["rag_context"] = RAG(vector_store, state["user_input"])
        return state
    return retrieve_node


def router_node(state: RouterState) -> RouterState:
    system_prompt = (
        "Classify the question as DOCUMENT (answerable from the retrieved context) or "
        "TOOL (needs web search, filesystem, or current info). Reply with one word only."
    )
    user_msg = f"Question: {state['user_input']}\n\nContext snippet:\n{state['rag_context'][:800]}"
    decision = llm_call(system_prompt, user_msg).strip().upper()
    state["route"] = "DOCUMENT" if "DOCUMENT" in decision else "TOOL"
    return state


def route_decision(state: RouterState) -> str:
    return "document_agent" if state["route"] == "DOCUMENT" else "tool_agent"


def document_agent_node(state: RouterState) -> RouterState:
    system_prompt = (
        "Answer using ONLY the retrieved context below. No outside knowledge. "
        "If insufficient, reply exactly: NOT_FOUND_IN_DOCS\n\n"
        f"Context:\n{state['rag_context']}"
    )
    answer = llm_call(system_prompt, state["user_input"])
    state["doc_answer"] = answer
    state["doc_confident"] = "NOT_FOUND_IN_DOCS" not in answer
    if state["doc_confident"]:
        state["final_answer"] = answer
    return state


def confidence_decision(state: RouterState) -> str:
    if state["doc_confident"]:
        return "end"
    state["handed_off"] = True
    return "tool_agent"


def make_tool_agent_node(tool_agent):
    async def tool_agent_node(state: RouterState) -> RouterState:
        note = ""
        if state.get("handed_off"):
            note = "\nNote: document agent found nothing in the PDF; use tools or general knowledge instead."
        system_prompt = (
            "You are a helpful assistant with filesystem and web search tools. Use the summary "
            f"and document context only if relevant, otherwise use tools or general knowledge.{note}\n\n"
            f"Summary:\n{state['summary']}\n\nDocument context:\n{state['rag_context']}"
        )
        response = await tool_agent.ainvoke(
            {"messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": state["user_input"]}]}
        )
        state["final_answer"] = response["messages"][-1].content
        return state
    return tool_agent_node


async def build_graph():
    vector_store = build_vector_store()
    tool_agent = await build_tool_agent()

    graph = StateGraph(RouterState)
    graph.add_node("summarize", summarize_node)
    graph.add_node("retrieve", make_retrieve_node(vector_store))
    graph.add_node("router", router_node)
    graph.add_node("document_agent", document_agent_node)
    graph.add_node("tool_agent", make_tool_agent_node(tool_agent))

    graph.set_entry_point("summarize")
    graph.add_edge("summarize", "retrieve")
    graph.add_edge("retrieve", "router")
    graph.add_conditional_edges("router", route_decision, {"document_agent": "document_agent", "tool_agent": "tool_agent"})
    graph.add_conditional_edges("document_agent", confidence_decision, {"end": END, "tool_agent": "tool_agent"})
    graph.add_edge("tool_agent", END)

    return graph.compile()


async def main():
    app = await build_graph()
    summary = ""

    while True:
        user = input("Enter: ")
        if user == "404":
            break

        state: RouterState = {
            "user_input": user, "summary": summary, "rag_context": "", "route": "DOCUMENT",
            "doc_answer": None, "doc_confident": False, "final_answer": None, "handed_off": False,
        }
        result = await app.ainvoke(state)
        summary = result["summary"]

        tag = f"[{result['route']}{' -> TOOL (handoff)' if result.get('handed_off') else ''}]"
        print(tag)
        print(result["final_answer"])


if __name__ == "__main__":
    asyncio.run(main())

# .\.venv\Scripts\python.exe .\