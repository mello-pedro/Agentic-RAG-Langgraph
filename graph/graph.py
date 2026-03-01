import os
from langchain_core.tools.retriever import create_retriever_tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph import MessagesState
from langgraph.prebuilt import ToolNode, tools_condition

from configs.config import llm, vector_store

def _build_retriever_tool():
    """Create the retriever tool from the existing vector store."""
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    return create_retriever_tool(
        retriever=retriever,
        name="retrieve_tool",
        description="Retrieve some information from this WORK. If you don't found the information on the document only answer user question with: 'I dont know.' If the user asks questions about anything else, always answer with: 'I dont know.' Always provide the source of the information to the user, for example: 'A idade média dos cotistas é de 32 anos. Trecho do documento onde essa informação aparece: “A idade média dos cotistas é de 32 anos, consideravelmente mais jovens que a média de 52 anos dos demais servidores estatutários considerando toda as categorias de raça/cor.”'." ,
    )

def build_graph():
    """Build the LangGraph workflow."""
    retriever_tool = _build_retriever_tool()
    llm_with_tool = llm.bind_tools([retriever_tool])

    def assistant(state: MessagesState):
        return {"messages": [llm_with_tool.invoke(state["messages"])]}

    workflow = StateGraph(MessagesState)

    workflow.add_node("assistant", assistant)
    workflow.add_node("tools", ToolNode([retriever_tool]))

    workflow.add_edge(START, "assistant")
    workflow.add_conditional_edges(
        "assistant",
        tools_condition,
    )
    workflow.add_edge("tools", "assistant")

    return workflow.compile()
