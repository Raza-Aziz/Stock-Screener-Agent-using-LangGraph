from typing import Annotated
from langgraph.graph import START, END, StateGraph
from langgraph.graph.message import MessagesState
from langgraph.checkpoint.memory import InMemorySaver
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from colorama import Fore
from dotenv import load_dotenv
import os
from tool import simple_screener
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

# Create LLM
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0, 
)
tools = [simple_screener]
llm_with_tools = llm.bind_tools(tools)

# Create State
# If defining a custom state, then need, 
# else, using MessagesState

# Build LLM node
def chatbot(state: MessagesState):
    return {'messages': [llm_with_tools.invoke(state['messages'])]}

# Build Graph
graph_builder = StateGraph(MessagesState)
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_node("tools", ToolNode(tools))
graph_builder.add_edge(START, "chatbot")
graph_builder.add_conditional_edges('chatbot', tools_condition)
graph_builder.add_edge("tools", "chatbot")

memory = InMemorySaver()

graph = graph_builder.compile(checkpointer=memory)

with open('graph.png', 'wb') as f:
    f.write(graph.get_graph().draw_mermaid_png())

# Build call loop and run graph
if __name__ == "__main__":
    while True:
        config = {"configurable": {"thread_id": "3"}}
        prompt = input("Your prompt: ")
        
        result = graph.invoke({"messages": [HumanMessage(content=prompt)]}, config)
        print(Fore.LIGHTYELLOW_EX + result['messages'][-1].content + Fore.RESET)
        
