from typing import List, Sequence
from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import END, MessageGraph

from chains import generate_chain, reflection_chain

REFLECT = "reflect"
GENERATE = "generate"


def generate_node(state: Sequence[BaseMessage]):
    return generate_chain.invoke({"messages": state})

def reflection_node(messages: Sequence[BaseMessage]) -> List[BaseMessage]:
    # Turn the last AI draft into a HumanMessage so the critic model sees a user turn
    formatted_messages = [
        HumanMessage(content=m.content) if isinstance(m, AIMessage) and i == len(messages) - 1 else m
        for i, m in enumerate(messages)
    ]
    res = reflection_chain.invoke({"messages": formatted_messages})
    return [HumanMessage(content=res.content)]

builder = MessageGraph()
builder.add_node(GENERATE, generate_node)
builder.add_node(REFLECT, reflection_node)
builder.set_entry_point(GENERATE)

def should_continue(state: List[BaseMessage]):
    if len(state) > 6:
        return END
    return REFLECT


builder.add_conditional_edges(GENERATE, should_continue, {END:END, REFLECT:REFLECT})
builder.add_edge(REFLECT, GENERATE)

graph = builder.compile()
graph.get_graph().draw_mermaid_png(output_file_path="flow.png")

if __name__ == "__main__":
    inputs = HumanMessage(
        content="""Make this tweet better
                    @LangChainAI
                newly Tool Calling feeature is seriously underrated.
                
                After a long wait, it's here making the implementation of agents across different models with function calling - super easy.

                Made a video covering their newest blog post.
        """
    )
    response = graph.invoke(inputs)