from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama

class RouteQuery(BaseModel):
    """Route a user query to the most relevant datasource."""

    datasource: Literal["vectorstore", "websearch"] = Field(
        ...,
        description="Given a user question, choose to route it to webserach or a vectorstore."
    )

llm = ChatOllama(model="qwen3:1.7b")
structure_llm_router = llm.with_structured_output(RouteQuery)

system = """You are an expert at routing a user question to a vectore store or web serach.
The vectorestore contains documents related to agents, prompt engineering, and aversarial attacks.
Use the vectorstoer for questions on these topics. For all else, use web search."""
route_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "{question}")
    ]
)

question_router = route_prompt | structure_llm_router