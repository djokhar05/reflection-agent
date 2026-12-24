from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_core.runnables import RunnableSequence
from langchain_ollama import ChatOllama

class GradeAnswer(BaseModel):
    binary_score: bool = Field(
        description="Answer addresses the question. 'yes' or 'no'"
    )

llm = ChatOllama(model="qwen3:1.7b")
structure_llm_grader = llm.with_structured_output(GradeAnswer)

system = """You are a grader assessing whether an answer addresses / resolves a question \n
Give a binary score 'yes' or 'no'. 'yes' means that the answer resolves the question."""

answer_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "User question: \n\n {question} \n\nLLM generation: {generation}")
    ]
)

answer_grader: RunnableSequence = answer_prompt | structure_llm_grader