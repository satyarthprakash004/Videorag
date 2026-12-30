from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from core.llm import get_llm


def build_chain(system_prompt: str):
  llm = get_llm()
  return (
    RunnablePassthrough() | RunnableLambda(lambda x: {"text": x}) | ChatPromptTemplate.from_messages([
      ("system", system_prompt),
      ("human", "{text}"),
    ]) | llm | StrOutputParser()
  )


def extract_action_items(transcript: str) -> str:
  chain = build_chain(
    "you are an expert meeting analyst. from the meeting transcript, extract all action items:\n"
    "- Task description\n"
    "- owner (who is responsible)\n"
    "- deadline (if mentioned, else write 'Not specified')\n\n"
    "format as a numbered list. if none found say 'No action items found.'"
  )
  return chain.invoke(transcript)


def extract_key_decisions(transcript: str) -> str:
  chain = build_chain(
    "you are an expert meeting analyst. from the meeting transcript "
    "extract all key decisions made. format as a numbered list. "
    "if none found say 'no key decision found'"
  )
  return chain.invoke(transcript)


def extract_questions(transcript: str) -> str:
  chain = build_chain(
    "from the meeting transcript, extract all unresolved questions "
    "or topics needing follow-up. format as a numbered list. "
    "if none found say 'no open questions found'"
  )
  return chain.invoke(transcript)