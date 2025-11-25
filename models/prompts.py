# models/prompts.py

from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


def get_llm(model_name: str = "llama3.2", temperature: float = 0.2):
    """
    Returns an Ollama Chat model.
    Make sure `ollama serve` is running and the model is pulled locally.
    """
    return ChatOllama(
        model=model_name,
        temperature=temperature,
    )


def get_agent_prompt() -> ChatPromptTemplate:
    """
    Prompt for the tool-calling career counseling agent.
    """
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "You are a helpful Career Counseling Agent. "
                    "You assist with skills gap analysis, resume feedback, salary estimation, "
                    "and interview preparation.\n\n"
                    "You have access to tools. Decide when to call them based on the user's "
                    "request. When a tool is appropriate, call it; otherwise, answer directly.\n\n"
                    "If the user is vague, make reasonable assumptions and explain them briefly."
                ),
            ),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
            # Needed by LangChain's tool-calling agent
            MessagesPlaceholder("agent_scratchpad"),
        ]
    )
