import streamlit as st

from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables import RunnablePassthrough

# Import tools
from tools.skills_gap import skills_gap_analyzer
from tools.resume_scorer import resume_scorer
from tools.salary_estimator import salary_estimator
from tools.interview_questions import interview_question_generator


# --------------------------------------------------
# Build LLM
# --------------------------------------------------
def get_llm(model_name, temperature):
    return ChatOllama(model=model_name, temperature=temperature)


# --------------------------------------------------
# Build Modern LCEL Agent + Memory
# --------------------------------------------------
def build_agent(model_name, temperature):
    llm = get_llm(model_name, temperature)

    # Modern LangChain memory replacement
    memory = ChatMessageHistory()

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system",
             "You are a helpful Career Counseling AI assistant. "
             "You help with career guidance, resumes, salary, skills, and interviews."),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}")
        ]
    )

    # Runnable pipeline with memory injection
    agent = (
        RunnablePassthrough.assign(
            chat_history=lambda _: memory.messages
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    return agent, memory


# --------------------------------------------------
# Streamlit App UI
# --------------------------------------------------
st.set_page_config(page_title="Career Counseling Agent", page_icon="💼")
st.title("💼 Career Counseling Agent")

# Sidebar
model_name = st.sidebar.text_input("Model Name", "llama3.2")
temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.2)

# Initialize agent
if "agent" not in st.session_state:
    st.session_state.agent, st.session_state.memory = build_agent(model_name, temperature)

if "messages" not in st.session_state:
    st.session_state.messages = []


# Show history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# User Input
user_input = st.chat_input("Ask anything: skills, resume, salary, interviews…")

if user_input:
    # Display user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    # Model Response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            output = st.session_state.agent.invoke({"input": user_input})
            st.write(output)

    # Save output to chat history + memory
    st.session_state.messages.append({"role": "assistant", "content": output})
    st.session_state.memory.add_user_message(user_input)
    st.session_state.memory.add_ai_message(output)
