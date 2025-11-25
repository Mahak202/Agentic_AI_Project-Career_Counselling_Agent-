# tools/interview_questions.py

from langchain.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from models.prompts import get_llm


@tool
def interview_question_generator(
    role: str,
    difficulty: str = "junior",
    num_questions: int = 10,
    include_behavioral: bool = True,
    include_technical: bool = True,
) -> str:
    """
    Generate interview questions.
    role: e.g., 'Data Analyst', 'Software Engineer'.
    difficulty: 'junior', 'mid', or 'senior'.
    num_questions: total number of questions to generate.
    include_behavioral: include behavioral questions if True.
    include_technical: include technical questions if True.
    """
    llm = get_llm()
    template = """
You are an interview coach.

Role: {role}
Difficulty: {difficulty}
Total questions requested: {num_questions}
Include technical: {include_technical}
Include behavioral: {include_behavioral}

Generate a list of interview questions.

For each question:
- Start with "Technical:" or "Behavioral:".
- Optionally add a short hint or what the interviewer is looking for.

Try to balance types according to the flags.
"""
    prompt = ChatPromptTemplate.from_template(template)
    response = (prompt | llm).invoke(
        {
            "role": role,
            "difficulty": difficulty,
            "num_questions": num_questions,
            "include_behavioral": include_behavioral,
            "include_technical": include_technical,
        }
    )
    return response.content
