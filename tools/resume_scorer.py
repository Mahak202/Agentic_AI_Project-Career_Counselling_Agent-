# tools/resume_scorer.py

from langchain.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from models.prompts import get_llm


@tool
def resume_scorer(resume_text: str) -> str:
    """
    Evaluate a resume and return:
    - A score out of 10
    - Strengths
    - Actionable improvements
    - Useful keywords
    resume_text: full text of the resume.
    """
    llm = get_llm()
    template = """
You are an expert resume reviewer for tech and analytics roles.

Resume:
{resume_text}

Tasks:
1. Give an overall score out of 10 (integer) based on clarity, structure, impact, and relevance.
2. List 3–7 strengths.
3. List 3–7 specific, actionable improvement suggestions.
4. Suggest 5–10 relevant keywords (for ATS) based on common industry expectations.

Format your answer exactly like:

Score: X/10

Strengths:
- ...

Improvements:
- ...

Suggested Keywords:
- ...
"""
    prompt = ChatPromptTemplate.from_template(template)
    response = (prompt | llm).invoke({"resume_text": resume_text})
    return response.content
