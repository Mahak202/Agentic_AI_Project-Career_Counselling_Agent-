# tools/skills_gap.py

from langchain.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from models.prompts import get_llm


@tool
def skills_gap_analyzer(
    user_skills: str,
    target_role: str,
    job_description: str = ""
) -> str:
    """
    Compare user skills against target job requirements and suggest a learning path.
    user_skills: comma-separated or free-text skills.
    target_role: e.g., 'Data Analyst', 'Software Engineer'.
    job_description: optional job description text.
    """
    llm = get_llm()
    template = """
You are a career counselor.

User skills:
{user_skills}

Target role:
{target_role}

Job description (optional):
{job_description}

1. List key required skills (technical + soft) for this role.
2. Mark which of these skills the user already has.
3. Highlight missing or weak skills (skills gap).
4. Suggest a realistic 3–6 month learning path:
   - learning phases
   - topics to cover
   - example projects
   - suggested resources (generic, no links required).

Use clear headings and bullet points.
"""
    prompt = ChatPromptTemplate.from_template(template)
    response = (prompt | llm).invoke(
        {
            "user_skills": user_skills,
            "target_role": target_role,
            "job_description": job_description,
        }
    )
    return response.content
