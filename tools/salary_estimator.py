# tools/salary_estimator.py

from langchain.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from models.prompts import get_llm


@tool
def salary_estimator(
    job_title: str,
    location: str,
    years_experience: float
) -> str:
    """
    Provide a rough salary range for a role.
    job_title: e.g., 'Data Analyst'.
    location: city + country/state.
    years_experience: numeric years of experience.
    """
    llm = get_llm()
    template = """
You are a cautious salary estimator.

Job title: {job_title}
Location: {location}
Years of experience: {years_experience}

1. Give a realistic annual base salary range in local currency.
2. Explain key factors influencing this range (cost of living, company size, skills, etc.).
3. Offer 3–5 tips for negotiating salary or improving offers.

IMPORTANT:
- Clearly mention that this is only a rough estimate, not an exact or guaranteed salary.
"""
    prompt = ChatPromptTemplate.from_template(template)
    response = (prompt | llm).invoke(
        {
            "job_title": job_title,
            "location": location,
            "years_experience": years_experience,
        }
    )
    return response.content
