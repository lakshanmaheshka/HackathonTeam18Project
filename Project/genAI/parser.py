"""
genAI parser module for extracting resume features using Generative AI
"""

import google.generativeai as genai
import os
from dotenv import load_dotenv
import json
import re
from utils.api_manager import configure_gemini_with_fallback

# Load environment variables
load_dotenv()

# Configure Gemini API with load balancing and fallback
configure_gemini_with_fallback()


def extract_resume_features(text: str) -> dict:
    """
    Extract structured features from resume text using Generative AI

    Args:
        text (str): Raw resume text extracted from PDF

    Returns:
        dict: Structured resume features with required fields
    """

    # Initialize Gemini model
    model = genai.GenerativeModel("gemini-2.5-flash")

    # Create comprehensive prompt for feature extraction
    prompt = f"""
    Analyze the following resume text and extract the following information in JSON format. 
    If any information is not available, use "None" for strings, 0 for numbers, and [] for lists.
    
    Resume Text:
    {text}
    
    Extract the following information and return ONLY a valid JSON object:
    {{
        "full_name": "extract the full name",
        "email": "extract email address",
        "phone": "extract phone number",
        "education": {{
            "degree": "extract degree (e.g., Bachelor's, Master's)",
            "major": "extract field of study",
            "university": "extract university name",
            "start_date": "extract start date",
            "end_date": "extract end date",
            "grade": "extract GPA or grade"
        }},
        "total_experience_years": "calculate total years of experience as float",
        "education_level": "determine education level (High School, Bachelor's, Master's, PhD)",
        "leadership_experience": "count leadership roles/positions as integer",
        "has_research_work": "1 if research experience exists, 0 otherwise",
        "skills": ["list all technical skills"],
        "projects": ["list all projects mentioned"],
        "certifications": ["list all certifications"]
    }}
    
    Important:
    - Return ONLY the JSON object, no additional text
    - Ensure all fields are present
    - Use proper JSON formatting
    - Calculate total_experience_years as a float
    - Count leadership_experience as integer
    - has_research_work should be 0 or 1
    """

    try:
        # Generate response from Gemini
        response = model.generate_content(prompt)

        # Extract JSON from response
        response_text = response.text.strip()

        # Clean the response to extract JSON
        if response_text.startswith("```json"):
            response_text = response_text[7:]
        if response_text.endswith("```"):
            response_text = response_text[:-3]

        # Parse JSON
        features = json.loads(response_text)

        # Ensure all required fields are present with proper types
        result = {
            "full_name": str(features.get("full_name", "None")),
            "email": str(features.get("email", "None")),
            "phone": str(features.get("phone", "None")),
            "education": {
                "degree": str(features.get("education", {}).get("degree", "None")),
                "major": str(features.get("education", {}).get("major", "None")),
                "university": str(
                    features.get("education", {}).get("university", "None")
                ),
                "start_date": str(
                    features.get("education", {}).get("start_date", "None")
                ),
                "end_date": str(features.get("education", {}).get("end_date", "None")),
                "grade": str(features.get("education", {}).get("grade", "None")),
            },
            "total_experience_years": float(
                features.get("total_experience_years", 0.0)
            ),
            "education_level": str(features.get("education_level", "None")),
            "leadership_experience": int(features.get("leadership_experience", 0)),
            "has_research_work": int(features.get("has_research_work", 0)),
            "skills": list(features.get("skills", [])),
            "projects": list(features.get("projects", [])),
            "certifications": list(features.get("certifications", [])),
        }

        return result

    except json.JSONDecodeError as e:
        print(f"JSON parsing error: {e}")
        # Return default structure if JSON parsing fails
        return {
            "full_name": "None",
            "email": "None",
            "phone": "None",
            "education": {
                "degree": "None",
                "major": "None",
                "university": "None",
                "start_date": "None",
                "end_date": "None",
                "grade": "None",
            },
            "total_experience_years": 0.0,
            "education_level": "None",
            "leadership_experience": 0,
            "has_research_work": 0,
            "skills": [],
            "projects": [],
            "certifications": [],
        }

    except Exception as e:
        print(f"Error in extract_resume_features: {e}")
        # Return default structure on any error
        return {
            "full_name": "None",
            "email": "None",
            "phone": "None",
            "education": {
                "degree": "None",
                "major": "None",
                "university": "None",
                "start_date": "None",
                "end_date": "None",
                "grade": "None",
            },
            "total_experience_years": 0.0,
            "education_level": "None",
            "leadership_experience": 0,
            "has_research_work": 0,
            "skills": [],
            "projects": [],
            "certifications": [],
        }
