"""
genAI job fit predictor module for predicting job fit using Generative AI
"""

import google.generativeai as genai
import os
from dotenv import load_dotenv
import json
from utils.api_manager import configure_gemini_with_fallback

# Load environment variables
load_dotenv()

# Configure Gemini API with load balancing and fallback
configure_gemini_with_fallback()


def job_fit_genai_predict(features, job_description, job_title=""):
    """
    Predict whether a candidate is a fit for a job using Generative AI

    Args:
        features (dict): Parsed resume features
        job_description (str): Job description text
        job_title (str): Job title

    Returns:
        dict: Job fit prediction with reason
    """

    # Initialize Gemini model
    model = genai.GenerativeModel("gemini-2.5-flash")

    # Create comprehensive prompt for job fit prediction
    prompt = f"""
    Analyze the following candidate's resume features and job description to determine if the candidate is a good fit for the position.
    
    Job Title: {job_title}
    
    Job Description:
    {job_description}
    
    Candidate Resume Features:
    - Name: {features.get("full_name", "N/A")}
    - Total Experience: {features.get("total_experience_years", 0)} years
    - Education Level: {features.get("education_level", "N/A")}
    - Skills: {", ".join(features.get("skills", []))}
    - Projects: {", ".join(features.get("projects", []))}
    - Certifications: {", ".join(features.get("certifications", []))}
    - Leadership Experience: {features.get("leadership_experience", 0)} roles
    - Research Work: {"Yes" if features.get("has_research_work", 0) else "No"}
    - Education Details: {features.get("education", {})}
    
    Based on this analysis, determine if the candidate is a "Fit" or "Not Fit" for this position.
    
    Return ONLY a JSON object with the following structure:
    {{
        "job_fit": "Fit" or "Not Fit",
        "reason": "Brief explanation (2-3 sentences) of why the candidate is considered a fit or not fit"
    }}
    
    Consider the following factors:
    1. Skills alignment with job requirements
    2. Experience level appropriateness
    3. Education background relevance
    4. Project experience relevance
    5. Overall profile strength
    
    Important:
    - Return ONLY the JSON object, no additional text
    - job_fit must be exactly "Fit" or "Not Fit"
    - reason should be concise but informative
    - Be objective and fair in your assessment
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
        result = json.loads(response_text)

        # Ensure proper structure
        prediction = {
            "job_fit": str(result.get("job_fit", "Not Fit")),
            "reason": str(result.get("reason", "Unable to determine fit")),
        }

        # Validate job_fit value
        FIT_VALUE = "Fit"
        NOT_FIT_VALUE = "Not Fit"
        if prediction["job_fit"] not in [FIT_VALUE, NOT_FIT_VALUE]:
            prediction["job_fit"] = NOT_FIT_VALUE
            prediction["reason"] = "Unable to determine fit due to analysis error"

        return prediction

    except json.JSONDecodeError as e:
        print(f"JSON parsing error in job_fit_genai_predict: {e}")
        NOT_FIT_VALUE = "Not Fit"
        return {
            "job_fit": NOT_FIT_VALUE,
            "reason": "Unable to analyze candidate fit due to technical error",
        }

    except Exception as e:
        print(f"Error in job_fit_genai_predict: {e}")
        NOT_FIT_VALUE = "Not Fit"
        return {
            "job_fit": NOT_FIT_VALUE,
            "reason": "Unable to analyze candidate fit due to technical error",
        }
