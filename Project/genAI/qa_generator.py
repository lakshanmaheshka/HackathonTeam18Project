"""
genAI QA generator module for generating interview questions using Generative AI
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


def generate_interview_questions(
    resume_features: dict,
    job_description: str,
    job_fit_reason: str,
    experience_level: str,
    resume_score: float,
    student_name: str,
    job_title: str,
):
    """
    Generate interview questions tailored to candidate's profile using Generative AI

    Args:
        resume_features (dict): Parsed resume features
        job_description (str): Job description text
        job_fit_reason (str): Reason for job fit assessment
        experience_level (str): Candidate's experience level
        resume_score (float): Resume quality score
        student_name (str): Candidate's name
        job_title (str): Job title

    Returns:
        list: List of interview questions with reference answers
    """

    # Initialize Gemini model
    model = genai.GenerativeModel("gemini-2.5-flash")

    # Create comprehensive prompt for question generation
    prompt = f"""
    Generate 5 interview questions for the following candidate profile. Create 3 conceptual questions and 2 coding questions.
    
    Candidate Information:
    - Name: {student_name}
    - Job Title: {job_title}
    - Experience Level: {experience_level}
    - Resume Score: {resume_score}/10
    - Job Fit Reason: {job_fit_reason}
    
    Candidate Skills: {", ".join(resume_features.get("skills", []))}
    Candidate Projects: {", ".join(resume_features.get("projects", []))}
    Candidate Experience: {resume_features.get("total_experience_years", 0)} years
    
    Job Description:
    {job_description}
    
    Generate questions based on:
    1. The job requirements and skills needed
    2. The candidate's experience level ({experience_level})
    3. The candidate's technical skills and projects
    4. If resume score is low or job fit indicates gaps, focus on fundamentals
    
    Return ONLY a JSON array with exactly 5 questions in this format:
    [
        {{
            "id": "Q1",
            "type": "concept",
            "question": "Conceptual question text",
            "reference_answer": "Expected answer for the question"
        }},
        {{
            "id": "Q2", 
            "type": "concept",
            "question": "Another conceptual question",
            "reference_answer": "Expected answer"
        }},
        {{
            "id": "Q3",
            "type": "concept", 
            "question": "Third conceptual question",
            "reference_answer": "Expected answer"
        }},
        {{
            "id": "Q4",
            "type": "code",
            "question": "Coding question/problem",
            "reference_answer": "Code solution or approach"
        }},
        {{
            "id": "Q5",
            "type": "code",
            "question": "Another coding question",
            "reference_answer": "Code solution or approach"
        }}
    ]
    
    Guidelines:
    - Questions should be appropriate for {experience_level} level
    - Conceptual questions should test understanding of key concepts
    - Coding questions should be practical and relevant to the job
    - Reference answers should be comprehensive but concise
    - Questions should align with the job requirements
    - If candidate has gaps, include fundamental questions
    - Return ONLY the JSON array, no additional text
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
        questions = json.loads(response_text)

        # Validate and ensure proper structure
        validated_questions = []
        for i, q in enumerate(questions):
            if isinstance(q, dict) and all(
                key in q for key in ["id", "type", "question", "reference_answer"]
            ):
                validated_questions.append(
                    {
                        "id": str(q.get("id", f"Q{i + 1}")),
                        "type": str(q.get("type", "concept")),
                        "question": str(q.get("question", "")),
                        "reference_answer": str(q.get("reference_answer", "")),
                    }
                )

        # Ensure we have exactly 5 questions
        if len(validated_questions) < 5:
            # Add default questions if needed
            default_questions = [
                {
                    "id": "Q1",
                    "type": "concept",
                    "question": "What are the key principles of object-oriented programming?",
                    "reference_answer": "Encapsulation, Inheritance, Polymorphism, and Abstraction are the four key principles of OOP.",
                },
                {
                    "id": "Q2",
                    "type": "concept",
                    "question": "Explain the difference between SQL and NoSQL databases.",
                    "reference_answer": "SQL databases are relational with structured schemas, while NoSQL databases are non-relational and flexible.",
                },
                {
                    "id": "Q3",
                    "type": "concept",
                    "question": "What is version control and why is it important?",
                    "reference_answer": "Version control tracks changes to code over time, enabling collaboration and rollback capabilities.",
                },
                {
                    "id": "Q4",
                    "type": "code",
                    "question": "Write a function to find the maximum element in an array.",
                    "reference_answer": "def find_max(arr): return max(arr) if arr else None",
                },
                {
                    "id": "Q5",
                    "type": "code",
                    "question": "Write a function to reverse a string.",
                    "reference_answer": "def reverse_string(s): return s[::-1]",
                },
            ]

            # Fill missing questions with defaults
            for i in range(len(validated_questions), 5):
                validated_questions.append(default_questions[i])

        return validated_questions[:5]  # Return exactly 5 questions

    except json.JSONDecodeError as e:
        print(f"JSON parsing error in generate_interview_questions: {e}")
        # Default questions constants
        DEFAULT_QUESTIONS = [
            {
                "id": "Q1",
                "type": "concept",
                "question": "What are the key principles of object-oriented programming?",
                "reference_answer": "Encapsulation, Inheritance, Polymorphism, and Abstraction are the four key principles of OOP.",
            },
            {
                "id": "Q2",
                "type": "concept",
                "question": "Explain the difference between SQL and NoSQL databases.",
                "reference_answer": "SQL databases are relational with structured schemas, while NoSQL databases are non-relational and flexible.",
            },
            {
                "id": "Q3",
                "type": "concept",
                "question": "What is version control and why is it important?",
                "reference_answer": "Version control tracks changes to code over time, enabling collaboration and rollback capabilities.",
            },
            {
                "id": "Q4",
                "type": "code",
                "question": "Write a function to find the maximum element in an array.",
                "reference_answer": "def find_max(arr): return max(arr) if arr else None",
            },
            {
                "id": "Q5",
                "type": "code",
                "question": "Write a function to reverse a string.",
                "reference_answer": "def reverse_string(s): return s[::-1]",
            },
        ]

        # Return default questions on parsing error
        return DEFAULT_QUESTIONS

    except Exception as e:
        print(f"Error in generate_interview_questions: {e}")
        # Return default questions on any error
        DEFAULT_QUESTIONS = [
            {
                "id": "Q1",
                "type": "concept",
                "question": "What are the key principles of object-oriented programming?",
                "reference_answer": "Encapsulation, Inheritance, Polymorphism, and Abstraction are the four key principles of OOP.",
            },
            {
                "id": "Q2",
                "type": "concept",
                "question": "Explain the difference between SQL and NoSQL databases.",
                "reference_answer": "SQL databases are relational with structured schemas, while NoSQL databases are non-relational and flexible.",
            },
            {
                "id": "Q3",
                "type": "concept",
                "question": "What is version control and why is it important?",
                "reference_answer": "Version control tracks changes to code over time, enabling collaboration and rollback capabilities.",
            },
            {
                "id": "Q4",
                "type": "code",
                "question": "Write a function to find the maximum element in an array.",
                "reference_answer": "def find_max(arr): return max(arr) if arr else None",
            },
            {
                "id": "Q5",
                "type": "code",
                "question": "Write a function to reverse a string.",
                "reference_answer": "def reverse_string(s): return s[::-1]",
            },
        ]
        return DEFAULT_QUESTIONS
