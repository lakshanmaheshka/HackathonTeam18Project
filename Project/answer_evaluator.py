"""
Answer evaluator module for evaluating interview answers using semantic similarity and Generative AI
"""

import google.generativeai as genai
import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from utils.api_manager import configure_gemini_with_fallback

# Load environment variables
load_dotenv()

# Configure Gemini API with load balancing and fallback
configure_gemini_with_fallback()

# Initialize Sentence-BERT model for semantic similarity
sbert_model = SentenceTransformer("all-MiniLM-L6-v2")


def evaluate_conceptual_answer(reference_answer: str, student_answer: str) -> tuple:
    """
    Evaluate conceptual answers using semantic similarity and Gemini feedback

    Args:
        reference_answer (str): Reference answer for the question
        student_answer (str): Student's answer

    Returns:
        tuple: (score, feedback) where score is 0-10 and feedback is a string
    """

    try:
        # Calculate semantic similarity using Sentence-BERT
        embeddings = sbert_model.encode([reference_answer, student_answer])
        similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]

        # Convert similarity to score (0-10)
        score = float(similarity * 10)

        # Generate feedback using Gemini
        model = genai.GenerativeModel("gemini-2.5-flash")

        feedback_prompt = f"""
        Evaluate the following conceptual answer and provide constructive feedback.
        
        Reference Answer: {reference_answer}
        Student Answer: {student_answer}
        
        Provide brief, constructive feedback (2-3 sentences) focusing on:
        1. What the student got right
        2. What could be improved
        3. Any missing key points
        
        Be encouraging but honest in your assessment.
        """

        feedback_response = model.generate_content(feedback_prompt)
        feedback = feedback_response.text.strip()

        return score, feedback

    except Exception as e:
        print(f"Error in evaluate_conceptual_answer: {e}")
        return 5.0, "Unable to evaluate answer due to technical error"


def evaluate_coding_answer(
    question: str, reference_answer: str, student_answer: str
) -> tuple:
    """
    Evaluate coding answers using Gemini

    Args:
        question (str): The coding question
        reference_answer (str): Reference solution
        student_answer (str): Student's code solution

    Returns:
        tuple: (score, feedback) where score is 0-10 and feedback is a string
    """

    try:
        # Initialize Gemini model
        model = genai.GenerativeModel("gemini-2.5-flash")

        evaluation_prompt = f"""
        Evaluate the following coding answer and provide a score (0-10) and feedback.
        
        Question: {question}
        
        Reference Solution: {reference_answer}
        
        Student Solution: {student_answer}
        
        Evaluate based on:
        1. Correctness of the solution
        2. Code quality and syntax
        3. Logic and approach
        4. Completeness
        
        Return your response in this exact format:
        Score: [number between 0-10]
        Feedback: [constructive feedback in 2-3 sentences]
        """

        response = model.generate_content(evaluation_prompt)
        response_text = response.text.strip()

        # Parse score and feedback from response
        lines = response_text.split("\n")
        score = 5.0  # Default score
        feedback = "Unable to evaluate code due to parsing error"

        for line in lines:
            if line.startswith("Score:"):
                try:
                    score_text = line.replace("Score:", "").strip()
                    score = float(score_text)
                    # Ensure score is between 0 and 10
                    score = max(0.0, min(10.0, score))
                except ValueError:
                    score = 5.0
            elif line.startswith("Feedback:"):
                feedback = line.replace("Feedback:", "").strip()

        return score, feedback

    except Exception as e:
        print(f"Error in evaluate_coding_answer: {e}")
        return 5.0, "Unable to evaluate code due to technical error"


def evaluate_interview_answer(
    question_id: str,
    question_type: str,
    question_text: str,
    reference_answer: str,
    student_answer: str,
) -> dict:
    """
    Master evaluation function that calls appropriate evaluation method based on question type

    Args:
        question_id (str): Unique identifier for the question
        question_type (str): Type of question ("concept" or "code")
        question_text (str): The question text
        reference_answer (str): Reference answer
        student_answer (str): Student's answer

    Returns:
        dict: Evaluation result with question_id, score, and feedback
    """

    try:
        if question_type.lower() == "concept":
            score, feedback = evaluate_conceptual_answer(
                reference_answer, student_answer
            )
        elif question_type.lower() == "code":
            score, feedback = evaluate_coding_answer(
                question_text, reference_answer, student_answer
            )
        else:
            # Default to conceptual evaluation
            score, feedback = evaluate_conceptual_answer(
                reference_answer, student_answer
            )

        return {
            "question_id": str(question_id),
            "score": float(score),
            "feedback": str(feedback),
        }

    except Exception as e:
        print(f"Error in evaluate_interview_answer: {e}")
        return {
            "question_id": str(question_id),
            "score": 5.0,
            "feedback": "Unable to evaluate answer due to technical error",
        }
