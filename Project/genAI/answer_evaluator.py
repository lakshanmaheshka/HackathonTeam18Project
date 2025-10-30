"""
Thin wrapper to expose `evaluate_interview_answer` under `genAI.answer_evaluator`
so tests that import/patch this path can find the function.

Delegates to the top-level `answer_evaluator` module.
"""

from typing import Dict

# Delegate imports from top-level module
from answer_evaluator import evaluate_interview_answer as _evaluate_interview_answer


def evaluate_interview_answer(
    question_id: str,
    question_type: str,
    question_text: str,
    reference_answer: str,
    student_answer: str,
) -> Dict[str, object]:
    """
    Proxy to the top-level evaluator. Returns a dict with question_id, score, feedback.
    Keeping this wrapper ensures compatibility with tests importing genAI.answer_evaluator.
    """
    return _evaluate_interview_answer(
        question_id,
        question_type,
        question_text,
        reference_answer,
        student_answer,
    )


