import os
import importlib
import inspect
import pytest
from unittest.mock import patch

def test_module_and_function_existence():
    module_paths = {
        "main": "main",
        "parser": "genAI.parser",
        "job_fit": "genAI.job_fit_predictor",
        "qa_gen": "genAI.qa_generator",
        "evaluator": "genAI.answer_evaluator",
        "score_model": "train_model.resume_score_predictor",
        "exp_model": "train_model.experience_level_estimator",
        "extractor": "utils.pdf_extractor"
    }

    expected_functions = {
        "parser": ["extract_resume_features"],
        "job_fit": ["job_fit_genai_predict"],
        "qa_gen": ["generate_interview_questions"],
        "evaluator": ["evaluate_interview_answer"],
        "score_model": ["clean_data", "train_model", "score_predict"],
        "exp_model": ["clean_data", "train_model", "experience_level_predict"],
        "extractor": ["extract_text_from_pdf"]
    }

    for name, module_path in module_paths.items():
        module = importlib.import_module(module_path)
        assert module is not None, f"Module {module_path} not found."

        if name in expected_functions:
            funcs = [f[0] for f in inspect.getmembers(module, inspect.isfunction)]
            for func in expected_functions[name]:
                assert func in funcs, f"{func} not found in {module_path}"

@patch("genAI.parser.extract_resume_features")
@patch("genAI.job_fit_predictor.job_fit_genai_predict")
@patch("genAI.qa_generator.generate_interview_questions")
@patch("genAI.answer_evaluator.evaluate_interview_answer")
def test_genai_modules(mock_eval, mock_qa, mock_fit, mock_parser):
    mock_parser.return_value = {
        "skills_count": 5,
        "certification_count": 2,
        "has_research_work": 1,
        "project_count": 3
    }
    mock_fit.return_value = {
        "job_fit": "Yes",
        "reason": "Matches the required skills"
    }
    mock_qa.return_value = [{"question": "Explain OOP"}]
    mock_eval.return_value = {"gemini_score": 8, "feedback": "Well explained"}

    from genAI.parser import extract_resume_features
    from genAI.job_fit_predictor import job_fit_genai_predict
    from genAI.qa_generator import generate_interview_questions
    from genAI.answer_evaluator import evaluate_interview_answer

    assert isinstance(extract_resume_features("text"), dict)
    assert "job_fit" in job_fit_genai_predict({}, "JD", "Role")
    assert isinstance(generate_interview_questions({}, "JD", "reason"), list)
    assert "gemini_score" in evaluate_interview_answer("Q1", "concept", "What is OOP?", "Ans")


def test_ml_model_predict():
    import train_model.experience_level_estimator as exp
    import train_model.resume_score_predictor as score

    input_dict = {
        "total_experience_years": 3,
        "skills_list": "Python, SQL, Pandas, Machine Learning",
        "skills_count": 4,
        "certification_count": 2,
        "project_count": 1,
        "has_research_work": 0
    }

    result1 = exp.experience_level_predict(input_dict)
    assert result1 in ["Junior", "Mid", "Senior"]

    result2 = score.score_predict(input_dict)
    assert isinstance(result2, (int, float))

def test_streamlit_ui():
    with open("main.py", "r", encoding="utf-8") as f:
        code = f.read()

    required_tabs = ["Resume & Fit", "Interview QA Session", "Scoreboard"]
    for tab in required_tabs:
        assert tab in code, f"Tab label not found in source code: {tab}"
