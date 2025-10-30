"""
Simple test runner to verify the SmartHire system structure and basic functionality
"""

import sys
import os
import importlib.util


def test_file_structure():
    """Test if all required files exist"""
    print("Testing file structure...")

    project_dir = os.path.join(os.path.dirname(__file__), "Project")
    required_files = [
        "genAI/__init__.py",
        "genAI/parser.py",
        "genAI/job_fit_predictor.py",
        "genAI/qa_generator.py",
        "answer_evaluator.py",
        "train_model/__init__.py",
        "train_model/resume_score_predictor.py",
        "train_model/experience_level_predictor.py",
        "utils/__init__.py",
        "utils/pdf_extractor.py",
        "main.py",
        "train_models.py",
        "requirements.txt",
        "README.md",
    ]

    all_exist = True
    for file_path in required_files:
        full_path = os.path.join(project_dir, file_path)
        if os.path.exists(full_path):
            print(f"[OK] {file_path} exists")
        else:
            print(f"[FAIL] {file_path} missing")
            all_exist = False

    return all_exist


def test_data_files():
    """Test if required data files exist"""
    print("\nTesting data files...")

    project_dir = os.path.join(os.path.dirname(__file__), "Project")
    required_files = [
        "data/job_descriptions.csv",
        "data/experience_level_training_dataset.csv",
        "data/resume_score_training_dataset.csv",
    ]

    all_exist = True
    for file_path in required_files:
        full_path = os.path.join(project_dir, file_path)
        if os.path.exists(full_path):
            print(f"[OK] {file_path} exists")
        else:
            print(f"[FAIL] {file_path} missing")
            all_exist = False

    # Check resume directory
    resume_dir = os.path.join(project_dir, "data/resume")
    if os.path.exists(resume_dir):
        print(f"[OK] data/resume directory exists")
        designations = os.listdir(resume_dir)
        print(f"   Found designations: {designations}")
    else:
        print(f"[FAIL] data/resume directory missing")
        all_exist = False

    return all_exist


def test_directories():
    """Test if required directories exist"""
    print("\nTesting directories...")

    project_dir = os.path.join(os.path.dirname(__file__), "Project")
    required_dirs = ["genAI", "train_model", "utils", "output", "model"]

    all_exist = True
    for dir_name in required_dirs:
        dir_path = os.path.join(project_dir, dir_name)
        if os.path.exists(dir_path):
            print(f"[OK] {dir_name}/ directory exists")
        else:
            print(f"[FAIL] {dir_name}/ directory missing")
            all_exist = False

    return all_exist


def test_function_signatures():
    """Test function signatures by reading source code"""
    print("\nTesting function signatures...")

    project_dir = os.path.join(os.path.dirname(__file__), "Project")

    # Test genAI/parser.py
    parser_file = os.path.join(project_dir, "genAI/parser.py")
    if os.path.exists(parser_file):
        with open(parser_file, "r", encoding="utf-8") as f:
            content = f.read()
            if "def extract_resume_features(text: str) -> dict:" in content:
                print("[OK] extract_resume_features signature found")
            else:
                print("[FAIL] extract_resume_features signature not found")
                return False

    # Test genAI/job_fit_predictor.py
    job_fit_file = os.path.join(project_dir, "genAI/job_fit_predictor.py")
    if os.path.exists(job_fit_file):
        with open(job_fit_file, "r", encoding="utf-8") as f:
            content = f.read()
            if (
                'def job_fit_genai_predict(features, job_description, job_title=""):'
                in content
            ):
                print("[OK] job_fit_genai_predict signature found")
            else:
                print("[FAIL] job_fit_genai_predict signature not found")
                return False

    # Test genAI/qa_generator.py
    qa_file = os.path.join(project_dir, "genAI/qa_generator.py")
    if os.path.exists(qa_file):
        with open(qa_file, "r", encoding="utf-8") as f:
            content = f.read()
            if (
                "def generate_interview_questions(" in content
                and "resume_features: dict" in content
            ):
                print("[OK] generate_interview_questions signature found")
            else:
                print("[FAIL] generate_interview_questions signature not found")
                return False

    # Test answer_evaluator.py
    eval_file = os.path.join(project_dir, "answer_evaluator.py")
    if os.path.exists(eval_file):
        with open(eval_file, "r", encoding="utf-8") as f:
            content = f.read()
            if "def evaluate_interview_answer(" in content:
                print("[OK] evaluate_interview_answer signature found")
            else:
                print("[FAIL] evaluate_interview_answer signature not found")
                return False

    # Test train_model modules
    score_file = os.path.join(project_dir, "train_model/resume_score_predictor.py")
    if os.path.exists(score_file):
        with open(score_file, "r", encoding="utf-8") as f:
            content = f.read()
            if "def score_predict(input_dict: dict) -> float:" in content:
                print("[OK] score_predict signature found")
            else:
                print("[FAIL] score_predict signature not found")
                return False

    exp_file = os.path.join(project_dir, "train_model/experience_level_predictor.py")
    if os.path.exists(exp_file):
        with open(exp_file, "r", encoding="utf-8") as f:
            content = f.read()
            if "def experience_level_predict(input_dict: dict) -> str" in content:
                print("[OK] experience_level_predict signature found")
            else:
                print("[FAIL] experience_level_predict signature not found")
                return False

    # Test utils/pdf_extractor.py
    pdf_file = os.path.join(project_dir, "utils/pdf_extractor.py")
    if os.path.exists(pdf_file):
        with open(pdf_file, "r", encoding="utf-8") as f:
            content = f.read()
            if "def extract_text_from_pdf(pdf_path: str) -> str:" in content:
                print("[OK] extract_text_from_pdf signature found")
            else:
                print("[FAIL] extract_text_from_pdf signature not found")
                return False

    return True


def test_streamlit_ui():
    """Test if Streamlit UI has required components"""
    print("\nTesting Streamlit UI...")

    project_dir = os.path.join(os.path.dirname(__file__), "Project")
    main_file = os.path.join(project_dir, "main.py")

    if os.path.exists(main_file):
        with open(main_file, "r", encoding="utf-8") as f:
            content = f.read()

            required_tabs = ["Resume & Fit", "Interview QA Session", "Scoreboard"]
            all_tabs_found = True
            for tab in required_tabs:
                if tab in content:
                    print(f"[OK] Tab '{tab}' found in main.py")
                else:
                    print(f"[FAIL] Tab '{tab}' not found in main.py")
                    all_tabs_found = False

            # Check for key imports
            if "import streamlit as st" in content:
                print("[OK] Streamlit import found")
            else:
                print("[FAIL] Streamlit import not found")
                all_tabs_found = False

            return all_tabs_found
    else:
        print("[FAIL] main.py not found")
        return False


def main():
    """Run all tests"""
    print("SmartHire System Test Suite")
    print("=" * 50)

    tests_passed = 0
    total_tests = 5

    if test_file_structure():
        tests_passed += 1

    if test_data_files():
        tests_passed += 1

    if test_directories():
        tests_passed += 1

    if test_function_signatures():
        tests_passed += 1

    if test_streamlit_ui():
        tests_passed += 1

    print("\n" + "=" * 50)
    print(f"Test Results: {tests_passed}/{total_tests} tests passed")

    if tests_passed == total_tests:
        print("All tests passed! The system structure is correct.")
        print("\nNext steps:")
        print("1. Install dependencies: pip install -r Project/requirements.txt")
        print("2. Add your Gemini API key to Project/.env file")
        print("3. Run: python Project/train_models.py  # Train ML models")
        print("4. Run: streamlit run Project/main.py  # Start the application")
    else:
        print("Some tests failed. Please check the errors above.")

    return tests_passed == total_tests


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
