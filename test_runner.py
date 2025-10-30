"""
Simple test runner to verify the SmartHire system functionality
"""

import sys
import os

# Add Project directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "Project"))


def test_imports():
    """Test if all modules can be imported"""
    print("Testing module imports...")

    try:
        from genAI.parser import extract_resume_features

        print("✓ genAI.parser imported successfully")
    except Exception as e:
        print(f"✗ Error importing genAI.parser: {e}")
        return False

    try:
        from genAI.job_fit_predictor import job_fit_genai_predict

        print("✓ genAI.job_fit_predictor imported successfully")
    except Exception as e:
        print(f"✗ Error importing genAI.job_fit_predictor: {e}")
        return False

    try:
        from genAI.qa_generator import generate_interview_questions

        print("✓ genAI.qa_generator imported successfully")
    except Exception as e:
        print(f"✗ Error importing genAI.qa_generator: {e}")
        return False

    try:
        from answer_evaluator import evaluate_interview_answer

        print("✓ answer_evaluator imported successfully")
    except Exception as e:
        print(f"✗ Error importing answer_evaluator: {e}")
        return False

    try:
        from train_model.resume_score_predictor import score_predict

        print("✓ train_model.resume_score_predictor imported successfully")
    except Exception as e:
        print(f"✗ Error importing train_model.resume_score_predictor: {e}")
        return False

    try:
        from train_model.experience_level_predictor import experience_level_predict

        print("✓ train_model.experience_level_predictor imported successfully")
    except Exception as e:
        print(f"✗ Error importing train_model.experience_level_predictor: {e}")
        return False

    try:
        from utils.pdf_extractor import extract_text_from_pdf

        print("✓ utils.pdf_extractor imported successfully")
    except Exception as e:
        print(f"✗ Error importing utils.pdf_extractor: {e}")
        return False

    return True


def test_function_signatures():
    """Test function signatures and return types"""
    print("\nTesting function signatures...")

    try:
        from genAI.parser import extract_resume_features
        from genAI.job_fit_predictor import job_fit_genai_predict
        from genAI.qa_generator import generate_interview_questions
        from answer_evaluator import evaluate_interview_answer
        from train_model.resume_score_predictor import score_predict
        from train_model.experience_level_predictor import experience_level_predict
        from utils.pdf_extractor import extract_text_from_pdf

        # Test extract_resume_features signature
        result = extract_resume_features("Sample resume text")
        assert isinstance(result, dict), "extract_resume_features should return dict"
        assert "full_name" in result, (
            "extract_resume_features should have full_name key"
        )
        print("✓ extract_resume_features signature correct")

        # Test job_fit_genai_predict signature
        features = {"skills": ["Python"], "total_experience_years": 2}
        result = job_fit_genai_predict(features, "Job description", "Software Engineer")
        assert isinstance(result, dict), "job_fit_genai_predict should return dict"
        assert "job_fit" in result, "job_fit_genai_predict should have job_fit key"
        assert "reason" in result, "job_fit_genai_predict should have reason key"
        print("✓ job_fit_genai_predict signature correct")

        # Test generate_interview_questions signature
        result = generate_interview_questions(
            features,
            "Job description",
            "reason",
            "Mid-level",
            75.0,
            "John Doe",
            "Software Engineer",
        )
        assert isinstance(result, list), (
            "generate_interview_questions should return list"
        )
        print("✓ generate_interview_questions signature correct")

        # Test evaluate_interview_answer signature
        result = evaluate_interview_answer(
            "Q1", "concept", "Question", "Reference", "Answer"
        )
        assert isinstance(result, dict), "evaluate_interview_answer should return dict"
        assert "question_id" in result, (
            "evaluate_interview_answer should have question_id key"
        )
        assert "score" in result, "evaluate_interview_answer should have score key"
        assert "feedback" in result, (
            "evaluate_interview_answer should have feedback key"
        )
        print("✓ evaluate_interview_answer signature correct")

        # Test score_predict signature
        input_dict = {
            "total_experience_years": 3,
            "skills_count": 5,
            "certification_count": 2,
            "project_count": 3,
            "has_research_work": 0,
        }
        result = score_predict(input_dict)
        assert isinstance(result, (int, float)), "score_predict should return number"
        print("✓ score_predict signature correct")

        # Test experience_level_predict signature
        result = experience_level_predict(input_dict)
        assert isinstance(result, str), "experience_level_predict should return string"
        assert result in ["Junior", "Mid-level", "Senior"], (
            f"experience_level_predict should return valid level, got {result}"
        )
        print("✓ experience_level_predict signature correct")

        # Test extract_text_from_pdf signature
        result = extract_text_from_pdf("nonexistent.pdf")
        assert isinstance(result, str), "extract_text_from_pdf should return string"
        print("✓ extract_text_from_pdf signature correct")

        return True

    except Exception as e:
        print(f"✗ Error testing function signatures: {e}")
        return False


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
            print(f"✓ {file_path} exists")
        else:
            print(f"✗ {file_path} missing")
            all_exist = False

    # Check resume directory
    resume_dir = os.path.join(project_dir, "data/resume")
    if os.path.exists(resume_dir):
        print(f"✓ data/resume directory exists")
        designations = os.listdir(resume_dir)
        print(f"   Found designations: {designations}")
    else:
        print(f"✗ data/resume directory missing")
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
            print(f"✓ {dir_name}/ directory exists")
        else:
            print(f"✗ {dir_name}/ directory missing")
            all_exist = False

    return all_exist


def main():
    """Run all tests"""
    print("SmartHire System Test Suite")
    print("=" * 50)

    tests_passed = 0
    total_tests = 4

    if test_imports():
        tests_passed += 1

    if test_function_signatures():
        tests_passed += 1

    if test_data_files():
        tests_passed += 1

    if test_directories():
        tests_passed += 1

    print("\n" + "=" * 50)
    print(f"Test Results: {tests_passed}/{total_tests} tests passed")

    if tests_passed == total_tests:
        print("All tests passed! The system is ready to use.")
        print("\nNext steps:")
        print("1. Add your Gemini API key to Project/.env file")
        print("2. Run: python Project/train_models.py  # Train ML models")
        print("3. Run: streamlit run Project/main.py  # Start the application")
    else:
        print("Some tests failed. Please check the errors above.")

    return tests_passed == total_tests


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
