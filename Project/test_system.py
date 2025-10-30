"""
Simple test script to verify the SmartHire system functionality
"""

import os
import sys
import json

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    """Test if all modules can be imported"""
    print("🧪 Testing module imports...")
    
    try:
        from genAI.parser import extract_resume_features
        print("✅ genAI.parser imported successfully")
    except Exception as e:
        print(f"❌ Error importing genAI.parser: {e}")
    
    try:
        from genAI.job_fit_predictor import job_fit_genai_predict
        print("✅ genAI.job_fit_predictor imported successfully")
    except Exception as e:
        print(f"❌ Error importing genAI.job_fit_predictor: {e}")
    
    try:
        from genAI.qa_generator import generate_interview_questions
        print("✅ genAI.qa_generator imported successfully")
    except Exception as e:
        print(f"❌ Error importing genAI.qa_generator: {e}")
    
    try:
        from answer_evaluator import evaluate_interview_answer
        print("✅ answer_evaluator imported successfully")
    except Exception as e:
        print(f"❌ Error importing answer_evaluator: {e}")
    
    try:
        from train_model.resume_score_predictor import score_predict
        print("✅ train_model.resume_score_predictor imported successfully")
    except Exception as e:
        print(f"❌ Error importing train_model.resume_score_predictor: {e}")
    
    try:
        from train_model.experience_level_predictor import experience_level_predict
        print("✅ train_model.experience_level_predictor imported successfully")
    except Exception as e:
        print(f"❌ Error importing train_model.experience_level_predictor: {e}")
    
    try:
        from utils.pdf_extractor import extract_text_from_pdf
        print("✅ utils.pdf_extractor imported successfully")
    except Exception as e:
        print(f"❌ Error importing utils.pdf_extractor: {e}")

def test_data_files():
    """Test if required data files exist"""
    print("\n📁 Testing data files...")
    
    required_files = [
        'data/job_descriptions.csv',
        'data/experience_level_training_dataset.csv',
        'data/resume_score_training_dataset.csv'
    ]
    
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"✅ {file_path} exists")
        else:
            print(f"❌ {file_path} missing")
    
    # Check resume directory
    resume_dir = 'data/resume'
    if os.path.exists(resume_dir):
        print(f"✅ {resume_dir} directory exists")
        designations = os.listdir(resume_dir)
        print(f"   Found designations: {designations}")
    else:
        print(f"❌ {resume_dir} directory missing")

def test_directories():
    """Test if required directories exist"""
    print("\n📂 Testing directories...")
    
    required_dirs = ['genAI', 'train_model', 'utils', 'output', 'model']
    
    for dir_name in required_dirs:
        if os.path.exists(dir_name):
            print(f"✅ {dir_name}/ directory exists")
        else:
            print(f"❌ {dir_name}/ directory missing")

def test_env_file():
    """Test if environment file exists"""
    print("\n🔑 Testing environment configuration...")
    
    if os.path.exists('.env'):
        print("✅ .env file exists")
    elif os.path.exists('env_template.txt'):
        print("⚠️  .env file missing, but env_template.txt exists")
        print("   Please copy env_template.txt to .env and add your Gemini API key")
    else:
        print("❌ No environment file found")

def main():
    """Run all tests"""
    print("🚀 SmartHire System Test Suite")
    print("=" * 50)
    
    test_imports()
    test_data_files()
    test_directories()
    test_env_file()
    
    print("\n" + "=" * 50)
    print("🎯 Test Summary:")
    print("If all tests passed, you can run:")
    print("1. python train_models.py  # Train ML models")
    print("2. streamlit run main.py  # Start the application")
    print("\nMake sure to:")
    print("- Add your Gemini API key to .env file")
    print("- Install dependencies: pip install -r requirements.txt")

if __name__ == "__main__":
    main()
