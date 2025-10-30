# SmartHire: Generative AI for Streamlined Job Fit and Interview Evaluation

## Overview

SmartHire is a comprehensive AI-powered interview evaluation system that assists in analyzing resumes, predicting job fit, generating interview questions, and evaluating interview answers. The system leverages Generative AI models (Google Gemini) and machine learning to streamline the hiring process.

## Features

### 🎯 Core Functionalities

1. **Resume Analysis**
   - Extract features from uploaded resumes using Generative AI
   - Parse structured information (skills, experience, education, projects, certifications)
   - Match resume features against job descriptions

2. **Job Fit Prediction**
   - Predict whether a candidate is a "Fit" or "Not Fit" for a job role
   - Provide detailed reasoning for the assessment
   - Use Generative AI for intelligent matching

3. **Interview Question Generation**
   - Automatically generate 5 tailored interview questions
   - Mix of conceptual (3) and coding (2) questions
   - Questions adapted to candidate's experience level and job requirements

4. **Interview Answer Evaluation**
   - Evaluate conceptual answers using semantic similarity (Sentence-BERT)
   - Evaluate coding answers using Generative AI
   - Provide detailed feedback and scoring (0-10 scale)

5. **Machine Learning Models**
   - Resume quality score prediction
   - Experience level classification (Junior/Mid-level/Senior)

6. **Interactive UI**
   - Streamlit-based web interface
   - Three main tabs: Resume & Fit, Interview QA Session, Scoreboard
   - Real-time analysis and evaluation

### 📊 Additional Features

- **Interview Readiness Radar Chart**: Visual representation of candidate's strengths
- **Scoreboard**: Track and compare candidate performance across job roles
- **Persistent Data Storage**: Save candidate data and interview results
- **Job Role Filtering**: Filter scoreboard by specific job roles

## Installation

### Prerequisites

- Python 3.8 or higher
- Google Gemini API key

### Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd Project
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**
   - Copy `env_template.txt` to `.env`
   - Add your Google Gemini API key:
     ```
     GEMINI_API_KEY=your_gemini_api_key_here
     ```

4. **Get Google Gemini API Key**
   - Visit [Google AI Studio](https://aistudio.google.com/)
   - Sign in with your Google account
   - Click "Get API Key" in the left sidebar
   - Create a new API key
   - Copy the key and add it to your `.env` file

5. **Train ML Models**
   ```bash
   python train_models.py
   ```

## Usage

### Running the Application

```bash
streamlit run main.py
```

The application will open in your browser at `http://localhost:8501`

### Using the System

#### Tab 1: Resume & Fit
1. Select a designation from the dropdown
2. Choose a resume from the available PDFs
3. Select a job role
4. Click "Analyze Resume" to extract features and evaluate fit
5. View extracted features, evaluation results, and radar chart

#### Tab 2: Interview QA Session
1. Ensure you've analyzed a resume in Tab 1
2. Click "Generate Interview Questions" to create tailored questions
3. Answer each question in the provided text areas
4. Submit answers individually for evaluation
5. View scores and feedback for each answer
6. Complete all questions to finish the session

#### Tab 3: Scoreboard
1. View all analyzed candidates
2. Filter by job role if needed
3. See summary statistics and performance metrics

## Project Structure

```
Project/
├── genAI/
│   ├── __init__.py
│   ├── parser.py                 # Resume feature extraction
│   ├── job_fit_predictor.py     # Job fit prediction
│   └── qa_generator.py          # Interview question generation
├── train_model/
│   ├── __init__.py
│   ├── resume_score_predictor.py # Resume scoring ML model
│   └── experience_level_predictor.py # Experience level ML model
├── utils/
│   ├── __init__.py
│   └── pdf_extractor.py         # PDF text extraction
├── data/
│   ├── resume/                  # Sample resumes by designation
│   ├── job_descriptions.csv     # Job descriptions
│   ├── experience_level_training_dataset.csv
│   └── resume_score_training_dataset.csv
├── output/                      # Generated data and results
├── model/                      # Trained ML models
├── main.py                     # Main Streamlit application
├── train_models.py             # ML model training script
├── answer_evaluator.py         # Answer evaluation module
├── requirements.txt            # Python dependencies
└── env_template.txt            # Environment variables template
```

## API Keys Required

- **Google Gemini API**: For Generative AI features
  - Resume feature extraction
  - Job fit prediction
  - Interview question generation
  - Answer evaluation and feedback

## Testing

Run the test suite to verify functionality:

```bash
python -W ignore -m pytest tests.py -v
```

## Key Technologies

- **Frontend**: Streamlit
- **Generative AI**: Google Gemini (gemini-pro)
- **Machine Learning**: scikit-learn, Random Forest
- **NLP**: Sentence-BERT for semantic similarity
- **PDF Processing**: PyMuPDF (fitz)
- **Data Visualization**: Plotly
- **Data Processing**: pandas, numpy

## Features by Module

### genAI/parser.py
- Extracts structured resume features using Gemini
- Returns standardized JSON format
- Handles missing information gracefully

### genAI/job_fit_predictor.py
- Analyzes candidate-job fit using Gemini
- Returns "Fit" or "Not Fit" with reasoning
- Considers skills, experience, and job requirements

### genAI/qa_generator.py
- Generates 5 tailored interview questions
- Mix of conceptual and coding questions
- Adapts to candidate's experience level

### answer_evaluator.py
- Evaluates conceptual answers using semantic similarity
- Evaluates coding answers using Gemini
- Provides detailed feedback and scoring

### train_model/resume_score_predictor.py
- Trains ML model for resume quality scoring
- Uses features like skills count, experience, certifications
- Returns score from 0-100

### train_model/experience_level_predictor.py
- Classifies candidates as Junior/Mid-level/Senior
- Uses experience years, skills, projects, leadership
- Returns experience level string

### utils/pdf_extractor.py
- Extracts text from PDF resumes
- Handles multiple pages
- Cleans and formats extracted text

## Troubleshooting

### Common Issues

1. **API Key Error**
   - Ensure your Gemini API key is correctly set in `.env`
   - Check that the key has proper permissions

2. **Model Not Found Error**
   - Run `python train_models.py` to train the ML models
   - Ensure the `model/` directory contains the trained models

3. **PDF Extraction Issues**
   - Ensure PDF files are not corrupted
   - Check that PyMuPDF is properly installed

4. **Import Errors**
   - Verify all dependencies are installed: `pip install -r requirements.txt`
   - Check that all `__init__.py` files are present

### Performance Tips

- Use smaller PDF files for faster processing
- Ensure stable internet connection for Gemini API calls
- Train models on powerful hardware for better performance

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

This project is licensed under the MIT License.

## Support

For issues and questions:
1. Check the troubleshooting section
2. Review the code documentation
3. Create an issue in the repository

---

**Note**: This system is designed for educational and demonstration purposes. Ensure you have proper API key management and data privacy considerations for production use.
