"""
SmartHire: Generative AI for Streamlined Job Fit and Interview Evaluation
Main Streamlit Application
"""

import streamlit as st
import pandas as pd
import os
import json
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import sys

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import our custom modules
from genAI.parser import extract_resume_features
from genAI.job_fit_predictor import job_fit_genai_predict
from genAI.qa_generator import generate_interview_questions
from answer_evaluator import evaluate_interview_answer
from train_model.resume_score_predictor import score_predict
from train_model.experience_level_predictor import experience_level_predict
from utils.pdf_extractor import extract_text_from_pdf

# Page configuration
st.set_page_config(
    page_title="SmartHire - AI Interview Evaluation System",
    page_icon="🎯",
    layout="wide",
)

# Custom CSS
st.markdown(
    """
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .success-card {
        background-color: #d4edda;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #28a745;
    }
    .warning-card {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ffc107;
    }
</style>
""",
    unsafe_allow_html=True,
)

# Initialize session state
if "candidates_data" not in st.session_state:
    st.session_state.candidates_data = {}
if "current_candidate" not in st.session_state:
    st.session_state.current_candidate = None
if "interview_questions" not in st.session_state:
    st.session_state.interview_questions = []
if "interview_answers" not in st.session_state:
    st.session_state.interview_answers = {}
if "evaluation_results" not in st.session_state:
    st.session_state.evaluation_results = {}


def load_job_descriptions():
    """Load job descriptions from CSV file for job fit analysis"""
    try:
        df = pd.read_csv("data/job_descriptions.csv")
        return df
    except Exception as e:
        st.error(f"Error loading job descriptions: {e}")
        return pd.DataFrame()


def get_resume_files():
    """Scan resume directory and organize files by designation for UI dropdown"""
    resume_files = {}
    resume_dir = "data/resume"

    if os.path.exists(resume_dir):
        for designation in os.listdir(resume_dir):
            designation_path = os.path.join(resume_dir, designation)
            if os.path.isdir(designation_path):
                resume_files[designation] = []
                for file in os.listdir(designation_path):
                    if file.endswith(".pdf"):
                        resume_files[designation].append(file)

    return resume_files


def create_radar_chart(features):
    """Create radar chart for interview readiness"""
    categories = [
        "Skills",
        "Certifications",
        "Research Work",
        "Project Experience",
        "Total Experience",
    ]

    # Normalize values for radar chart
    skills_score = min(len(features.get("skills", [])) * 2, 10)  # Max 10
    cert_score = min(len(features.get("certifications", [])) * 2, 10)  # Max 10
    research_score = features.get("has_research_work", 0) * 10  # 0 or 10
    project_score = min(len(features.get("projects", [])) * 2, 10)  # Max 10
    exp_score = min(features.get("total_experience_years", 0) * 2, 10)  # Max 10

    values = [skills_score, cert_score, research_score, project_score, exp_score]

    fig = go.Figure()

    fig.add_trace(
        go.Scatterpolar(
            r=values,
            theta=categories,
            fill="toself",
            name="Interview Readiness",
            line_color="rgb(31, 119, 180)",
        )
    )

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 10])),
        showlegend=True,
        title="Interview Readiness Radar Chart",
        font=dict(size=12),
    )

    return fig


def save_candidate_data(
    candidate_name, job_title, features, experience_level, resume_score, job_fit_result
):
    """Save candidate analysis results to session state and persistent JSON file"""
    CANDIDATES_DATA_FILE = "output/candidates_data.json"
    candidate_key = f"{candidate_name}_{job_title}"

    candidate_data = {
        "name": candidate_name,
        "job_title": job_title,
        "features": features,
        "experience_level": experience_level,
        "resume_score": resume_score,
        "job_fit": job_fit_result["job_fit"],
        "job_fit_reason": job_fit_result["reason"],
        "timestamp": datetime.now().isoformat(),
    }

    st.session_state.candidates_data[candidate_key] = candidate_data

    # Save to file
    os.makedirs("output", exist_ok=True)
    with open(CANDIDATES_DATA_FILE, "w") as f:
        json.dump(st.session_state.candidates_data, f, indent=2)


def load_candidate_data():
    """Load previously analyzed candidate data from JSON file into session state"""
    CANDIDATES_DATA_FILE = "output/candidates_data.json"
    try:
        with open(CANDIDATES_DATA_FILE, "r") as f:
            st.session_state.candidates_data = json.load(f)
    except FileNotFoundError:
        st.session_state.candidates_data = {}


def main():
    """Main application function"""

    # Header
    st.markdown(
        '<h1 class="main-header">🎯 SmartHire: AI Interview Evaluation System</h1>',
        unsafe_allow_html=True,
    )

    # Load data
    job_descriptions_df = load_job_descriptions()
    resume_files = get_resume_files()
    load_candidate_data()

    # Create tabs
    tab1, tab2, tab3 = st.tabs(
        ["📄 Resume & Fit", "❓ Interview QA Session", "📊 Scoreboard"]
    )

    with tab1:
        st.header("Resume Analysis & Job Fit Assessment")

        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("Select Resume & Job")

            # Designation selection
            designations = list(resume_files.keys())
            if designations:
                selected_designation = st.selectbox("Select Designation:", designations)

                # Resume selection
                resumes = resume_files[selected_designation]
                if resumes:
                    selected_resume = st.selectbox("Select Resume:", resumes)

                    # Job role selection
                    if not job_descriptions_df.empty:
                        job_titles = job_descriptions_df["job_title"].tolist()
                        selected_job_title = st.selectbox(
                            "Select Job Role:", job_titles
                        )

                        # Get job description
                        job_description = job_descriptions_df[
                            job_descriptions_df["job_title"] == selected_job_title
                        ]["job_summary"].iloc[0]

                        # Analyze button
                        if st.button("🔍 Analyze Resume", type="primary"):
                            with st.spinner("Analyzing resume..."):
                                try:
                                    # Extract text from PDF
                                    pdf_path = os.path.join(
                                        "data/resume",
                                        selected_designation,
                                        selected_resume,
                                    )
                                    resume_text = extract_text_from_pdf(pdf_path)

                                    # Extract features using GenAI
                                    features = extract_resume_features(resume_text)

                                    # Predict experience level
                                    experience_level = experience_level_predict(
                                        features
                                    )

                                    # Predict resume score
                                    resume_score = score_predict(features)

                                    # Predict job fit
                                    job_fit_result = job_fit_genai_predict(
                                        features, job_description, selected_job_title
                                    )

                                    # Save candidate data
                                    candidate_name = features.get(
                                        "full_name", "Unknown"
                                    )
                                    save_candidate_data(
                                        candidate_name,
                                        selected_job_title,
                                        features,
                                        experience_level,
                                        resume_score,
                                        job_fit_result,
                                    )

                                    # Store in session state
                                    st.session_state.current_candidate = {
                                        "name": candidate_name,
                                        "job_title": selected_job_title,
                                        "features": features,
                                        "experience_level": experience_level,
                                        "resume_score": resume_score,
                                        "job_fit_result": job_fit_result,
                                    }

                                    st.success("✅ Resume analysis completed!")

                                except Exception as e:
                                    st.error(f"Error analyzing resume: {e}")
                    else:
                        st.warning("No job descriptions found!")
                else:
                    st.warning("No resumes found for selected designation!")
            else:
                st.warning("No designations found!")

        with col2:
            st.subheader("Analysis Results")

            if st.session_state.current_candidate:
                candidate = st.session_state.current_candidate

                # Display extracted features
                st.markdown("### 📋 Extracted Resume Features")

                features = candidate["features"]

                col_a, col_b = st.columns(2)

                with col_a:
                    st.markdown(f"**Full Name:** {features.get('full_name', 'N/A')}")
                    st.markdown(f"**Email:** {features.get('email', 'N/A')}")
                    st.markdown(f"**Phone:** {features.get('phone', 'N/A')}")
                    st.markdown(
                        f"**Total Experience:** {features.get('total_experience_years', 0)} years"
                    )
                    st.markdown(
                        f"**Education Level:** {features.get('education_level', 'N/A')}"
                    )

                with col_b:
                    st.markdown(
                        f"**Leadership Experience:** {features.get('leadership_experience', 0)} roles"
                    )
                    st.markdown(
                        f"**Research Work:** {'Yes' if features.get('has_research_work', 0) else 'No'}"
                    )
                    st.markdown(f"**Skills Count:** {len(features.get('skills', []))}")
                    st.markdown(
                        f"**Projects Count:** {len(features.get('projects', []))}"
                    )
                    st.markdown(
                        f"**Certifications Count:** {len(features.get('certifications', []))}"
                    )

                # Skills, Projects, Certifications
                if features.get("skills"):
                    st.markdown(f"**Skills:** {', '.join(features['skills'])}")

                if features.get("projects"):
                    st.markdown(f"**Projects:** {', '.join(features['projects'])}")

                if features.get("certifications"):
                    st.markdown(
                        f"**Certifications:** {', '.join(features['certifications'])}"
                    )

                # Evaluation Results
                st.markdown("### 📊 Evaluation Results")

                col_c, col_d, col_e = st.columns(3)

                with col_c:
                    st.metric("Experience Level", candidate["experience_level"])

                with col_d:
                    st.metric("Resume Score", f"{candidate['resume_score']:.1f}/100")

                with col_e:
                    job_fit = candidate["job_fit_result"]["job_fit"]
                    color = "green" if job_fit == "Fit" else "red"
                    st.markdown(f"**Job Fit:** :{color}[{job_fit}]")

                # Job Fit Reason
                st.markdown(
                    f"**Job Fit Reason:** {candidate['job_fit_result']['reason']}"
                )

                # Radar Chart
                st.markdown("### 📈 Interview Readiness Radar Chart")
                radar_fig = create_radar_chart(features)
                st.plotly_chart(radar_fig, use_container_width=True)

            else:
                st.info("👆 Please analyze a resume to see results here.")

    with tab2:
        st.header("Interview Question & Answer Session")

        if st.session_state.current_candidate:
            candidate = st.session_state.current_candidate

            st.markdown(f"**Candidate:** {candidate['name']}")
            st.markdown(f"**Job Title:** {candidate['job_title']}")

            # Generate questions button
            if st.button("🎯 Generate Interview Questions", type="primary"):
                with st.spinner("Generating interview questions..."):
                    try:
                        questions = generate_interview_questions(
                            candidate["features"],
                            job_descriptions_df[
                                job_descriptions_df["job_title"]
                                == candidate["job_title"]
                            ]["job_summary"].iloc[0],
                            candidate["job_fit_result"]["reason"],
                            candidate["experience_level"],
                            candidate["resume_score"],
                            candidate["name"],
                            candidate["job_title"],
                        )

                        st.session_state.interview_questions = questions
                        st.session_state.interview_answers = {}
                        st.session_state.evaluation_results = {}

                        st.success("✅ Interview questions generated!")

                    except Exception as e:
                        st.error(f"Error generating questions: {e}")

            # Display questions and collect answers
            if st.session_state.interview_questions:
                st.markdown("### 📝 Interview Questions")

                for i, question in enumerate(st.session_state.interview_questions):
                    st.markdown(
                        f"**{question['id']} ({question['type'].title()} Question):**"
                    )
                    st.markdown(f"{question['question']}")

                    # Answer input
                    answer_key = f"answer_{question['id']}"
                    answer = st.text_area(
                        f"Your Answer for {question['id']}:", key=answer_key, height=100
                    )

                    st.session_state.interview_answers[question["id"]] = answer

                    # Submit individual answer
                    if st.button(
                        f"Submit Answer for {question['id']}",
                        key=f"submit_{question['id']}",
                    ):
                        if answer.strip():
                            with st.spinner(
                                f"Evaluating answer for {question['id']}..."
                            ):
                                try:
                                    evaluation = evaluate_interview_answer(
                                        question["id"],
                                        question["type"],
                                        question["question"],
                                        question["reference_answer"],
                                        answer,
                                    )

                                    st.session_state.evaluation_results[
                                        question["id"]
                                    ] = evaluation

                                    st.success(
                                        f"✅ Answer for {question['id']} evaluated!"
                                    )
                                    st.markdown(
                                        f"**Score:** {evaluation['score']:.1f}/10"
                                    )
                                    st.markdown(
                                        f"**Feedback:** {evaluation['feedback']}"
                                    )

                                except Exception as e:
                                    st.error(f"Error evaluating answer: {e}")
                        else:
                            st.warning("Please provide an answer before submitting.")

                    st.divider()

                # Check if all questions are answered and evaluated
                all_evaluated = len(st.session_state.evaluation_results) == len(
                    st.session_state.interview_questions
                )

                if all_evaluated:
                    st.markdown("### 🎉 Interview Session Complete!")

                    # Calculate average score
                    scores = [
                        result["score"]
                        for result in st.session_state.evaluation_results.values()
                    ]
                    avg_score = sum(scores) / len(scores)

                    st.metric("Average Score", f"{avg_score:.1f}/10")

                    # Update candidate data with interview results
                    candidate_key = f"{candidate['name']}_{candidate['job_title']}"
                    if candidate_key in st.session_state.candidates_data:
                        st.session_state.candidates_data[candidate_key][
                            "interview_score"
                        ] = avg_score
                        st.session_state.candidates_data[candidate_key][
                            "interview_results"
                        ] = st.session_state.evaluation_results

                        # Save updated data
                        CANDIDATES_DATA_FILE = "output/candidates_data.json"
                        with open(CANDIDATES_DATA_FILE, "w") as f:
                            json.dump(st.session_state.candidates_data, f, indent=2)

                    st.success(
                        "🎯 Interview session completed and saved to scoreboard!"
                    )

                    # Display detailed results
                    st.markdown("### 📊 Detailed Results")
                    for q_id, result in st.session_state.evaluation_results.items():
                        st.markdown(
                            f"**{q_id}:** {result['score']:.1f}/10 - {result['feedback']}"
                        )

                else:
                    remaining = len(st.session_state.interview_questions) - len(
                        st.session_state.evaluation_results
                    )
                    st.info(
                        f"📝 {remaining} questions remaining to be answered and evaluated."
                    )

        else:
            st.info("👆 Please analyze a resume first to start an interview session.")

    with tab3:
        st.header("Scoreboard Viewer")

        if st.session_state.candidates_data:
            # Job role filter
            job_titles = list(
                {
                    data["job_title"]
                    for data in st.session_state.candidates_data.values()
                }
            )
            selected_job_filter = st.selectbox(
                "Filter by Job Role:", ["All"] + job_titles
            )

            # Filter data
            filtered_data = st.session_state.candidates_data
            if selected_job_filter != "All":
                filtered_data = {
                    k: v
                    for k, v in filtered_data.items()
                    if v["job_title"] == selected_job_filter
                }

            if filtered_data:
                # Create DataFrame for display
                display_data = []
                for candidate_data in filtered_data.values():
                    row = {
                        "Name": candidate_data["name"],
                        "Job Title": candidate_data["job_title"],
                        "Experience Level": candidate_data["experience_level"],
                        "Resume Score": f"{candidate_data['resume_score']:.1f}/100",
                        "Job Fit": candidate_data["job_fit"],
                        "Interview Score": f"{candidate_data.get('interview_score', 'N/A')}/10"
                        if "interview_score" in candidate_data
                        else "N/A",
                        "Timestamp": candidate_data["timestamp"],
                    }
                    display_data.append(row)

                df = pd.DataFrame(display_data)
                st.dataframe(df, use_container_width=True)

                # Summary statistics
                if len(display_data) > 1:
                    st.markdown("### 📈 Summary Statistics")

                    col1, col2, col3 = st.columns(3)

                    with col1:
                        avg_resume_score = sum(
                            [
                                float(row["Resume Score"].split("/")[0])
                                for row in display_data
                            ]
                        ) / len(display_data)
                        st.metric("Average Resume Score", f"{avg_resume_score:.1f}/100")

                    with col2:
                        fit_count = sum(
                            [1 for row in display_data if row["Job Fit"] == "Fit"]
                        )
                        st.metric("Fit Candidates", f"{fit_count}/{len(display_data)}")

                    with col3:
                        interview_scores = [
                            float(row["Interview Score"].split("/")[0])
                            for row in display_data
                            if row["Interview Score"] != "N/A"
                        ]
                        if interview_scores:
                            avg_interview_score = sum(interview_scores) / len(
                                interview_scores
                            )
                            st.metric(
                                "Average Interview Score",
                                f"{avg_interview_score:.1f}/10",
                            )
                        else:
                            st.metric("Average Interview Score", "N/A")
            else:
                st.info("No candidates found for the selected job role.")
        else:
            st.info(
                "📊 No candidate data available. Please analyze some resumes first."
            )


if __name__ == "__main__":
    main()
