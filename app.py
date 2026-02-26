"""
AI-Based Resume Screening System - Streamlit Application

Main application interface for resume screening and candidate ranking.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import tempfile
import logging
from typing import List, Dict, Any
import io
import re

# Import our custom modules
from src.text_extractor import TextExtractor
from src.preprocessor import TextPreprocessor
from src.matcher import ResumeMatcher, MatchingStrategy
from src.explainer import RankingExplainer

def remove_emojis(text):
    """Remove emojis from text using regex pattern."""
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"  # emoticons
        "\U0001F300-\U0001F5FF"  # symbols & pictographs
        "\U0001F680-\U0001F6FF"  # transport & map symbols
        "\U0001F1E0-\U0001F1FF"  # flags (iOS)
        "\U00002702-\U000027B0"
        "\U000024C2-\U0001F251"
        "]+", flags=re.UNICODE
    )
    return emoji_pattern.sub(r'', text)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set page configuration
st.set_page_config(
    page_title="Resume Screening System",
    page_icon="�",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional high-end styling
st.markdown("""
<style>
    /* Import professional fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Global styles */
    .stApp {
        font-family: 'Inter', sans-serif;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #ffffff;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    /* Professional metric cards */
    .metric-card {
        background: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(10px);
        padding: 1.5rem;
        border-radius: 16px;
        margin: 0.5rem 0;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.2);
        color: #1a202c !important;
        font-weight: 500;
    }
    
    .metric-card * {
        color: #1a202c !important;
    }
    
    /* Candidate cards */
    .candidate-card {
        background: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(10px);
        padding: 1.5rem;
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.2);
        margin: 0.5rem 0;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
        color: #1a202c;
    }
    
    /* Score colors */
    .score-excellent { color: #10b981 !important; font-weight: 600; }
    .score-good { color: #f59e0b !important; font-weight: 600; }
    .score-average { color: #f97316 !important; font-weight: 600; }
    .score-poor { color: #ef4444 !important; font-weight: 600; }
    
    /* Fix st.metric text visibility with professional styling */
    .stMetric {
        background: rgba(255, 255, 255, 0.95) !important;
        backdrop-filter: blur(10px);
        border-radius: 12px;
        padding: 1rem;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    .stMetric label {
        color: #4a5568 !important;
        font-weight: 600;
        font-size: 0.875rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    .stMetric div {
        color: #1a202c !important;
        font-weight: 700;
        font-size: 1.5rem;
    }
    
    .stMetric span {
        color: #4a5568 !important;
        font-weight: 500;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: rgba(255, 255, 255, 0.95) !important;
        backdrop-filter: blur(10px);
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.5rem 1rem;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 16px rgba(102, 126, 234, 0.4);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def initialize_components():
    """Initialize all system components with caching."""
    try:
        text_extractor = TextExtractor()
        preprocessor = TextPreprocessor()
        matcher = ResumeMatcher(strategy=MatchingStrategy.HYBRID)
        explainer = RankingExplainer()
        return text_extractor, preprocessor, matcher, explainer
    except Exception as e:
        st.error(f"Error initializing components: {str(e)}")
        return None, None, None, None

def extract_candidate_name(text: str) -> str:
    """Extract candidate name from resume text."""
    lines = text.split('\n')
    for line in lines[:5]:  # Check first few lines
        line = line.strip()
        if len(line) > 0 and len(line) < 50:  # Reasonable name length
            # Simple heuristic: first line with capital letters
            if line.replace(' ', '').isalpha() or all(word[0].isupper() for word in line.split() if word):
                return line
    return "Unknown Candidate"

def process_uploaded_files(uploaded_files, text_extractor, preprocessor):
    """Process uploaded resume files."""
    candidates = []
    
    with st.spinner("Processing uploaded files..."):
        for i, uploaded_file in enumerate(uploaded_files):
            try:
                # Save uploaded file temporarily
                with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_file_path = tmp_file.name
                
                # Extract text
                extraction_result = text_extractor.extract_text(tmp_file_path)
                
                if extraction_result['success']:
                    text = extraction_result['text']
                    
                    # Preprocess text
                    processed = preprocessor.process_resume(text)
                    
                    # Extract candidate name
                    candidate_name = extract_candidate_name(text)
                    
                    candidates.append({
                        'id': f'candidate_{i}',
                        'name': candidate_name,
                        'file_name': uploaded_file.name,
                        'file_path': tmp_file_path,
                        'text': text,
                        'processed_text': processed['processed_text']['processed_text'],
                        'skills': processed['skills']['all_skills'],
                        'technical_skills': processed['skills']['technical_skills'],
                        'soft_skills': processed['skills']['soft_skills'],
                        'entities': processed['entities'],
                        'statistics': processed['statistics']
                    })
                else:
                    st.warning(f"Could not extract text from {uploaded_file.name}: {extraction_result.get('error', 'Unknown error')}")
                
                # Clean up temporary file
                os.unlink(tmp_file_path)
                
            except Exception as e:
                st.error(f"Error processing {uploaded_file.name}: {str(e)}")
    
    return candidates

def display_candidate_metrics(candidates):
    """Display metrics about processed candidates."""
    if not candidates:
        return
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Candidates", len(candidates))
    
    with col2:
        avg_words = np.mean([c['statistics']['word_count'] for c in candidates])
        st.metric("Avg Word Count", f"{avg_words:.0f}")
    
    with col3:
        total_skills = sum(len(c['skills']) for c in candidates)
        st.metric("Total Skills Found", total_skills)
    
    with col4:
        avg_tech_skills = np.mean([len(c['technical_skills']) for c in candidates])
        st.metric("Avg Tech Skills", f"{avg_tech_skills:.1f}")

def display_ranking_results(ranked_candidates, explainer, job_description):
    """Display the ranking results with visualizations."""
    if not ranked_candidates:
        st.warning("No candidates to display")
        return
    
    st.header("Ranking Results")
    
    # Summary statistics
    summary = explainer.generate_ranking_summary(ranked_candidates)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Top Candidate", ranked_candidates[0].candidate_name)
    
    with col2:
        st.metric("Avg Score", f"{summary['average_scores']['overall']:.1%}")
    
    with col3:
        excellent_count = summary['score_distribution']['excellent']
        st.metric("Excellent Candidates", excellent_count)
    
    with col4:
        good_count = summary['score_distribution']['good']
        st.metric("Good Candidates", good_count)
    
    # Visualizations
    viz_data = explainer.create_visualization_data(ranked_candidates)
    
    if viz_data:
        col1, col2 = st.columns(2)
        
        with col1:
            # Bar chart of top candidates
            fig = go.Figure()
            
            fig.add_trace(go.Bar(
                name='Overall Score',
                x=viz_data['top_candidates_bar_chart']['names'],
                y=viz_data['top_candidates_bar_chart']['overall_scores'],
                marker_color='lightblue'
            ))
            
            fig.add_trace(go.Bar(
                name='Skill Match',
                x=viz_data['top_candidates_bar_chart']['names'],
                y=viz_data['top_candidates_bar_chart']['skill_scores'],
                marker_color='lightgreen'
            ))
            
            fig.update_layout(
                title="Top Candidates Comparison",
                xaxis_title="Candidates",
                yaxis_title="Score",
                barmode='group',
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Score distribution pie chart
            fig = go.Figure(data=[go.Pie(
                labels=viz_data['score_distribution_pie_chart']['labels'],
                values=viz_data['score_distribution_pie_chart']['values'],
                hole=0.3
            )])
            
            fig.update_layout(
                title="Score Distribution",
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    # Detailed candidate cards
    st.subheader("📋 Detailed Candidate Rankings")
    
    for i, candidate in enumerate(ranked_candidates[:10]):  # Show top 10
        with st.expander(f"#{candidate.ranking_position} - {candidate.candidate_name} - Score: {candidate.overall_score:.1%}"):
            
            # Candidate overview
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                score_color = "score-excellent" if candidate.overall_score > 0.8 else \
                             "score-good" if candidate.overall_score > 0.6 else \
                             "score-average" if candidate.overall_score > 0.4 else "score-poor"
                st.markdown(f"<div class='metric-card {score_color}'>Overall Score: {candidate.overall_score:.1%}</div>", unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"<div class='metric-card'>Similarity: {candidate.similarity_score:.1%}</div>", unsafe_allow_html=True)
            
            with col3:
                st.markdown(f"<div class='metric-card'>Skills: {candidate.skill_match_score:.1%}</div>", unsafe_allow_html=True)
            
            with col4:
                st.markdown(f"<div class='metric-card'>Experience: {candidate.experience_match:.1%}</div>", unsafe_allow_html=True)
            
            # Skills and explanation
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("🛠️ Skills")
                if candidate.details.get('extracted_skills'):
                    skills_text = ", ".join(candidate.details['extracted_skills'][:10])
                    if len(candidate.details['extracted_skills']) > 10:
                        skills_text += f" ... and {len(candidate.details['extracted_skills']) - 10} more"
                    st.write(skills_text)
                else:
                    st.write("No specific skills identified")
            
            with col2:
                st.subheader("📊 Explanation")
                explanation = explainer.generate_candidate_explanation(candidate, job_description)
                
                if explanation['strengths']:
                    st.write("**Strengths:**")
                    for strength in explanation['strengths']:
                        st.write(f"✅ {strength}")
                
                if explanation['weaknesses']:
                    st.write("**Areas for Improvement:**")
                    for weakness in explanation['weaknesses']:
                        st.write(f"⚠️ {weakness}")
                
                if explanation['recommendations']:
                    st.write("**Recommendations:**")
                    for rec in explanation['recommendations']:
                        st.write(f"💡 {rec}")

def main():
    """Main application function."""
    # Initialize components
    text_extractor, preprocessor, matcher, explainer = initialize_components()
    
    if not all([text_extractor, preprocessor, matcher, explainer]):
        st.error("Failed to initialize application components. Please check your installation.")
        return
    
    # Main header
    st.markdown('<h1 class="main-header">🤖 AI Resume Screening System</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar for configuration
    st.sidebar.header("⚙️ Configuration")
    
    # Matching strategy
    strategy = st.sidebar.selectbox(
        "Matching Strategy",
        options=[s.value for s in MatchingStrategy],
        index=1,  # Default to HYBRID
        help="Choose the algorithm for matching resumes to job descriptions"
    )
    
    # Scoring weights
    st.sidebar.subheader("Scoring Weights")
    semantic_weight = st.sidebar.slider("Semantic Similarity", 0.0, 1.0, 0.4, 0.1)
    skill_weight = st.sidebar.slider("Skill Match", 0.0, 1.0, 0.3, 0.1)
    experience_weight = st.sidebar.slider("Experience Match", 0.0, 1.0, 0.2, 0.1)
    education_weight = st.sidebar.slider("Education Match", 0.0, 1.0, 0.1, 0.1)
    
    # Update matcher weights
    matcher.set_weights(
        semantic_similarity=semantic_weight,
        skill_match=skill_weight,
        experience_match=experience_weight,
        education_match=education_weight
    )
    
    # Job requirements
    st.sidebar.subheader("Job Requirements")
    required_experience = st.sidebar.number_input(
        "Required Experience (years)",
        min_value=0.0,
        max_value=50.0,
        value=2.0,
        step=0.5
    )
    
    required_education = st.sidebar.selectbox(
        "Required Education",
        options=["high school", "associate", "bachelor", "master", "phd"],
        index=2
    )
    
    # Main content area
    tab1, tab2, tab3 = st.tabs(["Upload & Process", "Job Description", "Results"])
    
    with tab1:
        st.header("Upload Resumes")
        
        uploaded_files = st.file_uploader(
            "Choose resume files",
            type=['pdf', 'docx'],
            accept_multiple_files=True,
            help="Upload PDF or DOCX files containing resumes"
        )
        
        if uploaded_files:
            st.write(f"Uploaded {len(uploaded_files)} files")
            
            # Process files
            if st.button("Process Resumes", type="primary"):
                candidates = process_uploaded_files(uploaded_files, text_extractor, preprocessor)
                
                if candidates:
                    st.session_state.candidates = candidates
                    st.success(f"Successfully processed {len(candidates)} resumes!")
                    
                    # Display metrics
                    display_candidate_metrics(candidates)
                    
                    # Display sample of processed data
                    st.subheader("Processed Data Preview")
                    df = pd.DataFrame([{
                        'Name': c['name'],
                        'File': c['file_name'],
                        'Word Count': c['statistics']['word_count'],
                        'Technical Skills': len(c['technical_skills']),
                        'Soft Skills': len(c['soft_skills'])
                    } for c in candidates])
                    
                    st.dataframe(df, use_container_width=True)
                else:
                    st.error("No resumes could be processed successfully")
    
    with tab2:
        st.header("Job Description")
        
        job_description = st.text_area(
            "Enter Job Description",
            height=300,
            placeholder="Paste the complete job description here, including required skills, qualifications, and responsibilities...",
            help="Provide a detailed job description for better matching results"
        )
        
        # Optional: Extract skills from job description
        if job_description and st.button("Extract Job Skills"):
            job_skills_data = preprocessor.extract_skills(job_description)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Technical Skills Required")
                if job_skills_data['technical_skills']:
                    st.write(", ".join(job_skills_data['technical_skills']))
                else:
                    st.write("No technical skills identified")
            
            with col2:
                st.subheader("Soft Skills Required")
                if job_skills_data['soft_skills']:
                    st.write(", ".join(job_skills_data['soft_skills']))
                else:
                    st.write("No soft skills identified")
            
            st.session_state.job_skills = job_skills_data['all_skills']
    
    with tab3:
        st.header("Screening Results")
        
        # Check if we have the required data
        if 'candidates' not in st.session_state:
            st.warning("Please upload and process resumes first")
            return
        
        if not job_description:
            st.warning("Please enter a job description first")
            return
        
        candidates = st.session_state.candidates
        job_skills = st.session_state.get('job_skills', [])
        
        # Perform matching and ranking
        if st.button("Start Screening", type="primary"):
            with st.spinner("Screening and ranking candidates..."):
                try:
                    # Update matcher strategy
                    matcher.strategy = MatchingStrategy(strategy)
                    
                    # Rank candidates
                    ranked_candidates = matcher.rank_candidates(
                        candidates=candidates,
                        job_description=job_description,
                        job_skills=job_skills,
                        required_experience=required_experience,
                        required_education=required_education
                    )
                    
                    st.session_state.ranked_candidates = ranked_candidates
                    st.success(f"Screening complete! Ranked {len(ranked_candidates)} candidates")
                    
                except Exception as e:
                    st.error(f"Error during screening: {str(e)}")
                    return
        
        # Display results if available
        if 'ranked_candidates' in st.session_state:
            ranked_candidates = st.session_state.ranked_candidates
            display_ranking_results(ranked_candidates, explainer, job_description)
            
            # Export results
            st.subheader("📥 Export Results")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("Export to CSV"):
                    # Create DataFrame for export
                    export_data = []
                    for candidate in ranked_candidates:
                        export_data.append({
                            'Rank': candidate.ranking_position,
                            'Name': candidate.candidate_name,
                            'Overall Score': candidate.overall_score,
                            'Similarity Score': candidate.similarity_score,
                            'Skill Match Score': candidate.skill_match_score,
                            'Experience Match': candidate.experience_match,
                            'Education Match': candidate.education_match,
                            'File Name': candidate.details.get('file_path', ''),
                            'Skills': ', '.join(candidate.details.get('extracted_skills', []))
                        })
                    
                    df_export = pd.DataFrame(export_data)
                    csv = df_export.to_csv(index=False)
                    
                    st.download_button(
                        label="Download CSV",
                        data=csv,
                        file_name="resume_screening_results.csv",
                        mime="text/csv"
                    )
            
            with col2:
                if st.button("Generate Detailed Report"):
                    # Generate comprehensive report
                    report = matcher.generate_ranking_report(ranked_candidates)
                    
                    # Create report text
                    report_text = f"""
AI Resume Screening Report
========================

Summary:
- Total Candidates: {report['total_candidates']}
- Average Score: {report['score_statistics']['mean']:.1%}
- Score Range: {report['score_statistics']['min']:.1%} - {report['score_statistics']['max']:.1%}

Score Distribution:
- Excellent (>80%): {report['score_distribution']['excellent (>0.8)']} candidates
- Good (60-80%): {report['score_distribution']['good (0.6-0.8)']} candidates
- Average (40-60%): {report['score_distribution']['average (0.4-0.6)']} candidates
- Poor (<40%): {report['score_distribution']['poor (<0.4)']} candidates

Top 5 Candidates:
"""
                    
                    for candidate in report['top_5_candidates']:
                        report_text += f"\n{candidate['rank']}. {candidate['name']} - Score: {candidate['score']:.1%}"
                    
                    st.download_button(
                        label="Download Report",
                        data=report_text,
                        file_name="screening_report.txt",
                        mime="text/plain"
                    )

if __name__ == "__main__":
    main()
