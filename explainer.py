"""
Explainable AI Component

Provides insights and explanations for candidate rankings.
"""

import logging
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from collections import Counter
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd

from .matcher import CandidateScore


class RankingExplainer:
    """Provides explanations for candidate rankings."""
    
    def __init__(self):
        """Initialize the ranking explainer."""
        self.logger = logging.getLogger(__name__)
        
        # Important keywords for different job categories
        self.job_category_keywords = {
            'software_engineering': [
                'programming', 'coding', 'software development', 'algorithms',
                'data structures', 'debugging', 'testing', 'version control',
                'agile', 'scrum', 'api', 'database', 'framework'
            ],
            'data_science': [
                'machine learning', 'statistics', 'analytics', 'data mining',
                'visualization', 'predictive modeling', 'python', 'r',
                'tensorflow', 'pytorch', 'sql', 'tableau', 'power bi'
            ],
            'project_management': [
                'project planning', 'team management', 'budget', 'timeline',
                'stakeholder', 'risk management', 'agile', 'scrum',
                'leadership', 'communication', 'coordination'
            ],
            'marketing': [
                'digital marketing', 'seo', 'social media', 'content creation',
                'campaign', 'analytics', 'branding', 'customer acquisition',
                'market research', 'copywriting'
            ]
        }
    
    def extract_key_phrases(self, text: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Extract key phrases from text using TF-IDF.
        
        Args:
            text: Input text
            top_k: Number of top phrases to return
            
        Returns:
            List of (phrase, score) tuples
        """
        try:
            # Use TF-IDF to extract important phrases
            vectorizer = TfidfVectorizer(
                ngram_range=(1, 3),
                stop_words='english',
                min_df=1,
                max_df=0.8
            )
            
            # Fit on the text
            tfidf_matrix = vectorizer.fit_transform([text])
            feature_names = vectorizer.get_feature_names_out()
            tfidf_scores = tfidf_matrix.toarray()[0]
            
            # Get top phrases
            top_indices = np.argsort(tfidf_scores)[-top_k:][::-1]
            top_phrases = [
                (feature_names[i], tfidf_scores[i]) 
                for i in top_indices if tfidf_scores[i] > 0
            ]
            
            return top_phrases
            
        except Exception as e:
            self.logger.error(f"Error extracting key phrases: {str(e)}")
            return []
    
    def find_matching_keywords(
        self, 
        resume_text: str, 
        job_description: str
    ) -> Dict[str, Any]:
        """
        Find matching keywords between resume and job description.
        
        Args:
            resume_text: Resume text
            job_description: Job description text
            
        Returns:
            Dictionary with matching keywords analysis
        """
        # Extract keywords from both texts
        resume_phrases = dict(self.extract_key_phrases(resume_text, top_k=20))
        job_phrases = dict(self.extract_key_phrases(job_description, top_k=20))
        
        # Find exact matches
        exact_matches = set(resume_phrases.keys()) & set(job_phrases.keys())
        
        # Find partial matches (similar words)
        partial_matches = []
        for resume_phrase in resume_phrases.keys():
            for job_phrase in job_phrases.keys():
                if resume_phrase != job_phrase:
                    # Check for partial overlap
                    resume_words = set(resume_phrase.split())
                    job_words = set(job_phrase.split())
                    
                    if resume_words & job_words:  # Intersection exists
                        overlap_score = len(resume_words & job_words) / len(resume_words | job_words)
                        if overlap_score > 0.3:  # Threshold for partial match
                            partial_matches.append({
                                'resume_phrase': resume_phrase,
                                'job_phrase': job_phrase,
                                'overlap_score': overlap_score
                            })
        
        return {
            'exact_matches': list(exact_matches),
            'partial_matches': partial_matches,
            'resume_unique_phrases': list(set(resume_phrases.keys()) - exact_matches),
            'job_unique_phrases': list(set(job_phrases.keys()) - exact_matches),
            'match_percentage': len(exact_matches) / len(job_phrases) * 100 if job_phrases else 0
        }
    
    def analyze_skill_coverage(
        self, 
        candidate_skills: List[str], 
        required_skills: List[str]
    ) -> Dict[str, Any]:
        """
        Analyze skill coverage for a candidate.
        
        Args:
            candidate_skills: Skills found in candidate's resume
            required_skills: Skills required for the job
            
        Returns:
            Dictionary with skill coverage analysis
        """
        candidate_skills_lower = [skill.lower() for skill in candidate_skills]
        required_skills_lower = [skill.lower() for skill in required_skills]
        
        # Find matched and missing skills
        matched_skills = []
        missing_skills = []
        
        for req_skill in required_skills_lower:
            found = False
            for cand_skill in candidate_skills_lower:
                if req_skill in cand_skill or cand_skill in req_skill:
                    matched_skills.append(req_skill)
                    found = True
                    break
            if not found:
                missing_skills.append(req_skill)
        
        # Calculate coverage percentage
        coverage_percentage = (len(matched_skills) / len(required_skills_lower) * 100) if required_skills_lower else 0
        
        # Find additional skills candidate has
        additional_skills = [
            skill for skill in candidate_skills_lower 
            if skill not in required_skills_lower and 
            not any(req_skill in skill or skill in req_skill for req_skill in required_skills_lower)
        ]
        
        return {
            'matched_skills': matched_skills,
            'missing_skills': missing_skills,
            'additional_skills': additional_skills,
            'coverage_percentage': coverage_percentage,
            'total_required': len(required_skills_lower),
            'total_matched': len(matched_skills)
        }
    
    def generate_candidate_explanation(
        self, 
        candidate: CandidateScore,
        job_description: str,
        required_skills: List[str] = None
    ) -> Dict[str, Any]:
        """
        Generate detailed explanation for a candidate's ranking.
        
        Args:
            candidate: Candidate score object
            job_description: Job description text
            required_skills: List of required skills
            
        Returns:
            Dictionary containing detailed explanation
        """
        explanation = {
            'candidate_name': candidate.candidate_name,
            'overall_score': candidate.overall_score,
            'ranking_position': candidate.ranking_position,
            'strengths': [],
            'weaknesses': [],
            'recommendations': [],
            'detailed_scores': {
                'similarity': candidate.similarity_score,
                'skill_match': candidate.skill_match_score,
                'experience': candidate.experience_match,
                'education': candidate.education_match
            }
        }
        
        # Analyze based on scores
        if candidate.similarity_score > 0.7:
            explanation['strengths'].append(
                f"Strong semantic similarity to job description ({candidate.similarity_score:.1%})"
            )
        elif candidate.similarity_score < 0.4:
            explanation['weaknesses'].append(
                f"Low semantic similarity to job description ({candidate.similarity_score:.1%})"
            )
        
        if candidate.skill_match_score > 0.7:
            explanation['strengths'].append(
                f"Excellent skill match ({candidate.skill_match_score:.1%})"
            )
        elif candidate.skill_match_score < 0.4:
            explanation['weaknesses'].append(
                f"Poor skill match ({candidate.skill_match_score:.1%})"
            )
        
        if candidate.experience_match > 0.8:
            explanation['strengths'].append(
                f"Sufficient experience level ({candidate.experience_match:.1%})"
            )
        elif candidate.experience_match < 0.5:
            explanation['weaknesses'].append(
                f"Insufficient experience ({candidate.experience_match:.1%})"
            )
        
        if candidate.education_match > 0.8:
            explanation['strengths'].append(
                f"Meets education requirements ({candidate.education_match:.1%})"
            )
        elif candidate.education_match < 0.5:
            explanation['weaknesses'].append(
                f"Does not meet education requirements ({candidate.education_match:.1%})"
            )
        
        # Generate recommendations
        if candidate.skill_match_score < 0.6:
            explanation['recommendations'].append(
                "Consider additional training in required skills"
            )
        
        if candidate.experience_match < 0.6:
            explanation['recommendations'].append(
                "May need more experience in relevant areas"
            )
        
        if candidate.overall_score > 0.8:
            explanation['recommendations'].append(
                "Strong candidate - recommend for interview"
            )
        elif candidate.overall_score < 0.4:
            explanation['recommendations'].append(
                "May not be suitable for this position"
            )
        
        return explanation
    
    def compare_candidates(
        self, 
        candidate1: CandidateScore, 
        candidate2: CandidateScore
    ) -> Dict[str, Any]:
        """
        Compare two candidates and explain the difference.
        
        Args:
            candidate1: First candidate
            candidate2: Second candidate
            
        Returns:
            Dictionary with comparison analysis
        """
        comparison = {
            'candidate1': {
                'name': candidate1.candidate_name,
                'score': candidate1.overall_score
            },
            'candidate2': {
                'name': candidate2.candidate_name,
                'score': candidate2.overall_score
            },
            'score_difference': abs(candidate1.overall_score - candidate2.overall_score),
            'better_candidate': None,
            'key_differences': []
        }
        
        # Determine better candidate
        if candidate1.overall_score > candidate2.overall_score:
            comparison['better_candidate'] = candidate1.candidate_name
        else:
            comparison['better_candidate'] = candidate2.candidate_name
        
        # Analyze key differences
        score_components = [
            ('Semantic Similarity', candidate1.similarity_score, candidate2.similarity_score),
            ('Skill Match', candidate1.skill_match_score, candidate2.skill_match_score),
            ('Experience', candidate1.experience_match, candidate2.experience_match),
            ('Education', candidate1.education_match, candidate2.education_match)
        ]
        
        for component, score1, score2 in score_components:
            diff = abs(score1 - score2)
            if diff > 0.1:  # Significant difference
                if score1 > score2:
                    comparison['key_differences'].append(
                        f"{candidate1.candidate_name} scores higher in {component} ({score1:.1%} vs {score2:.1%})"
                    )
                else:
                    comparison['key_differences'].append(
                        f"{candidate2.candidate_name} scores higher in {component} ({score2:.1%} vs {score1:.1%})"
                    )
        
        return comparison
    
    def generate_ranking_summary(
        self, 
        candidates: List[CandidateScore],
        top_k: int = 5
    ) -> Dict[str, Any]:
        """
        Generate a summary of the ranking results.
        
        Args:
            candidates: List of ranked candidates
            top_k: Number of top candidates to analyze
            
        Returns:
            Dictionary with ranking summary
        """
        if not candidates:
            return {'error': 'No candidates provided'}
        
        top_candidates = candidates[:top_k]
        
        summary = {
            'total_candidates': len(candidates),
            'top_candidates_summary': [],
            'score_distribution': {
                'excellent': len([c for c in candidates if c.overall_score > 0.8]),
                'good': len([c for c in candidates if 0.6 < c.overall_score <= 0.8]),
                'average': len([c for c in candidates if 0.4 < c.overall_score <= 0.6]),
                'poor': len([c for c in candidates if c.overall_score <= 0.4])
            },
            'average_scores': {
                'overall': np.mean([c.overall_score for c in candidates]),
                'similarity': np.mean([c.similarity_score for c in candidates]),
                'skill_match': np.mean([c.skill_match_score for c in candidates]),
                'experience': np.mean([c.experience_match for c in candidates]),
                'education': np.mean([c.education_match for c in candidates])
            }
        }
        
        # Analyze top candidates
        for candidate in top_candidates:
            candidate_summary = {
                'rank': candidate.ranking_position,
                'name': candidate.candidate_name,
                'overall_score': candidate.overall_score,
                'key_strengths': []
            }
            
            # Identify key strengths
            if candidate.similarity_score > 0.7:
                candidate_summary['key_strengths'].append('High semantic similarity')
            if candidate.skill_match_score > 0.7:
                candidate_summary['key_strengths'].append('Strong skill match')
            if candidate.experience_match > 0.8:
                candidate_summary['key_strengths'].append('Sufficient experience')
            if candidate.education_match > 0.8:
                candidate_summary['key_strengths'].append('Meets education requirements')
            
            summary['top_candidates_summary'].append(candidate_summary)
        
        return summary
    
    def create_visualization_data(
        self, 
        candidates: List[CandidateScore]
    ) -> Dict[str, Any]:
        """
        Create data for visualizations.
        
        Args:
            candidates: List of candidate scores
            
        Returns:
            Dictionary with visualization data
        """
        if not candidates:
            return {}
        
        # Prepare data for charts
        names = [c.candidate_name for c in candidates[:10]]  # Top 10
        overall_scores = [c.overall_score for c in candidates[:10]]
        similarity_scores = [c.similarity_score for c in candidates[:10]]
        skill_scores = [c.skill_match_score for c in candidates[:10]]
        
        # Score distribution
        score_ranges = ['0-0.2', '0.2-0.4', '0.4-0.6', '0.6-0.8', '0.8-1.0']
        score_counts = [0] * 5
        
        for candidate in candidates:
            score = candidate.overall_score
            if score <= 0.2:
                score_counts[0] += 1
            elif score <= 0.4:
                score_counts[1] += 1
            elif score <= 0.6:
                score_counts[2] += 1
            elif score <= 0.8:
                score_counts[3] += 1
            else:
                score_counts[4] += 1
        
        return {
            'top_candidates_bar_chart': {
                'names': names,
                'overall_scores': overall_scores,
                'similarity_scores': similarity_scores,
                'skill_scores': skill_scores
            },
            'score_distribution_pie_chart': {
                'labels': score_ranges,
                'values': score_counts
            },
            'score_components_radar_chart': {
                'categories': ['Similarity', 'Skills', 'Experience', 'Education'],
                'top_candidate': [
                    candidates[0].similarity_score if candidates else 0,
                    candidates[0].skill_match_score if candidates else 0,
                    candidates[0].experience_match if candidates else 0,
                    candidates[0].education_match if candidates else 0
                ],
                'average_candidate': [
                    np.mean([c.similarity_score for c in candidates]) if candidates else 0,
                    np.mean([c.skill_match_score for c in candidates]) if candidates else 0,
                    np.mean([c.experience_match for c in candidates]) if candidates else 0,
                    np.mean([c.education_match for c in candidates]) if candidates else 0
                ]
            }
        }
