"""
Similarity Matching and Ranking Module

Handles similarity computation and candidate ranking.
"""

import logging
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd
from dataclasses import dataclass
from enum import Enum

from .embedder import TextEmbedder, HybridEmbedder, SkillEmbedder


class MatchingStrategy(Enum):
    """Different matching strategies."""
    SEMANTIC = "semantic"
    HYBRID = "hybrid"
    SKILL_BASED = "skill_based"
    KEYWORD = "keyword"


@dataclass
class CandidateScore:
    """Data class for candidate scoring results."""
    candidate_id: str
    candidate_name: str
    similarity_score: float
    skill_match_score: float
    experience_match: float
    education_match: float
    overall_score: float
    ranking_position: int
    details: Dict[str, Any]


class ResumeMatcher:
    """Matches resumes with job descriptions and ranks candidates."""
    
    def __init__(self, strategy: MatchingStrategy = MatchingStrategy.HYBRID):
        """
        Initialize the resume matcher.
        
        Args:
            strategy: Matching strategy to use
        """
        self.logger = logging.getLogger(__name__)
        self.strategy = strategy
        
        # Initialize embedders based on strategy
        if strategy == MatchingStrategy.HYBRID:
            self.embedder = HybridEmbedder()
        elif strategy == MatchingStrategy.SKILL_BASED:
            self.embedder = SkillEmbedder()
        else:
            self.embedder = TextEmbedder()
        
        # TF-IDF for keyword matching
        self.tfidf_vectorizer = TfidfVectorizer(
            stop_words='english',
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.9
        )
        
        # Weight configuration
        self.weights = {
            'semantic_similarity': 0.4,
            'skill_match': 0.3,
            'experience_match': 0.2,
            'education_match': 0.1
        }
    
    def set_weights(self, **kwargs):
        """Update scoring weights."""
        for key, value in kwargs.items():
            if key in self.weights:
                self.weights[key] = value
        
        # Normalize weights
        total = sum(self.weights.values())
        for key in self.weights:
            self.weights[key] /= total
    
    def compute_semantic_similarity(
        self, 
        resume_texts: List[str], 
        job_description: str
    ) -> np.ndarray:
        """
        Compute semantic similarity between resumes and job description.
        
        Args:
            resume_texts: List of resume texts
            job_description: Job description text
            
        Returns:
            Array of similarity scores
        """
        if not resume_texts or not job_description:
            return np.zeros(len(resume_texts))
        
        try:
            # Fit TF-IDF if using hybrid strategy
            if self.strategy == MatchingStrategy.HYBRID:
                self.embedder.fit_tfidf(resume_texts + [job_description])
            
            # Encode job description
            if self.strategy == MatchingStrategy.HYBRID:
                job_emb = self.embedder.encode_single_text_hybrid(job_description)
                resume_embs = self.embedder.encode_multiple_texts_hybrid(resume_texts)
            else:
                job_emb = self.embedder.encode_single_text(job_description)
                resume_embs = self.embedder.encode_multiple_texts(resume_texts)
            
            # Compute cosine similarity
            similarities = cosine_similarity(
                resume_embs.reshape(-1, 1),
                job_emb.reshape(1, -1)
            ).flatten()
            
            return similarities
            
        except Exception as e:
            self.logger.error(f"Error computing semantic similarity: {str(e)}")
            return np.zeros(len(resume_texts))
    
    def compute_keyword_similarity(
        self, 
        resume_texts: List[str], 
        job_description: str
    ) -> np.ndarray:
        """
        Compute keyword-based similarity using TF-IDF.
        
        Args:
            resume_texts: List of resume texts
            job_description: Job description text
            
        Returns:
            Array of similarity scores
        """
        try:
            # Combine all texts for TF-IDF fitting
            all_texts = resume_texts + [job_description]
            
            # Fit TF-IDF
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(all_texts)
            
            # Separate job description and resumes
            job_tfidf = tfidf_matrix[-1:]  # Last element is job description
            resume_tfidf = tfidf_matrix[:-1]  # All except last
            
            # Compute cosine similarity
            similarities = cosine_similarity(resume_tfidf, job_tfidf).flatten()
            
            return similarities
            
        except Exception as e:
            self.logger.error(f"Error computing keyword similarity: {str(e)}")
            return np.zeros(len(resume_texts))
    
    def compute_skill_match_score(
        self, 
        resume_skills: List[List[str]], 
        job_skills: List[str]
    ) -> np.ndarray:
        """
        Compute skill matching scores.
        
        Args:
            resume_skills: List of skill lists for each resume
            job_skills: List of required job skills
            
        Returns:
            Array of skill match scores
        """
        if not job_skills:
            return np.zeros(len(resume_skills))
        
        job_skills_set = set(skill.lower() for skill in job_skills)
        scores = []
        
        for skills in resume_skills:
            if not skills:
                scores.append(0.0)
                continue
            
            resume_skills_set = set(skill.lower() for skill in skills)
            
            # Calculate Jaccard similarity
            intersection = len(job_skills_set.intersection(resume_skills_set))
            union = len(job_skills_set.union(resume_skills_set))
            
            if union > 0:
                score = intersection / union
            else:
                score = 0.0
            
            scores.append(score)
        
        return np.array(scores)
    
    def extract_experience_years(self, text: str) -> float:
        """
        Extract years of experience from text.
        
        Args:
            text: Resume text
            
        Returns:
            Estimated years of experience
        """
        import re
        
        # Look for patterns like "5 years", "5+ years", "5-7 years"
        patterns = [
            r'(\d+)\+?\s*(?:years?|yrs?)',
            r'(\d+)\s*-\s*(\d+)\s*(?:years?|yrs?)',
            r'experience[:\s]*(\d+)\+?\s*(?:years?|yrs?)'
        ]
        
        max_years = 0
        
        for pattern in patterns:
            matches = re.findall(pattern, text.lower())
            for match in matches:
                if isinstance(match, tuple):
                    # Handle range like "5-7 years"
                    years = max(int(match[0]), int(match[1]))
                else:
                    years = int(match)
                
                max_years = max(max_years, years)
        
        return float(max_years)
    
    def compute_experience_match(
        self, 
        resume_texts: List[str], 
        required_experience: float
    ) -> np.ndarray:
        """
        Compute experience matching scores.
        
        Args:
            resume_texts: List of resume texts
            required_experience: Required years of experience
            
        Returns:
            Array of experience match scores
        """
        if required_experience <= 0:
            return np.ones(len(resume_texts))
        
        scores = []
        
        for text in resume_texts:
            experience = self.extract_experience_years(text)
            
            if experience >= required_experience:
                score = 1.0
            else:
                score = experience / required_experience
            
            scores.append(min(score, 1.0))
        
        return np.array(scores)
    
    def compute_education_match(
        self, 
        resume_texts: List[str], 
        required_education: str
    ) -> np.ndarray:
        """
        Compute education matching scores.
        
        Args:
            resume_texts: List of resume texts
            required_education: Required education level
            
        Returns:
            Array of education match scores
        """
        education_levels = {
            'high school': 1,
            'associate': 2,
            'bachelor': 3,
            'master': 4,
            'phd': 5,
            'doctorate': 5
        }
        
        required_level = education_levels.get(required_education.lower(), 3)
        scores = []
        
        for text in resume_texts:
            text_lower = text.lower()
            found_level = 1  # Default to high school
            
            for level, value in education_levels.items():
                if level in text_lower:
                    found_level = max(found_level, value)
            
            if found_level >= required_level:
                score = 1.0
            else:
                score = found_level / required_level
            
            scores.append(score)
        
        return np.array(scores)
    
    def rank_candidates(
        self,
        candidates: List[Dict[str, Any]],
        job_description: str,
        job_skills: List[str] = None,
        required_experience: float = 0.0,
        required_education: str = "bachelor"
    ) -> List[CandidateScore]:
        """
        Rank candidates based on job description.
        
        Args:
            candidates: List of candidate dictionaries
            job_description: Job description text
            job_skills: List of required skills
            required_experience: Required years of experience
            required_education: Required education level
            
        Returns:
            List of ranked candidates with scores
        """
        if not candidates:
            return []
        
        # Extract resume texts and skills
        resume_texts = []
        resume_skills = []
        
        for candidate in candidates:
            resume_texts.append(candidate.get('text', ''))
            resume_skills.append(candidate.get('skills', []))
        
        # Compute various similarity scores
        semantic_scores = self.compute_semantic_similarity(resume_texts, job_description)
        keyword_scores = self.compute_keyword_similarity(resume_texts, job_description)
        
        # Combine semantic and keyword scores
        if self.strategy == MatchingStrategy.KEYWORD:
            similarity_scores = keyword_scores
        else:
            similarity_scores = (semantic_scores + keyword_scores) / 2
        
        # Compute skill match scores
        skill_scores = self.compute_skill_match_score(resume_skills, job_skills or [])
        
        # Compute experience match scores
        experience_scores = self.compute_experience_match(resume_texts, required_experience)
        
        # Compute education match scores
        education_scores = self.compute_education_match(resume_texts, required_education)
        
        # Calculate overall scores
        candidate_scores = []
        for i, candidate in enumerate(candidates):
            overall_score = (
                self.weights['semantic_similarity'] * similarity_scores[i] +
                self.weights['skill_match'] * skill_scores[i] +
                self.weights['experience_match'] * experience_scores[i] +
                self.weights['education_match'] * education_scores[i]
            )
            
            score_obj = CandidateScore(
                candidate_id=candidate.get('id', f'candidate_{i}'),
                candidate_name=candidate.get('name', f'Candidate {i+1}'),
                similarity_score=float(similarity_scores[i]),
                skill_match_score=float(skill_scores[i]),
                experience_match=float(experience_scores[i]),
                education_match=float(education_scores[i]),
                overall_score=float(overall_score),
                ranking_position=0,  # Will be set after sorting
                details={
                    'semantic_score': float(semantic_scores[i]),
                    'keyword_score': float(keyword_scores[i]),
                    'file_path': candidate.get('file_path', ''),
                    'extracted_skills': resume_skills[i]
                }
            )
            candidate_scores.append(score_obj)
        
        # Sort by overall score
        candidate_scores.sort(key=lambda x: x.overall_score, reverse=True)
        
        # Assign ranking positions
        for i, score in enumerate(candidate_scores):
            score.ranking_position = i + 1
        
        return candidate_scores
    
    def get_top_candidates(
        self, 
        candidates: List[CandidateScore], 
        top_k: int = 10
    ) -> List[CandidateScore]:
        """
        Get top k candidates.
        
        Args:
            candidates: List of candidate scores
            top_k: Number of top candidates to return
            
        Returns:
            List of top candidates
        """
        return candidates[:top_k]
    
    def filter_candidates(
        self, 
        candidates: List[CandidateScore], 
        min_score: float = 0.5
    ) -> List[CandidateScore]:
        """
        Filter candidates by minimum score.
        
        Args:
            candidates: List of candidate scores
            min_score: Minimum score threshold
            
        Returns:
            List of filtered candidates
        """
        return [c for c in candidates if c.overall_score >= min_score]
    
    def generate_ranking_report(self, candidates: List[CandidateScore]) -> Dict[str, Any]:
        """
        Generate a comprehensive ranking report.
        
        Args:
            candidates: List of ranked candidates
            
        Returns:
            Dictionary containing ranking statistics and insights
        """
        if not candidates:
            return {'error': 'No candidates provided'}
        
        scores = [c.overall_score for c in candidates]
        
        report = {
            'total_candidates': len(candidates),
            'score_statistics': {
                'mean': np.mean(scores),
                'median': np.median(scores),
                'std': np.std(scores),
                'min': np.min(scores),
                'max': np.max(scores)
            },
            'score_distribution': {
                'excellent (>0.8)': len([s for s in scores if s > 0.8]),
                'good (0.6-0.8)': len([s for s in scores if 0.6 <= s <= 0.8]),
                'average (0.4-0.6)': len([s for s in scores if 0.4 <= s < 0.6]),
                'poor (<0.4)': len([s for s in scores if s < 0.4])
            },
            'top_5_candidates': [
                {
                    'rank': c.ranking_position,
                    'name': c.candidate_name,
                    'score': c.overall_score
                }
                for c in candidates[:5]
            ]
        }
        
        return report
