"""
Text Preprocessing Module

Handles text cleaning, normalization, and skill extraction.
"""

import re
import string
import logging
from typing import List, Dict, Any, Set
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer
import spacy


class TextPreprocessor:
    """Preprocesses text for resume screening."""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.lemmatizer = WordNetLemmatizer()
        
        # Download required NLTK data
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')
        
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords')
        
        try:
            nltk.data.find('corpora/wordnet')
        except LookupError:
            nltk.download('wordnet')
        
        # Load spaCy model
        try:
            self.nlp = spacy.load("en_core_web_sm")
            self.logger.info("spaCy model loaded successfully")
        except (OSError, ImportError) as e:
            self.logger.warning(f"spaCy model not available: {str(e)}. Some features will be limited.")
            self.nlp = None
        
        # Common technical skills and keywords
        self.technical_skills = {
            'python', 'java', 'javascript', 'c++', 'c#', 'ruby', 'php', 'swift',
            'kotlin', 'scala', 'go', 'rust', 'typescript', 'html', 'css', 'sql',
            'nosql', 'mongodb', 'mysql', 'postgresql', 'oracle', 'redis', 'elasticsearch',
            'react', 'angular', 'vue', 'nodejs', 'django', 'flask', 'spring', 'express',
            'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'jenkins', 'git', 'linux',
            'machine learning', 'deep learning', 'ai', 'artificial intelligence',
            'data science', 'analytics', 'tensorflow', 'pytorch', 'keras', 'scikit-learn',
            'pandas', 'numpy', 'matplotlib', 'tableau', 'power bi', 'excel', 'sap',
            'agile', 'scrum', 'devops', 'ci/cd', 'microservices', 'rest api', 'graphql'
        }
        
        # Common soft skills
        self.soft_skills = {
            'leadership', 'communication', 'teamwork', 'problem solving', 'critical thinking',
            'creativity', 'adaptability', 'time management', 'project management', 'analytical',
            'collaboration', 'interpersonal', 'presentation', 'negotiation', 'decision making',
            'strategic planning', 'mentoring', 'coaching', 'delegation', 'conflict resolution'
        }
        
        # Stop words (customized for resumes)
        self.stop_words = set(stopwords.words('english'))
        # Remove some common resume words from stop words
        resume_specific_words = {'experience', 'skills', 'project', 'work', 'team', 'developed'}
        self.stop_words -= resume_specific_words
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text.
        
        Args:
            text: Raw text input
            
        Returns:
            Cleaned text
        """
        if not text:
            return ""
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove email addresses (optional, keep for now as they might be relevant)
        # text = re.sub(r'\S+@\S+', '', text)
        
        # Remove phone numbers (optional)
        # text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '', text)
        
        # Remove special characters but keep important ones
        text = re.sub(r'[^\w\s\-\.\,\!\?\;\:]', ' ', text)
        
        # Remove multiple spaces
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()
    
    def tokenize_text(self, text: str) -> List[str]:
        """
        Tokenize text into words.
        
        Args:
            text: Input text
            
        Returns:
            List of tokens
        """
        if not text:
            return []
        
        # Tokenize
        tokens = word_tokenize(text.lower())
        
        # Remove punctuation
        tokens = [token for token in tokens if token not in string.punctuation]
        
        # Remove stop words
        tokens = [token for token in tokens if token not in self.stop_words]
        
        # Remove single characters (except 'a', 'i')
        tokens = [token for token in tokens if len(token) > 1 or token in ['a', 'i']]
        
        return tokens
    
    def lemmatize_tokens(self, tokens: List[str]) -> List[str]:
        """
        Lemmatize tokens to their base form.
        
        Args:
            tokens: List of tokens
            
        Returns:
            List of lemmatized tokens
        """
        return [self.lemmatizer.lemmatize(token) for token in tokens]
    
    def preprocess_text(self, text: str, lemmatize: bool = True) -> Dict[str, Any]:
        """
        Complete preprocessing pipeline.
        
        Args:
            text: Raw text input
            lemmatize: Whether to apply lemmatization
            
        Returns:
            Dictionary with processed text and metadata
        """
        # Clean text
        cleaned_text = self.clean_text(text)
        
        # Tokenize
        tokens = self.tokenize_text(cleaned_text)
        
        # Lemmatize if requested
        if lemmatize:
            tokens = self.lemmatize_tokens(tokens)
        
        # Join tokens back to text
        processed_text = ' '.join(tokens)
        
        return {
            'original_text': text,
            'cleaned_text': cleaned_text,
            'tokens': tokens,
            'processed_text': processed_text,
            'token_count': len(tokens),
            'unique_tokens': len(set(tokens))
        }
    
    def extract_skills(self, text: str) -> Dict[str, List[str]]:
        """
        Extract technical and soft skills from text.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with extracted skills
        """
        text_lower = text.lower()
        tokens = set(self.tokenize_text(text_lower))
        
        # Find technical skills
        found_technical = []
        for skill in self.technical_skills:
            # Check for multi-word skills
            if ' ' in skill:
                if skill in text_lower:
                    found_technical.append(skill)
            else:
                if skill in tokens:
                    found_technical.append(skill)
        
        # Find soft skills
        found_soft = []
        for skill in self.soft_skills:
            if ' ' in skill:
                if skill in text_lower:
                    found_soft.append(skill)
            else:
                if skill in tokens:
                    found_soft.append(skill)
        
        return {
            'technical_skills': found_technical,
            'soft_skills': found_soft,
            'all_skills': found_technical + found_soft
        }
    
    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """
        Extract named entities using spaCy.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with extracted entities
        """
        if not self.nlp:
            return {'error': 'spaCy model not available'}
        
        doc = self.nlp(text)
        
        entities = {
            'persons': [],
            'organizations': [],
            'locations': [],
            'dates': [],
            'degrees': [],
            'languages': []
        }
        
        for ent in doc.ents:
            if ent.label_ == 'PERSON':
                entities['persons'].append(ent.text)
            elif ent.label_ == 'ORG':
                entities['organizations'].append(ent.text)
            elif ent.label_ in ['GPE', 'LOC']:
                entities['locations'].append(ent.text)
            elif ent.label_ == 'DATE':
                entities['dates'].append(ent.text)
        
        # Extract education-related keywords
        education_keywords = ['bachelor', 'master', 'phd', 'doctorate', 'degree', 'diploma', 'certification']
        for sent in doc.sents:
            sent_text = sent.text.lower()
            for keyword in education_keywords:
                if keyword in sent_text:
                    entities['degrees'].append(sent.text.strip())
                    break
        
        # Extract programming languages
        programming_languages = ['python', 'java', 'javascript', 'c++', 'c#', 'ruby', 'php', 'swift', 'kotlin']
        for lang in programming_languages:
            if lang in text.lower():
                entities['languages'].append(lang)
        
        return entities
    
    def calculate_text_statistics(self, text: str) -> Dict[str, Any]:
        """
        Calculate various text statistics.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with text statistics
        """
        if not text:
            return {
                'char_count': 0,
                'word_count': 0,
                'sentence_count': 0,
                'avg_word_length': 0,
                'avg_sentence_length': 0
            }
        
        # Basic counts
        char_count = len(text)
        word_count = len(text.split())
        sentences = sent_tokenize(text)
        sentence_count = len(sentences)
        
        # Average calculations
        avg_word_length = sum(len(word) for word in text.split()) / word_count if word_count > 0 else 0
        avg_sentence_length = word_count / sentence_count if sentence_count > 0 else 0
        
        return {
            'char_count': char_count,
            'word_count': word_count,
            'sentence_count': sentence_count,
            'avg_word_length': round(avg_word_length, 2),
            'avg_sentence_length': round(avg_sentence_length, 2)
        }
    
    def process_resume(self, text: str) -> Dict[str, Any]:
        """
        Complete resume processing pipeline.
        
        Args:
            text: Resume text
            
        Returns:
            Dictionary with all processed information
        """
        # Preprocess text
        processed = self.preprocess_text(text)
        
        # Extract skills
        skills = self.extract_skills(text)
        
        # Extract entities
        entities = self.extract_entities(text)
        
        # Calculate statistics
        stats = self.calculate_text_statistics(text)
        
        return {
            'processed_text': processed,
            'skills': skills,
            'entities': entities,
            'statistics': stats
        }
