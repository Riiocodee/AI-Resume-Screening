"""
Embedding Generation Module

Handles text embedding generation using transformer models.
"""

import logging
import numpy as np
from typing import List, Dict, Any, Union
from sentence_transformers import SentenceTransformer
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TextEmbedder:
    """Generates text embeddings using various models."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the embedder with a specific model.
        
        Args:
            model_name: Name of the sentence transformer model
        """
        self.logger = logging.getLogger(__name__)
        self.model_name = model_name
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._load_model()
    
    def _load_model(self):
        """Load the sentence transformer model."""
        try:
            self.model = SentenceTransformer(self.model_name, device=self.device)
            self.logger.info(f"Loaded model: {self.model_name} on {self.device}")
        except Exception as e:
            self.logger.error(f"Failed to load model {self.model_name}: {str(e)}")
            raise
    
    def encode_single_text(self, text: str, normalize: bool = True) -> np.ndarray:
        """
        Encode a single text into an embedding.
        
        Args:
            text: Input text
            normalize: Whether to normalize the embedding
            
        Returns:
            Text embedding as numpy array
        """
        if not text or not text.strip():
            return np.zeros(self.model.get_sentence_embedding_dimension())
        
        try:
            embedding = self.model.encode(
                text,
                convert_to_numpy=True,
                normalize_embeddings=normalize,
                show_progress_bar=False
            )
            return embedding
        except Exception as e:
            self.logger.error(f"Error encoding text: {str(e)}")
            return np.zeros(self.model.get_sentence_embedding_dimension())
    
    def encode_multiple_texts(self, texts: List[str], normalize: bool = True) -> np.ndarray:
        """
        Encode multiple texts into embeddings.
        
        Args:
            texts: List of input texts
            normalize: Whether to normalize the embeddings
            
        Returns:
            Array of text embeddings
        """
        if not texts:
            return np.array([])
        
        # Filter out empty texts
        valid_texts = [text if text and text.strip() else "" for text in texts]
        
        try:
            embeddings = self.model.encode(
                valid_texts,
                convert_to_numpy=True,
                normalize_embeddings=normalize,
                show_progress_bar=False,
                batch_size=32
            )
            return embeddings
        except Exception as e:
            self.logger.error(f"Error encoding multiple texts: {str(e)}")
            return np.zeros((len(texts), self.model.get_sentence_embedding_dimension()))
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of the embeddings."""
        if self.model:
            return self.model.get_sentence_embedding_dimension()
        return 0
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        return {
            'model_name': self.model_name,
            'device': self.device,
            'embedding_dimension': self.get_embedding_dimension(),
            'max_sequence_length': getattr(self.model, 'max_seq_length', 512) if self.model else None
        }


class HybridEmbedder:
    """Combines transformer embeddings with TF-IDF for better results."""
    
    def __init__(self, transformer_model: str = "all-MiniLM-L6-v2", tfidf_max_features: int = 5000):
        """
        Initialize hybrid embedder.
        
        Args:
            transformer_model: Name of the transformer model
            tfidf_max_features: Maximum number of TF-IDF features
        """
        self.logger = logging.getLogger(__name__)
        self.transformer_embedder = TextEmbedder(transformer_model)
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=tfidf_max_features,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.8
        )
        self.tfidf_fitted = False
    
    def fit_tfidf(self, texts: List[str]):
        """
        Fit TF-IDF vectorizer on the provided texts.
        
        Args:
            texts: List of texts to fit on
        """
        try:
            # Filter out empty texts
            valid_texts = [text for text in texts if text and text.strip()]
            if valid_texts:
                self.tfidf_vectorizer.fit(valid_texts)
                self.tfidf_fitted = True
                self.logger.info("TF-IDF vectorizer fitted successfully")
        except Exception as e:
            self.logger.error(f"Error fitting TF-IDF: {str(e)}")
    
    def encode_single_text_hybrid(self, text: str, transformer_weight: float = 0.7) -> np.ndarray:
        """
        Encode a single text using hybrid approach.
        
        Args:
            text: Input text
            transformer_weight: Weight for transformer embeddings (0-1)
            
        Returns:
            Hybrid embedding
        """
        # Get transformer embedding
        transformer_emb = self.transformer_embedder.encode_single_text(text)
        
        # Get TF-IDF embedding
        if self.tfidf_fitted and text and text.strip():
            try:
                tfidf_emb = self.tfidf_vectorizer.transform([text]).toarray()[0]
                
                # Pad or truncate to match dimensions if needed
                if len(tfidf_emb) != len(transformer_emb):
                    # Simple approach: pad with zeros or truncate
                    if len(tfidf_emb) < len(transformer_emb):
                        tfidf_emb = np.pad(tfidf_emb, (0, len(transformer_emb) - len(tfidf_emb)))
                    else:
                        tfidf_emb = tfidf_emb[:len(transformer_emb)]
                
                # Combine embeddings
                hybrid_emb = (
                    transformer_weight * transformer_emb + 
                    (1 - transformer_weight) * tfidf_emb
                )
                return hybrid_emb
                
            except Exception as e:
                self.logger.warning(f"Error in TF-IDF encoding, using only transformer: {str(e)}")
        
        return transformer_emb
    
    def encode_multiple_texts_hybrid(
        self, 
        texts: List[str], 
        transformer_weight: float = 0.7
    ) -> np.ndarray:
        """
        Encode multiple texts using hybrid approach.
        
        Args:
            texts: List of input texts
            transformer_weight: Weight for transformer embeddings
            
        Returns:
            Array of hybrid embeddings
        """
        # Get transformer embeddings
        transformer_embs = self.transformer_embedder.encode_multiple_texts(texts)
        
        # Get TF-IDF embeddings
        if self.tfidf_fitted:
            try:
                tfidf_embs = self.tfidf_vectorizer.transform(texts).toarray()
                
                # Ensure dimensions match
                if tfidf_embs.shape[1] != transformer_embs.shape[1]:
                    if tfidf_embs.shape[1] < transformer_embs.shape[1]:
                        padding = transformer_embs.shape[1] - tfidf_embs.shape[1]
                        tfidf_embs = np.pad(tfidf_embs, ((0, 0), (0, padding)), mode='constant')
                    else:
                        tfidf_embs = tfidf_embs[:, :transformer_embs.shape[1]]
                
                # Combine embeddings
                hybrid_embs = (
                    transformer_weight * transformer_embs + 
                    (1 - transformer_weight) * tfidf_embs
                )
                return hybrid_embs
                
            except Exception as e:
                self.logger.warning(f"Error in TF-IDF encoding, using only transformer: {str(e)}")
        
        return transformer_embs


class SkillEmbedder:
    """Specialized embedder for skill matching."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize skill embedder.
        
        Args:
            model_name: Name of the transformer model
        """
        self.logger = logging.getLogger(__name__)
        self.embedder = TextEmbedder(model_name)
        
        # Pre-defined skill categories
        self.skill_categories = {
            'programming': ['python', 'java', 'javascript', 'c++', 'c#', 'ruby', 'php', 'swift', 'kotlin', 'go', 'rust'],
            'web_development': ['html', 'css', 'react', 'angular', 'vue', 'nodejs', 'django', 'flask', 'express'],
            'databases': ['sql', 'nosql', 'mongodb', 'mysql', 'postgresql', 'oracle', 'redis'],
            'cloud': ['aws', 'azure', 'gcp', 'google cloud', 'azure', 'heroku'],
            'devops': ['docker', 'kubernetes', 'jenkins', 'git', 'ci/cd', 'devops'],
            'data_science': ['machine learning', 'deep learning', 'ai', 'data science', 'analytics', 'tensorflow', 'pytorch'],
            'tools': ['excel', 'tableau', 'power bi', 'sap', 'jira', 'confluence']
        }
        
        # Pre-compute skill embeddings
        self.skill_embeddings = {}
        self._compute_skill_embeddings()
    
    def _compute_skill_embeddings(self):
        """Pre-compute embeddings for all skills."""
        all_skills = []
        for category, skills in self.skill_categories.items():
            for skill in skills:
                all_skills.append(skill)
        
        if all_skills:
            embeddings = self.embedder.encode_multiple_texts(all_skills)
            for i, skill in enumerate(all_skills):
                self.skill_embeddings[skill.lower()] = embeddings[i]
    
    def encode_skills(self, skills: List[str]) -> np.ndarray:
        """
        Encode a list of skills.
        
        Args:
            skills: List of skill names
            
        Returns:
            Combined skill embedding
        """
        if not skills:
            return np.zeros(self.embedder.get_embedding_dimension())
        
        skill_embs = []
        for skill in skills:
            skill_lower = skill.lower()
            if skill_lower in self.skill_embeddings:
                skill_embs.append(self.skill_embeddings[skill_lower])
            else:
                # Encode unknown skill
                emb = self.embedder.encode_single_text(skill)
                skill_embs.append(emb)
        
        if skill_embs:
            return np.mean(skill_embs, axis=0)
        else:
            return np.zeros(self.embedder.get_embedding_dimension())
    
    def find_similar_skills(self, skill: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Find similar skills to a given skill.
        
        Args:
            skill: Input skill
            top_k: Number of similar skills to return
            
        Returns:
            List of similar skills with similarity scores
        """
        if skill.lower() not in self.skill_embeddings:
            return []
        
        skill_emb = self.skill_embeddings[skill.lower()]
        similarities = []
        
        for other_skill, other_emb in self.skill_embeddings.items():
            if other_skill != skill.lower():
                similarity = np.dot(skill_emb, other_emb) / (
                    np.linalg.norm(skill_emb) * np.linalg.norm(other_emb)
                )
                similarities.append({
                    'skill': other_skill,
                    'similarity': float(similarity)
                })
        
        # Sort by similarity and return top_k
        similarities.sort(key=lambda x: x['similarity'], reverse=True)
        return similarities[:top_k]
    
    def categorize_skills(self, skills: List[str]) -> Dict[str, List[str]]:
        """
        Categorize skills into predefined categories.
        
        Args:
            skills: List of skills to categorize
            
        Returns:
            Dictionary mapping categories to skill lists
        """
        categorized = {category: [] for category in self.skill_categories.keys()}
        categorized['other'] = []
        
        for skill in skills:
            skill_lower = skill.lower()
            categorized_flag = False
            
            for category, category_skills in self.skill_categories.items():
                if any(cat_skill in skill_lower or skill_lower in cat_skill 
                      for cat_skill in category_skills):
                    categorized[category].append(skill)
                    categorized_flag = True
                    break
            
            if not categorized_flag:
                categorized['other'].append(skill)
        
        return categorized
