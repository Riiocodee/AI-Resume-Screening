"""
Text Extraction Module

Handles extraction of text from PDF and DOCX files.
"""

import os
import logging
from typing import List, Dict, Any
import PyPDF2
import pdfplumber
from docx import Document


class TextExtractor:
    """Extracts text from various document formats."""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def extract_from_pdf(self, file_path: str) -> Dict[str, Any]:
        """
        Extract text from PDF file using multiple methods.
        
        Args:
            file_path: Path to PDF file
            
        Returns:
            Dictionary containing extracted text and metadata
        """
        try:
            # Try pdfplumber first (better for tables and formatting)
            text = self._extract_with_pdfplumber(file_path)
            if text.strip():
                return {
                    'text': text,
                    'method': 'pdfplumber',
                    'success': True,
                    'file_path': file_path
                }
            
            # Fallback to PyPDF2
            text = self._extract_with_pypdf2(file_path)
            if text.strip():
                return {
                    'text': text,
                    'method': 'PyPDF2',
                    'success': True,
                    'file_path': file_path
                }
            
            return {
                'text': '',
                'method': 'none',
                'success': False,
                'file_path': file_path,
                'error': 'No text could be extracted'
            }
            
        except Exception as e:
            self.logger.error(f"Error extracting text from PDF {file_path}: {str(e)}")
            return {
                'text': '',
                'method': 'error',
                'success': False,
                'file_path': file_path,
                'error': str(e)
            }
    
    def _extract_with_pdfplumber(self, file_path: str) -> str:
        """Extract text using pdfplumber."""
        text = ""
        try:
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        except Exception as e:
            self.logger.warning(f"pdfplumber failed for {file_path}: {str(e)}")
        return text
    
    def _extract_with_pypdf2(self, file_path: str) -> str:
        """Extract text using PyPDF2."""
        text = ""
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
        except Exception as e:
            self.logger.warning(f"PyPDF2 failed for {file_path}: {str(e)}")
        return text
    
    def extract_from_docx(self, file_path: str) -> Dict[str, Any]:
        """
        Extract text from DOCX file.
        
        Args:
            file_path: Path to DOCX file
            
        Returns:
            Dictionary containing extracted text and metadata
        """
        try:
            doc = Document(file_path)
            text = ""
            
            # Extract from paragraphs
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            
            # Extract from tables
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        text += cell.text + " "
                    text += "\n"
            
            return {
                'text': text.strip(),
                'method': 'python-docx',
                'success': True,
                'file_path': file_path
            }
            
        except Exception as e:
            self.logger.error(f"Error extracting text from DOCX {file_path}: {str(e)}")
            return {
                'text': '',
                'method': 'error',
                'success': False,
                'file_path': file_path,
                'error': str(e)
            }
    
    def extract_text(self, file_path: str) -> Dict[str, Any]:
        """
        Extract text from file based on its extension.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Dictionary containing extracted text and metadata
        """
        if not os.path.exists(file_path):
            return {
                'text': '',
                'method': 'error',
                'success': False,
                'file_path': file_path,
                'error': 'File does not exist'
            }
        
        file_extension = os.path.splitext(file_path)[1].lower()
        
        if file_extension == '.pdf':
            return self.extract_from_pdf(file_path)
        elif file_extension in ['.docx', '.doc']:
            return self.extract_from_docx(file_path)
        else:
            return {
                'text': '',
                'method': 'error',
                'success': False,
                'file_path': file_path,
                'error': f'Unsupported file format: {file_extension}'
            }
    
    def extract_from_multiple_files(self, file_paths: List[str]) -> List[Dict[str, Any]]:
        """
        Extract text from multiple files.
        
        Args:
            file_paths: List of file paths
            
        Returns:
            List of dictionaries containing extracted text and metadata
        """
        results = []
        for file_path in file_paths:
            result = self.extract_text(file_path)
            results.append(result)
        return results
    
    def get_file_info(self, file_path: str) -> Dict[str, Any]:
        """
        Get basic file information.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Dictionary with file information
        """
        try:
            stat = os.stat(file_path)
            return {
                'file_path': file_path,
                'file_name': os.path.basename(file_path),
                'file_size': stat.st_size,
                'file_extension': os.path.splitext(file_path)[1].lower(),
                'exists': True
            }
        except Exception as e:
            return {
                'file_path': file_path,
                'file_name': os.path.basename(file_path),
                'file_size': 0,
                'file_extension': os.path.splitext(file_path)[1].lower(),
                'exists': False,
                'error': str(e)
            }
