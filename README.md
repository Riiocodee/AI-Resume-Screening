# AI-Based Resume Screening System

An intelligent recruitment assistant that uses NLP and transformer-based embeddings to match resumes with job descriptions and rank candidates based on similarity and relevance.

## Features

- **Multi-format Support**: Accept resumes in PDF and DOCX formats
- **Intelligent Matching**: Uses Sentence-BERT for semantic similarity
- **Explainable AI**: Provides insights into ranking decisions
- **Modern UI**: Clean Streamlit interface for HR professionals
- **Skill Extraction**: Identifies and matches key skills
- **Ranking System**: Scores and ranks candidates automatically

## Installation

1. Clone the repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download spaCy model:
```bash
python -m spacy download en_core_web_sm
```

4. Download NLTK data:
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
```

## Usage

Run the Streamlit app:
```bash
streamlit run app.py
```

## Project Structure

```
├── app.py                 # Main Streamlit application
├── src/
│   ├── __init__.py
│   ├── text_extractor.py  # PDF/DOCX text extraction
│   ├── preprocessor.py    # Text preprocessing
│   ├── embedder.py        # Embedding generation
│   ├── matcher.py         # Similarity matching
│   └── explainer.py       # Explainable AI component
├── data/
│   ├── sample_resumes/    # Sample resume files
│   └── uploads/           # User uploads
├── tests/                 # Test files
└── requirements.txt       # Dependencies
```

## How It Works

1. **Text Extraction**: Extracts text from PDF/DOCX resumes
2. **Preprocessing**: Cleans and normalizes text data
3. **Embedding**: Converts text to vector representations
4. **Matching**: Computes similarity scores
5. **Ranking**: Ranks candidates by relevance
6. **Explanation**: Provides insights into rankings

## Tech Stack

- **Python**: Core programming language
- **Streamlit**: Web interface framework
- **Sentence-BERT**: Text embeddings
- **spaCy/NLTK**: NLP preprocessing
- **Scikit-learn**: Similarity calculations
- **PyPDF2/pdfplumber**: PDF processing
- **python-docx**: DOCX processing

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

MIT License
