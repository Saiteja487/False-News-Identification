"""
Quick start script to verify the installation and run a demo prediction.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))


def check_dependencies():
    """Check if required dependencies are installed."""
    print("=" * 60)
    print("Checking dependencies...")
    print("=" * 60)
    
    dependencies = {
        "numpy": "NumPy",
        "pandas": "Pandas",
        "sklearn": "Scikit-learn",
        "torch": "PyTorch",
        "transformers": "Transformers",
        "fastapi": "FastAPI",
        "nltk": "NLTK",
        "spacy": "spaCy",
    }
    
    missing = []
    for module, name in dependencies.items():
        try:
            __import__(module)
            print(f"  ✓ {name}")
        except ImportError:
            print(f"  ✗ {name} (missing)")
            missing.append(name)
    
    if missing:
        print(f"\nMissing dependencies: {', '.join(missing)}")
        print("Run: pip install -r requirements.txt")
        return False
    
    print("\nAll core dependencies installed!")
    return True


def check_nltk_data():
    """Check if NLTK data is downloaded."""
    print("\n" + "=" * 60)
    print("Checking NLTK data...")
    print("=" * 60)
    
    import nltk
    
    required_data = ['punkt', 'stopwords', 'wordnet']
    missing = []
    
    for dataset in required_data:
        try:
            nltk.data.find(f'tokenizers/{dataset}' if dataset == 'punkt' else f'corpora/{dataset}')
            print(f"  ✓ {dataset}")
        except LookupError:
            print(f"  ✗ {dataset} (missing)")
            missing.append(dataset)
    
    if missing:
        print(f"\nDownloading missing NLTK data...")
        for dataset in missing:
            nltk.download(dataset, quiet=True)
        print("NLTK data downloaded!")
    else:
        print("\nAll NLTK data available!")
    
    return True


def check_spacy_model():
    """Check if spaCy model is available."""
    print("\n" + "=" * 60)
    print("Checking spaCy model...")
    print("=" * 60)
    
    try:
        import spacy
        nlp = spacy.load("en_core_web_sm")
        print("  ✓ en_core_web_sm model loaded")
        return True
    except OSError:
        print("  ✗ en_core_web_sm model not found")
        print("\nTo install, run: python -m spacy download en_core_web_sm")
        return False


def run_demo_prediction():
    """Run a demo prediction."""
    print("\n" + "=" * 60)
    print("Running demo prediction...")
    print("=" * 60)
    
    # Sample texts
    sample_texts = [
        {
            "text": "Scientists at MIT have developed a new algorithm that can predict weather patterns with 95% accuracy using machine learning techniques.",
            "expected": "Likely Real"
        },
        {
            "text": "SHOCKING: You won't BELIEVE what this celebrity did! Click here to find out the TRUTH they don't want you to know!!!",
            "expected": "Likely Fake"
        },
        {
            "text": "The Federal Reserve announced a 0.25% interest rate increase today, citing ongoing concerns about inflation and economic stability.",
            "expected": "Likely Real"
        }
    ]
    
    try:
        from src.preprocessing import LightPreprocessor
        
        preprocessor = LightPreprocessor()
        
        print("\nSample predictions (using basic heuristics for demo):\n")
        
        for i, sample in enumerate(sample_texts, 1):
            text = sample["text"]
            expected = sample["expected"]
            
            # Basic heuristic scoring for demo
            score = 0
            
            # Check for clickbait indicators
            clickbait_words = ['shocking', 'believe', 'truth', 'click', 'secret']
            text_lower = text.lower()
            
            for word in clickbait_words:
                if word in text_lower:
                    score += 0.15
            
            # Check for excessive punctuation
            exclaim_count = text.count('!')
            if exclaim_count > 2:
                score += 0.2
            
            # Check for all caps words
            words = text.split()
            caps_words = sum(1 for w in words if w.isupper() and len(w) > 2)
            if caps_words > 2:
                score += 0.15
            
            # Normalize score
            score = min(score, 1.0)
            
            prediction = "Fake" if score > 0.3 else "Real"
            confidence = score if score > 0.3 else 1 - score
            
            print(f"Sample {i}:")
            print(f"  Text: {text[:80]}...")
            print(f"  Prediction: {prediction} (confidence: {confidence:.1%})")
            print(f"  Expected: {expected}")
            print()
        
        print("Note: This demo uses basic heuristics. Train the full models for accurate predictions!")
        return True
        
    except Exception as e:
        print(f"Error running demo: {e}")
        return False


def print_next_steps():
    """Print next steps for the user."""
    print("\n" + "=" * 60)
    print("Next Steps")
    print("=" * 60)
    print("""
1. Train the models:
   python src/training/train_all_models.py

2. Start the backend server:
   uvicorn src.backend.main:app --reload --host 0.0.0.0 --port 8000

3. Open the frontend:
   Open src/frontend/index.html in your browser
   
   Or serve it:
   python -m http.server 3000 --directory src/frontend

4. Access the API documentation:
   http://localhost:8000/docs

5. Run tests:
   pytest tests/ -v
""")


def main():
    """Run all checks and demo."""
    print("\n" + "=" * 60)
    print("  FAKE NEWS DETECTION SYSTEM - Quick Start")
    print("=" * 60)
    
    # Check dependencies
    if not check_dependencies():
        return 1
    
    # Check NLTK data
    check_nltk_data()
    
    # Check spaCy model
    check_spacy_model()
    
    # Run demo
    run_demo_prediction()
    
    # Print next steps
    print_next_steps()
    
    print("\n✓ Quick start complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
