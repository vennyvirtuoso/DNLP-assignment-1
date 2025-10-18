import pickle
import math
import nltk
from collections import defaultdict, Counter
from typing import List, Tuple, Dict
import pandas as pd

# Download required NLTK data
try:
    nltk.word_tokenize("test")
except LookupError:
    nltk.download('punkt')
    nltk.download("punkt_tab")

# ================================
# HMM TAGGER CLASS (for loading)
# ================================

class HMMTagger:
    def __init__(self, smoothing=1.0):
        self.smoothing = smoothing
        self.tags = []
        self.vocab = set()
        self.pi = {}               # initial tag probabilities
        self.A = defaultdict(dict) # transition probs
        self.B = defaultdict(dict) # emission probs
        # For decoding efficiently, store logs
        self.log_pi = {}
        self.log_A = defaultdict(dict)
        self.log_B = defaultdict(dict)

    def viterbi(self, sentence_words):
        """Viterbi algorithm for POS tagging"""
        UNK = "<UNK>"
        # Map OOV to UNK
        obs = [w if w in self.vocab else UNK for w in sentence_words]
        n = len(obs)
        if n == 0:
            return []
        
        V = [{} for _ in range(n)]
        backpointer = [{} for _ in range(n)]
        
        # Initialization
        first_word = obs[0]
        for tag in self.tags:
            emit_log = self.log_B[tag].get(first_word, math.log(1e-12))
            V[0][tag] = self.log_pi[tag] + emit_log
        
        # Recursion
        for t in range(1, n):
            word_t = obs[t]
            for tag in self.tags:
                emit_log = self.log_B[tag].get(word_t, math.log(1e-12))
                best_score = -math.inf
                best_prev = None
                for prev_tag in self.tags:
                    score = V[t-1][prev_tag] + self.log_A[prev_tag][tag] + emit_log
                    if score > best_score:
                        best_score = score
                        best_prev = prev_tag
                V[t][tag] = best_score
                backpointer[t][tag] = best_prev
        
        # Termination and backtrace
        last_tag = max(self.tags, key=lambda tag: V[-1][tag])
        path = [last_tag]
        for t in range(n-1, 0, -1):
            path.append(backpointer[t][path[-1]])
        path.reverse()
        return path

    def predict(self, sents_words: List[List[str]]) -> List[List[str]]:
        """Predict POS tags for multiple sentences"""
        return [self.viterbi(words) for words in sents_words]

# ================================
# MODEL LOADING FUNCTIONS
# ================================

def load_hmm_model(model_path: str):
    """
    Load the saved HMM model and return the model with metadata
    
    Args:
        model_path: Path to the saved .pkl file
    
    Returns:
        Tuple of (hmm_model, vocab, tags, word_counts)
    """
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    
    hmm_model = model_data['hmm_model']
    vocab = model_data['vocab']
    tags = model_data['tags']
    word_counts = model_data['word_counts']
    
    print(f"Loaded HMM model with {len(tags)} POS tags")
    print(f"Vocabulary size: {len(hmm_model.vocab)} words")
    print(f"Available tags: {', '.join(sorted(tags))}")
    
    return hmm_model, vocab, tags, word_counts

# ================================
# INFERENCE FUNCTIONS
# ================================

def preprocess_text(text: str, lowercase: bool = True) -> List[str]:
    """
    Tokenize and optionally lowercase input text
    
    Args:
        text: Raw input text
        lowercase: Whether to convert to lowercase
    
    Returns:
        List of tokens
    """
    tokens = nltk.word_tokenize(text)
    if lowercase:
        tokens = [w.lower() for w in tokens]
    return tokens

def tag_sentence(hmm_model: HMMTagger, text: str, lowercase: bool = True) -> List[Tuple[str, str]]:
    """
    Tag a single sentence with POS tags
    
    Args:
        hmm_model: Trained HMM tagger
        text: Input sentence as string
        lowercase: Whether to convert to lowercase
    
    Returns:
        List of (word, tag) tuples
    """
    tokens = preprocess_text(text, lowercase=lowercase)
    tags = hmm_model.viterbi(tokens)
    return list(zip(tokens, tags))

def tag_sentences(hmm_model: HMMTagger, sentences: List[str], lowercase: bool = True) -> List[List[Tuple[str, str]]]:
    """
    Tag multiple sentences with POS tags
    
    Args:
        hmm_model: Trained HMM tagger
        sentences: List of input sentences as strings
        lowercase: Whether to convert to lowercase
    
    Returns:
        List of sentences, each containing (word, tag) tuples
    """
    results = []
    for sentence in sentences:
        tagged = tag_sentence(hmm_model, sentence, lowercase=lowercase)
        results.append(tagged)
    return results

def predict_tags_only(hmm_model: HMMTagger, sentences: List[List[str]]) -> List[List[str]]:
    """
    Predict only POS tags for pre-tokenized sentences
    
    Args:
        hmm_model: Trained HMM tagger
        sentences: List of sentences, each being a list of words
    
    Returns:
        List of tag sequences
    """
    return hmm_model.predict(sentences)

def batch_tag_from_file(hmm_model: HMMTagger, input_file: str, output_file: str, lowercase: bool = True):
    """
    Tag sentences from a text file and save results to CSV
    
    Args:
        hmm_model: Trained HMM tagger
        input_file: Path to input text file (one sentence per line)
        output_file: Path to output CSV file
        lowercase: Whether to convert to lowercase
    """
    with open(input_file, 'r', encoding='utf-8') as f:
        sentences = [line.strip() for line in f if line.strip()]
    
    results = []
    for i, sentence in enumerate(sentences):
        tagged = tag_sentence(hmm_model, sentence, lowercase=lowercase)
        words = [word for word, tag in tagged]
        tags = [tag for word, tag in tagged]
        
        results.append({
            'sentence_id': i + 1,
            'sentence': ' '.join(words),
            'words': words,
            'tags': tags,
            'tagged_pairs': ' '.join([f"{w}/{t}" for w, t in tagged])
        })
    
    df = pd.DataFrame(results)
    df.to_csv(output_file, index=False)
    print(f"Tagged {len(sentences)} sentences and saved to {output_file}")

# ================================
# EXAMPLE USAGE AND DEMO
# ================================

def demo_inference(model_path: str):
    """Demonstrate model inference capabilities"""
    
    # Load the model
    hmm_model, vocab, tags, word_counts = load_hmm_model(model_path)
    
    print("\n" + "="*60)
    print("HMM POS TAGGER - INFERENCE DEMO")
    print("="*60)
    
    # Example 1: Single sentence tagging
    print("\n1. Single Sentence Tagging:")
    test_sentence = "The quick brown fox jumps over the lazy dog."
    tagged = tag_sentence(hmm_model, test_sentence)
    print(f"Input: {test_sentence}")
    print("Tagged:")
    for word, tag in tagged:
        print(f"  {word:12} -> {tag}")
    
    # Example 2: Multiple sentences
    print("\n2. Multiple Sentences:")
    test_sentences = [
        "I love natural language processing.",
        "Machine learning is fascinating.",
        "The researchers published their findings."
    ]
    
    all_tagged = tag_sentences(hmm_model, test_sentences)
    for i, (sentence, tagged) in enumerate(zip(test_sentences, all_tagged)):
        print(f"\nSentence {i+1}: {sentence}")
        print("Tags: " + " ".join([tag for _, tag in tagged]))
    
    # Example 3: Pre-tokenized input
    print("\n3. Pre-tokenized Input:")
    tokenized_sentences = [
        ['The', 'cat', 'sat', 'on', 'the', 'mat'],
        ['John', 'went', 'to', 'New', 'York']
    ]
    
    predicted_tags = predict_tags_only(hmm_model, tokenized_sentences)
    for words, tags in zip(tokenized_sentences, predicted_tags):
        print(f"Words: {' '.join(words)}")
        print(f"Tags:  {' '.join(tags)}")
        print()
    
    # Example 4: Show tag distribution
    print("4. Available POS Tags:")
    print(f"Total tags: {len(tags)}")
    print("Tags: " + ", ".join(sorted(tags)))
    
    return hmm_model

# ================================
# MAIN EXECUTION
# ================================

if __name__ == "__main__":
    # Path to your saved model
    MODEL_PATH = '/home/DNLP/hmm_pos_tagger.pkl'
    
    try:
        # Run demonstration
        model = demo_inference(MODEL_PATH)
        
        # Interactive mode
        print("\n" + "="*60)
        print("INTERACTIVE MODE - Enter sentences to tag (or 'quit' to exit):")
        print("="*60)
        
        while True:
            user_input = input("\nEnter sentence: ").strip()
            if user_input.lower() in ['quit', 'exit', 'q']:
                break
            if user_input:
                tagged = tag_sentence(model, user_input)
                print("\nTagged result:")
                for word, tag in tagged:
                    print(f"  {word:15} -> {tag}")
        
    except FileNotFoundError:
        print(f"Model file '{MODEL_PATH}' not found. Please run the training script first.")
    except Exception as e:
        print(f"Error loading model: {e}")
