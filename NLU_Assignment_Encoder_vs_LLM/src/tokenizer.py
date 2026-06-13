"""
Text Preprocessing and Tokenization Module
Custom tokenizer with vocabulary building for NLU tasks
"""

import re
import json
import numpy as np
from collections import Counter
from typing import List, Dict, Tuple, Optional, Union


class SimpleTokenizer:
    """
    Custom tokenizer for NLU tasks with vocabulary management.
    Implements word-level tokenization with special token handling.
    """
    
    # Special tokens
    PAD_TOKEN = "[PAD]"
    UNK_TOKEN = "[UNK]"
    CLS_TOKEN = "[CLS]"
    SEP_TOKEN = "[SEP]"
    
    def __init__(self, vocab_size: int = 10000, min_freq: int = 1):
        self.vocab_size = vocab_size
        self.min_freq = min_freq
        
        # Initialize with special tokens
        self.special_tokens = [self.PAD_TOKEN, self.UNK_TOKEN, self.CLS_TOKEN, self.SEP_TOKEN]
        self.word_to_id: Dict[str, int] = {}
        self.id_to_word: Dict[int, str] = {}
        self.word_freq: Counter = Counter()
        
        self._initialize_special_tokens()
    
    def _initialize_special_tokens(self):
        """Initialize vocabulary with special tokens"""
        for idx, token in enumerate(self.special_tokens):
            self.word_to_id[token] = idx
            self.id_to_word[idx] = token
    
    @property
    def vocab_length(self) -> int:
        """Return current vocabulary size"""
        return len(self.word_to_id)
    
    @property
    def pad_token_id(self) -> int:
        return self.word_to_id[self.PAD_TOKEN]
    
    @property
    def unk_token_id(self) -> int:
        return self.word_to_id[self.UNK_TOKEN]
    
    @property
    def cls_token_id(self) -> int:
        return self.word_to_id[self.CLS_TOKEN]
    
    @property
    def sep_token_id(self) -> int:
        return self.word_to_id[self.SEP_TOKEN]
    
    def preprocess_text(self, text: str) -> str:
        """
        Preprocess text before tokenization.
        - Convert to lowercase
        - Normalize whitespace
        - Handle special patterns (prices, order IDs, etc.)
        """
        # Convert to lowercase
        text = text.lower()
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Preserve special patterns by adding spaces around them
        # Prices: $XX, $XX.XX
        text = re.sub(r'(\$\d+(?:\.\d{2})?)', r' \1 ', text)
        
        # Order IDs: #XXXX, ORD-XXX, etc.
        text = re.sub(r'(#[A-Za-z0-9\-]+)', r' \1 ', text)
        text = re.sub(r'([A-Z]+-\d+(?:-[A-Z0-9]+)?)', r' \1 ', text, flags=re.IGNORECASE)
        
        # Coupon codes (preserve uppercase)
        text = re.sub(r'\b([A-Z0-9]{4,})\b', lambda m: f' {m.group(1).upper()} ', text, flags=re.IGNORECASE)
        
        # Clean up extra spaces
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize(self, text: str, add_special_tokens: bool = True) -> List[str]:
        """
        Tokenize text into list of tokens.
        
        Args:
            text: Input text to tokenize
            add_special_tokens: Whether to add [CLS] and [SEP] tokens
        
        Returns:
            List of tokens
        """
        # Preprocess
        text = self.preprocess_text(text)
        
        # Simple word-level tokenization
        # Split on whitespace and punctuation while keeping punctuation as tokens
        tokens = re.findall(r"[\w']+|[.,!?;:\-#$%&@]", text)
        
        if add_special_tokens:
            tokens = [self.CLS_TOKEN] + tokens + [self.SEP_TOKEN]
        
        return tokens
    
    def build_vocab(self, texts: List[str], save_path: Optional[str] = None):
        """
        Build vocabulary from a list of texts.
        
        Args:
            texts: List of text strings
            save_path: Optional path to save vocabulary
        """
        # Reset vocabulary (keep special tokens)
        self._initialize_special_tokens()
        self.word_freq = Counter()
        
        # Count word frequencies
        for text in texts:
            tokens = self.tokenize(text, add_special_tokens=False)
            self.word_freq.update(tokens)
        
        # Add words to vocabulary (sorted by frequency)
        current_idx = len(self.special_tokens)
        for word, freq in self.word_freq.most_common():
            if freq < self.min_freq:
                continue
            if current_idx >= self.vocab_size:
                break
            if word not in self.word_to_id:
                self.word_to_id[word] = current_idx
                self.id_to_word[current_idx] = word
                current_idx += 1
        
        print(f"Vocabulary built: {self.vocab_length} tokens")
        print(f"  Words with freq >= {self.min_freq}: {len([w for w, f in self.word_freq.items() if f >= self.min_freq])}")
        
        if save_path:
            self.save_vocab(save_path)
    
    def encode(self, text: str, max_length: Optional[int] = None, 
               add_special_tokens: bool = True, padding: bool = False,
               truncation: bool = True) -> Dict[str, List[int]]:
        """
        Encode text to token IDs.
        
        Args:
            text: Input text
            max_length: Maximum sequence length
            add_special_tokens: Whether to add [CLS] and [SEP]
            padding: Whether to pad to max_length
            truncation: Whether to truncate to max_length
        
        Returns:
            Dictionary with input_ids and attention_mask
        """
        tokens = self.tokenize(text, add_special_tokens=add_special_tokens)
        
        # Convert to IDs
        input_ids = [self.word_to_id.get(token, self.unk_token_id) for token in tokens]
        
        # Truncation
        if truncation and max_length and len(input_ids) > max_length:
            input_ids = input_ids[:max_length]
            # Ensure SEP token is at the end if we truncated
            if add_special_tokens:
                input_ids[-1] = self.sep_token_id
        
        # Create attention mask (1 for real tokens, 0 for padding)
        attention_mask = [1] * len(input_ids)
        
        # Padding
        if padding and max_length:
            pad_length = max_length - len(input_ids)
            if pad_length > 0:
                input_ids = input_ids + [self.pad_token_id] * pad_length
                attention_mask = attention_mask + [0] * pad_length
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask
        }
    
    def encode_batch(self, texts: List[str], max_length: int = 64,
                     add_special_tokens: bool = True) -> Dict[str, np.ndarray]:
        """
        Encode a batch of texts.
        
        Args:
            texts: List of input texts
            max_length: Maximum sequence length
            add_special_tokens: Whether to add special tokens
        
        Returns:
            Dictionary with batched input_ids and attention_mask as numpy arrays
        """
        batch_input_ids = []
        batch_attention_mask = []
        
        for text in texts:
            encoded = self.encode(
                text, 
                max_length=max_length,
                add_special_tokens=add_special_tokens,
                padding=True,
                truncation=True
            )
            batch_input_ids.append(encoded["input_ids"])
            batch_attention_mask.append(encoded["attention_mask"])
        
        return {
            "input_ids": np.array(batch_input_ids),
            "attention_mask": np.array(batch_attention_mask)
        }
    
    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """
        Decode token IDs back to text.
        
        Args:
            token_ids: List of token IDs
            skip_special_tokens: Whether to skip special tokens
        
        Returns:
            Decoded text string
        """
        tokens = []
        for token_id in token_ids:
            if token_id in self.id_to_word:
                token = self.id_to_word[token_id]
                if skip_special_tokens and token in self.special_tokens:
                    continue
                tokens.append(token)
            else:
                tokens.append(self.UNK_TOKEN)
        
        return ' '.join(tokens)
    
    def save_vocab(self, filepath: str):
        """Save vocabulary to JSON file"""
        vocab_data = {
            "vocab_size": self.vocab_size,
            "min_freq": self.min_freq,
            "word_to_id": self.word_to_id,
            "word_freq": dict(self.word_freq)
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(vocab_data, f, indent=2)
        print(f"Vocabulary saved to {filepath}")
    
    def load_vocab(self, filepath: str):
        """Load vocabulary from JSON file"""
        with open(filepath, 'r', encoding='utf-8') as f:
            vocab_data = json.load(f)
        
        self.vocab_size = vocab_data["vocab_size"]
        self.min_freq = vocab_data["min_freq"]
        self.word_to_id = vocab_data["word_to_id"]
        self.id_to_word = {int(v): k for k, v in self.word_to_id.items()}
        self.word_freq = Counter(vocab_data.get("word_freq", {}))
        
        print(f"Vocabulary loaded from {filepath}: {self.vocab_length} tokens")
    
    def calculate_oov_rate(self, texts: List[str]) -> Dict[str, any]:
        """
        Calculate OOV (Out-of-Vocabulary) rate for given texts.
        
        OOV Rate = (Number of Unknown Words / Total Words) × 100%
        
        Args:
            texts: List of text strings to analyze
            
        Returns:
            Dictionary with OOV statistics:
            - total_tokens: Total number of tokens analyzed
            - oov_tokens: Number of out-of-vocabulary tokens
            - oov_rate_percent: OOV rate as percentage
            - coverage_percent: Vocabulary coverage (100 - OOV rate)
            - unique_oov_words: List of unique OOV words (first 50)
        """
        total_tokens = 0
        oov_tokens = 0
        oov_words_set = set()
        
        for text in texts:
            tokens = self.tokenize(text, add_special_tokens=False)
            for token in tokens:
                total_tokens += 1
                if token not in self.word_to_id:
                    oov_tokens += 1
                    oov_words_set.add(token)
        
        oov_rate = (oov_tokens / total_tokens * 100) if total_tokens > 0 else 0
        coverage = 100 - oov_rate
        
        return {
            "total_tokens": total_tokens,
            "oov_tokens": oov_tokens,
            "oov_rate_percent": round(oov_rate, 2),
            "coverage_percent": round(coverage, 2),
            "unique_oov_words": list(oov_words_set)[:50],
            "unique_oov_count": len(oov_words_set)
        }
    
    def print_oov_stats(self, texts: List[str], name: str = "Tokenizer"):
        """Print formatted OOV statistics"""
        stats = self.calculate_oov_rate(texts)
        
        print(f"\n{'='*50}")
        print(f"OOV Analysis: {name}")
        print(f"{'='*50}")
        print(f"Total Tokens:     {stats['total_tokens']:,}")
        print(f"OOV Tokens:       {stats['oov_tokens']:,}")
        print(f"OOV Rate:         {stats['oov_rate_percent']:.2f}%")
        print(f"Coverage:         {stats['coverage_percent']:.2f}%")
        print(f"Unique OOV Words: {stats['unique_oov_count']}")
        
        if stats['unique_oov_words']:
            print(f"\nSample OOV Words: {stats['unique_oov_words'][:10]}")
        
        return stats


def compare_tokenizers_oov(domain_tokenizer: SimpleTokenizer,
                           generic_tokenizer: SimpleTokenizer,
                           test_texts: List[str],
                           domain_name: str = "Domain-Specific",
                           generic_name: str = "Generic") -> Dict:
    """
    Compare OOV rates between domain-specific and generic tokenizers.
    
    This demonstrates that domain-specific tokenization reduces OOV rates
    compared to generic tokenizers.
    
    Args:
        domain_tokenizer: Tokenizer trained on domain corpus
        generic_tokenizer: Tokenizer trained on generic/smaller corpus
        test_texts: Texts to evaluate on
        domain_name: Display name for domain tokenizer
        generic_name: Display name for generic tokenizer
        
    Returns:
        Dictionary with comparison results
    """
    print("\n" + "="*60)
    print("TOKENIZER OOV COMPARISON")
    print("="*60)
    
    # Calculate OOV for domain tokenizer
    domain_stats = domain_tokenizer.calculate_oov_rate(test_texts)
    print(f"\n{domain_name} Tokenizer:")
    print(f"  Vocabulary Size: {domain_tokenizer.vocab_length:,}")
    print(f"  OOV Rate: {domain_stats['oov_rate_percent']:.2f}%")
    print(f"  Coverage: {domain_stats['coverage_percent']:.2f}%")
    
    # Calculate OOV for generic tokenizer
    generic_stats = generic_tokenizer.calculate_oov_rate(test_texts)
    print(f"\n{generic_name} Tokenizer:")
    print(f"  Vocabulary Size: {generic_tokenizer.vocab_length:,}")
    print(f"  OOV Rate: {generic_stats['oov_rate_percent']:.2f}%")
    print(f"  Coverage: {generic_stats['coverage_percent']:.2f}%")
    
    # Calculate improvement
    oov_reduction = generic_stats['oov_rate_percent'] - domain_stats['oov_rate_percent']
    if generic_stats['oov_rate_percent'] > 0:
        oov_reduction_pct = (oov_reduction / generic_stats['oov_rate_percent']) * 100
    else:
        oov_reduction_pct = 0
    
    print(f"\n{'='*60}")
    print("COMPARISON RESULTS")
    print(f"{'='*60}")
    print(f"OOV Reduction: {oov_reduction:.2f} percentage points")
    print(f"Relative Improvement: {oov_reduction_pct:.1f}%")
    
    if domain_stats['oov_rate_percent'] < generic_stats['oov_rate_percent']:
        print(f"\n[SUCCESS] {domain_name} tokenizer is BETTER for this domain!")
        print(f"   It reduces OOV by {oov_reduction_pct:.1f}% compared to {generic_name}")
    else:
        print(f"\n[WARNING] No significant improvement with domain tokenizer")
    
    # Create comparison table
    print(f"\n{'='*60}")
    print("SUMMARY TABLE")
    print(f"{'='*60}")
    print(f"{'Metric':<25} | {domain_name:<15} | {generic_name:<15}")
    print(f"{'-'*25}-+-{'-'*15}-+-{'-'*15}")
    print(f"{'Vocabulary Size':<25} | {domain_tokenizer.vocab_length:<15,} | {generic_tokenizer.vocab_length:<15,}")
    print(f"{'Total Tokens Tested':<25} | {domain_stats['total_tokens']:<15,} | {generic_stats['total_tokens']:<15,}")
    print(f"{'OOV Tokens':<25} | {domain_stats['oov_tokens']:<15,} | {generic_stats['oov_tokens']:<15,}")
    print(f"{'OOV Rate (%)':<25} | {domain_stats['oov_rate_percent']:<15.2f} | {generic_stats['oov_rate_percent']:<15.2f}")
    print(f"{'Coverage (%)':<25} | {domain_stats['coverage_percent']:<15.2f} | {generic_stats['coverage_percent']:<15.2f}")
    print(f"{'='*60}")
    
    return {
        "domain_stats": domain_stats,
        "generic_stats": generic_stats,
        "oov_reduction_points": oov_reduction,
        "oov_reduction_percent": oov_reduction_pct,
        "domain_is_better": domain_stats['oov_rate_percent'] < generic_stats['oov_rate_percent']
    }


def demonstrate_oov_comparison():
    """
    Demonstrate OOV rate comparison between domain and generic tokenizers.
    Shows that domain-specific tokenization reduces OOV rates.
    """
    print("\n" + "="*60)
    print("DEMONSTRATION: Domain vs Generic Tokenizer OOV Comparison")
    print("="*60)
    
    # E-commerce domain texts (our dataset)
    ecommerce_texts = [
        "Show me red Nike AirMax shoes under $100",
        "Track my order #ORD-12345 please",
        "Apply coupon code SAVE20NOW for discount",
        "Is the Samsung Galaxy S24 available in blue?",
        "Cancel order ORD-789-ABC immediately",
        "Return my iPhone 15 Pro Max purchase",
        "Check if Adidas Ultraboost is in stock",
        "Where is my package with tracking TRACK123?",
        "Use promo code FREESHIP for free delivery",
        "Show me Sony WH-1000XM5 headphones",
        "Find me Levi's 501 jeans size 32",
        "Compare prices for MacBook Air M3",
        "What's the delivery date for order #2024ABC?",
        "Looking for Dyson V15 vacuum cleaner",
        "Need warranty info for LG OLED TV"
    ]
    
    # Generic/news-like texts (simulating a generic tokenizer's training data)
    generic_texts = [
        "The government announced new policies today",
        "Scientists discover breakthrough in medicine",
        "Stock market reaches all time high",
        "Weather forecast predicts rain tomorrow",
        "New study reveals health benefits",
        "International summit concludes successfully",
        "Technology companies report earnings",
        "Education reform bill passed in senate",
        "Environmental concerns grow globally",
        "Sports team wins championship title"
    ]
    
    print("\n1. Creating Domain-Specific Tokenizer...")
    print("   Training on e-commerce corpus...")
    domain_tokenizer = SimpleTokenizer(vocab_size=5000, min_freq=1)
    domain_tokenizer.build_vocab(ecommerce_texts)
    
    print("\n2. Creating Generic Tokenizer...")
    print("   Training on news/general corpus (simulated)...")
    generic_tokenizer = SimpleTokenizer(vocab_size=5000, min_freq=1)
    generic_tokenizer.build_vocab(generic_texts)
    
    print("\n3. Testing both on E-COMMERCE texts...")
    
    # Test texts (e-commerce domain - should favor domain tokenizer)
    test_texts = [
        "Find Nike Air Jordan sneakers",
        "Where is order #ORD-55555?",
        "Apply discount code SUMMER2024",
        "Looking for Samsung Galaxy Buds Pro",
        "Cancel my Adidas order please",
        "Return policy for Apple Watch",
        "Is PlayStation 5 available?",
        "Track package USPS12345ABC"
    ]
    
    # Compare OOV rates
    results = compare_tokenizers_oov(
        domain_tokenizer,
        generic_tokenizer,
        test_texts,
        "Domain (E-commerce)",
        "Generic (News)"
    )
    
    # Show sample tokenizations
    print("\n" + "="*60)
    print("SAMPLE TOKENIZATIONS")
    print("="*60)
    
    sample_text = "Show me Nike AirMax shoes under $100"
    print(f"\nText: '{sample_text}'")
    
    domain_tokens = domain_tokenizer.tokenize(sample_text, add_special_tokens=False)
    generic_tokens = generic_tokenizer.tokenize(sample_text, add_special_tokens=False)
    
    print(f"\nDomain Tokenizer:")
    print(f"  Tokens: {domain_tokens}")
    domain_ids = [domain_tokenizer.word_to_id.get(t, domain_tokenizer.unk_token_id) for t in domain_tokens]
    oov_marked = ["[OOV]" if id == domain_tokenizer.unk_token_id else t for t, id in zip(domain_tokens, domain_ids)]
    print(f"  With OOV: {oov_marked}")
    
    print(f"\nGeneric Tokenizer:")
    print(f"  Tokens: {generic_tokens}")
    generic_ids = [generic_tokenizer.word_to_id.get(t, generic_tokenizer.unk_token_id) for t in generic_tokens]
    oov_marked = ["[OOV]" if id == generic_tokenizer.unk_token_id else t for t, id in zip(generic_tokens, generic_ids)]
    print(f"  With OOV: {oov_marked}")
    
    print("\n" + "="*60)
    print("CONCLUSION")
    print("="*60)
    print(f"""
The domain-specific tokenizer trained on e-commerce data recognizes
product names, brand names, order IDs, coupon codes, etc.

The generic tokenizer trained on news data doesn't know these terms,
resulting in higher OOV rates and information loss.

This demonstrates WHY domain-specific tokenization is important for
specialized NLU tasks like e-commerce intent classification!
""")
    
    return results


class BIOTagAligner:
    """
    Align BIO tags with tokenized text.
    Handles cases where tokenization produces different number of tokens.
    """
    
    def __init__(self, tag_to_id: Dict[str, int]):
        self.tag_to_id = tag_to_id
        self.id_to_tag = {v: k for k, v in tag_to_id.items()}
        self.o_tag_id = tag_to_id.get("O", 0)
    
    def align_tags(self, original_tokens: List[str], original_tags: List[str],
                   tokenized_tokens: List[str], has_special_tokens: bool = True) -> List[str]:
        """
        Align BIO tags from original tokens to tokenized tokens.
        
        Args:
            original_tokens: Original word tokens
            original_tags: Original BIO tags
            tokenized_tokens: Tokens after tokenization
            has_special_tokens: Whether tokenized_tokens has [CLS] and [SEP]
        
        Returns:
            Aligned BIO tags matching tokenized_tokens length
        """
        aligned_tags = []
        
        # Handle special tokens at start
        if has_special_tokens and tokenized_tokens and tokenized_tokens[0] == "[CLS]":
            aligned_tags.append("O")
            tokenized_tokens = tokenized_tokens[1:]
        
        # Remove [SEP] temporarily
        has_sep = has_special_tokens and tokenized_tokens and tokenized_tokens[-1] == "[SEP]"
        if has_sep:
            tokenized_tokens = tokenized_tokens[:-1]
        
        # Simple alignment: try to match tokens
        orig_idx = 0
        for tok in tokenized_tokens:
            if orig_idx < len(original_tags):
                # Try to find matching original token
                tok_lower = tok.lower()
                if orig_idx < len(original_tokens):
                    orig_tok_lower = original_tokens[orig_idx].lower()
                    if tok_lower == orig_tok_lower or tok_lower in orig_tok_lower or orig_tok_lower in tok_lower:
                        aligned_tags.append(original_tags[orig_idx])
                        orig_idx += 1
                    else:
                        # Check if it's part of a multi-token word
                        aligned_tags.append("O")
                else:
                    aligned_tags.append("O")
            else:
                aligned_tags.append("O")
        
        # Add [SEP] tag
        if has_sep:
            aligned_tags.append("O")
        
        return aligned_tags
    
    def tags_to_ids(self, tags: List[str]) -> List[int]:
        """Convert tag strings to IDs"""
        return [self.tag_to_id.get(tag, self.o_tag_id) for tag in tags]
    
    def ids_to_tags(self, ids: List[int]) -> List[str]:
        """Convert tag IDs to strings"""
        return [self.id_to_tag.get(id, "O") for id in ids]


class TextPreprocessor:
    """
    Comprehensive text preprocessing for NLU.
    Handles normalization, cleaning, and special pattern handling.
    """
    
    def __init__(self):
        # Patterns to preserve
        self.price_pattern = re.compile(r'\$\d+(?:\.\d{2})?')
        self.order_id_pattern = re.compile(r'#?[A-Z0-9\-]{4,}', re.IGNORECASE)
        self.email_pattern = re.compile(r'\b[\w.-]+@[\w.-]+\.\w+\b')
        self.date_pattern = re.compile(r'\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|'
                                       r'jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|'
                                       r'jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|'
                                       r'dec(?:ember)?)\b', re.IGNORECASE)
    
    def normalize_text(self, text: str) -> str:
        """Normalize text while preserving important patterns"""
        # Normalize unicode
        text = text.encode('ascii', 'ignore').decode('ascii')
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Normalize common contractions
        contractions = {
            "won't": "will not",
            "can't": "cannot",
            "n't": " not",
            "'re": " are",
            "'s": " is",
            "'d": " would",
            "'ll": " will",
            "'ve": " have",
            "'m": " am"
        }
        for contraction, expansion in contractions.items():
            text = text.replace(contraction, expansion)
        
        return text
    
    def clean_text(self, text: str) -> str:
        """Remove noise while keeping important information"""
        # Remove excessive punctuation
        text = re.sub(r'([!?.]){2,}', r'\1', text)
        
        # Remove extra spaces around punctuation
        text = re.sub(r'\s+([.,!?;:])', r'\1', text)
        text = re.sub(r'([.,!?;:])\s+', r'\1 ', text)
        
        return text.strip()
    
    def extract_entities_from_text(self, text: str) -> Dict[str, List[str]]:
        """Extract potential entities from raw text"""
        entities = {
            "prices": self.price_pattern.findall(text),
            "order_ids": [],
            "dates": self.date_pattern.findall(text),
        }
        
        # Filter order IDs (exclude common words)
        common_words = {'this', 'that', 'with', 'from', 'have', 'been', 'will', 'what', 'when'}
        for match in self.order_id_pattern.findall(text):
            if match.lower() not in common_words and len(match) >= 4:
                entities["order_ids"].append(match)
        
        return entities
    
    def preprocess(self, text: str) -> str:
        """Full preprocessing pipeline"""
        text = self.normalize_text(text)
        text = self.clean_text(text)
        return text


def create_data_loader(dataset, tokenizer: SimpleTokenizer, batch_size: int = 32, 
                       max_length: int = 64, shuffle: bool = True):
    """
    Create a simple data loader for training.
    
    Args:
        dataset: List of data samples with 'text', 'intent', 'tokens', 'bio_tags'
        tokenizer: Tokenizer instance
        batch_size: Batch size
        max_length: Maximum sequence length
        shuffle: Whether to shuffle data
    
    Yields:
        Batches of encoded data
    """
    from .dataset import TAG_TO_ID, INTENT_TO_ID
    
    indices = list(range(len(dataset)))
    if shuffle:
        np.random.shuffle(indices)
    
    for start_idx in range(0, len(indices), batch_size):
        batch_indices = indices[start_idx:start_idx + batch_size]
        batch_data = [dataset[i] for i in batch_indices]
        
        # Encode texts
        texts = [d["text"] for d in batch_data]
        encoded = tokenizer.encode_batch(texts, max_length=max_length)
        
        # Get intent labels
        intent_ids = np.array([INTENT_TO_ID[d["intent"]] for d in batch_data])
        
        # Get and pad tag labels
        tag_ids_list = []
        for d in batch_data:
            tags = d["bio_tags"]
            tag_ids = [TAG_TO_ID.get(t, TAG_TO_ID["O"]) for t in tags]
            # Pad/truncate to match encoded length
            if len(tag_ids) < max_length:
                tag_ids = tag_ids + [TAG_TO_ID["O"]] * (max_length - len(tag_ids))
            else:
                tag_ids = tag_ids[:max_length]
            tag_ids_list.append(tag_ids)
        
        tag_ids = np.array(tag_ids_list)
        
        yield {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "intent_ids": intent_ids,
            "tag_ids": tag_ids,
        }


# Test function
def test_tokenizer():
    """Test the tokenizer functionality"""
    tokenizer = SimpleTokenizer(vocab_size=1000)
    
    # Sample texts
    texts = [
        "Show me red Nike shoes under $100",
        "Track my order #12345",
        "Apply coupon code SAVE20",
        "Is the iPhone 15 in stock",
    ]
    
    # Build vocabulary
    tokenizer.build_vocab(texts)
    
    print("\nTokenization examples:")
    for text in texts:
        tokens = tokenizer.tokenize(text)
        encoded = tokenizer.encode(text, max_length=20, padding=True)
        decoded = tokenizer.decode(encoded["input_ids"])
        
        print(f"\nOriginal: {text}")
        print(f"Tokens: {tokens}")
        print(f"IDs: {encoded['input_ids']}")
        print(f"Mask: {encoded['attention_mask']}")
        print(f"Decoded: {decoded}")
    
    return tokenizer


if __name__ == "__main__":
    test_tokenizer()
    print("\n\n")
    # Run the OOV comparison demonstration
    demonstrate_oov_comparison()
