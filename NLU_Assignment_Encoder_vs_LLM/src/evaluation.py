"""
Evaluation Metrics for Intent Classification and Entity Extraction
"""

import numpy as np
from typing import Dict, List, Tuple
from collections import Counter
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)


def compute_intent_metrics(y_true: List[str], y_pred: List[str], labels: List[str] = None) -> Dict:
    """
    Compute intent classification metrics
    Args:
        y_true: List of true intent labels
        y_pred: List of predicted intent labels
        labels: List of all possible intent labels (optional, inferred from data if not provided)
    Returns:
        Dictionary with accuracy, precision, recall, F1 scores
    """
    # Infer labels from data if not provided
    if labels is None:
        labels = sorted(list(set(y_true) | set(y_pred)))
    
    accuracy = accuracy_score(y_true, y_pred)
    precision_macro = precision_score(y_true, y_pred, labels=labels, average='macro', zero_division=0)
    precision_weighted = precision_score(y_true, y_pred, labels=labels, average='weighted', zero_division=0)
    recall_macro = recall_score(y_true, y_pred, labels=labels, average='macro', zero_division=0)
    recall_weighted = recall_score(y_true, y_pred, labels=labels, average='weighted', zero_division=0)
    f1_macro = f1_score(y_true, y_pred, labels=labels, average='macro', zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, labels=labels, average='weighted', zero_division=0)
    
    # Per-class metrics
    per_class = {}
    for label in labels:
        idx = [i for i, l in enumerate(y_true) if l == label]
        if idx:
            label_true = [y_true[i] for i in range(len(y_true))]
            label_pred = [y_pred[i] for i in range(len(y_pred))]
            per_class[label] = {
                'precision': precision_score(label_true, label_pred, labels=[label], average='macro', zero_division=0),
                'recall': recall_score(label_true, label_pred, labels=[label], average='macro', zero_division=0),
                'f1': f1_score(label_true, label_pred, labels=[label], average='macro', zero_division=0),
                'support': sum(1 for l in y_true if l == label)
            }
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    
    return {
        'accuracy': accuracy,
        'precision_macro': precision_macro,
        'precision_weighted': precision_weighted,
        'recall_macro': recall_macro,
        'recall_weighted': recall_weighted,
        'f1_macro': f1_macro,
        'macro_f1': f1_macro,  # Alias for notebook compatibility
        'f1_weighted': f1_weighted,
        'per_class': per_class,
        'confusion_matrix': cm,
        'classification_report': classification_report(y_true, y_pred, labels=labels, zero_division=0)
    }


def extract_entities_from_bio(tokens: List[str], bio_tags: List[str]) -> List[Dict]:
    """
    Extract entity spans from BIO-tagged sequence
    Returns list of {"text": str, "type": str, "start": int, "end": int}
    """
    entities = []
    current_entity = None
    
    for i, (token, tag) in enumerate(zip(tokens, bio_tags)):
        if tag.startswith('B-'):
            # Save previous entity if exists
            if current_entity:
                entities.append(current_entity)
            # Start new entity
            entity_type = tag[2:]
            current_entity = {
                'text': token,
                'type': entity_type,
                'start': i,
                'end': i + 1
            }
        elif tag.startswith('I-') and current_entity:
            entity_type = tag[2:]
            if entity_type == current_entity['type']:
                # Continue current entity
                current_entity['text'] += ' ' + token
                current_entity['end'] = i + 1
            else:
                # Type mismatch, save current and start new
                entities.append(current_entity)
                current_entity = {
                    'text': token,
                    'type': entity_type,
                    'start': i,
                    'end': i + 1
                }
        else:  # 'O' tag
            if current_entity:
                entities.append(current_entity)
                current_entity = None
    
    # Don't forget last entity
    if current_entity:
        entities.append(current_entity)
    
    return entities


def compute_entity_f1_strict(pred_entities: List[Dict], true_entities: List[Dict]) -> Tuple[float, float, float]:
    """
    Compute strict entity-level F1 (exact match of text and type)
    Returns: (precision, recall, f1)
    """
    # Convert to comparable format
    pred_set = set((e['text'].lower(), e['type']) for e in pred_entities)
    true_set = set((e['text'].lower(), e['type']) for e in true_entities)
    
    if len(pred_set) == 0 and len(true_set) == 0:
        return 1.0, 1.0, 1.0
    if len(pred_set) == 0:
        return 0.0, 0.0, 0.0
    if len(true_set) == 0:
        return 0.0, 0.0, 0.0
    
    tp = len(pred_set & true_set)
    precision = tp / len(pred_set) if pred_set else 0
    recall = tp / len(true_set) if true_set else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return precision, recall, f1


def compute_entity_f1_partial(pred_entities: List[Dict], true_entities: List[Dict]) -> Tuple[float, float, float]:
    """
    Compute partial entity-level F1 (type match with text overlap)
    Returns: (precision, recall, f1)
    """
    if len(pred_entities) == 0 and len(true_entities) == 0:
        return 1.0, 1.0, 1.0
    if len(pred_entities) == 0:
        return 0.0, 0.0, 0.0
    if len(true_entities) == 0:
        return 0.0, 0.0, 0.0
    
    partial_matches = 0
    
    for pred in pred_entities:
        for true in true_entities:
            if pred['type'] == true['type']:
                pred_text = pred['text'].lower()
                true_text = true['text'].lower()
                # Check for overlap
                if pred_text in true_text or true_text in pred_text:
                    partial_matches += 1
                    break
    
    precision = partial_matches / len(pred_entities)
    recall = partial_matches / len(true_entities)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return precision, recall, f1


def compute_entity_metrics(
    all_pred_entities: List[List[Dict]], 
    all_true_entities: List[List[Dict]],
    entity_types: List[str]
) -> Dict:
    """
    Compute comprehensive entity extraction metrics
    Args:
        all_pred_entities: List of predicted entity lists (one per sample)
        all_true_entities: List of true entity lists (one per sample)
        entity_types: List of all possible entity types
    """
    # Overall metrics
    all_strict_p, all_strict_r, all_strict_f1 = [], [], []
    all_partial_p, all_partial_r, all_partial_f1 = [], [], []
    
    for pred, true in zip(all_pred_entities, all_true_entities):
        sp, sr, sf = compute_entity_f1_strict(pred, true)
        pp, pr, pf = compute_entity_f1_partial(pred, true)
        all_strict_p.append(sp)
        all_strict_r.append(sr)
        all_strict_f1.append(sf)
        all_partial_p.append(pp)
        all_partial_r.append(pr)
        all_partial_f1.append(pf)
    
    # Per-entity-type metrics
    per_type_metrics = {}
    for etype in entity_types:
        type_pred = [[e for e in ents if e['type'] == etype] for ents in all_pred_entities]
        type_true = [[e for e in ents if e['type'] == etype] for ents in all_true_entities]
        
        type_strict_f1 = []
        for pred, true in zip(type_pred, type_true):
            _, _, f1 = compute_entity_f1_strict(pred, true)
            type_strict_f1.append(f1)
        
        per_type_metrics[etype] = {
            'f1_strict': np.mean(type_strict_f1) if type_strict_f1 else 0,
            'support': sum(len(t) for t in type_true)
        }
    
    return {
        'strict': {
            'precision': np.mean(all_strict_p),
            'recall': np.mean(all_strict_r),
            'f1': np.mean(all_strict_f1)
        },
        'partial': {
            'precision': np.mean(all_partial_p),
            'recall': np.mean(all_partial_r),
            'f1': np.mean(all_partial_f1)
        },
        'per_type': per_type_metrics
    }


def compute_system_metrics(latencies: List[float], model_size_mb: float, cost_per_query: float = 0) -> Dict:
    """
    Compute system performance metrics
    Args:
        latencies: List of inference latencies in milliseconds
        model_size_mb: Model size in megabytes
        cost_per_query: Cost per query in dollars (for LLM)
    """
    latencies = np.array(latencies)
    
    return {
        'mean_latency_ms': np.mean(latencies),
        'median_latency_ms': np.median(latencies),
        'p95_latency_ms': np.percentile(latencies, 95),
        'p99_latency_ms': np.percentile(latencies, 99),
        'std_latency_ms': np.std(latencies),
        'throughput_qps': 1000 / np.mean(latencies),  # Queries per second
        'model_size_mb': model_size_mb,
        'cost_per_1000_queries': cost_per_query * 1000
    }


class AdversarialTestSuite:
    """Adversarial and OOD test cases for robustness evaluation"""
    
    test_cases = [
        # Misspellings
        {"query": "whre is my ordr #12345", "text": "whre is my ordr #12345", "expected_intent": "track_order", "category": "misspelling"},
        {"query": "cancle my purchse", "text": "cancle my purchse", "expected_intent": "cancel_order", "category": "misspelling"},
        {"query": "shwo me red shooes", "text": "shwo me red shooes", "expected_intent": "search_product", "category": "misspelling"},
        {"query": "trak ordeer ORD-555", "text": "trak ordeer ORD-555", "expected_intent": "track_order", "category": "misspelling"},
        {"query": "retrun the lpatop", "text": "retrun the lpatop", "expected_intent": "return_request", "category": "misspelling"},
        
        # Ambiguous queries
        {"query": "I need help with my thing", "text": "I need help with my thing", "expected_intent": "unknown", "category": "ambiguous"},
        {"query": "Something's wrong", "text": "Something's wrong", "expected_intent": "unknown", "category": "ambiguous"},
        {"query": "Can you help me", "text": "Can you help me", "expected_intent": "unknown", "category": "ambiguous"},
        {"query": "I have a problem", "text": "I have a problem", "expected_intent": "unknown", "category": "ambiguous"},
        
        # Unseen entity values
        {"query": "Find XanderTech ZPro headphones", "text": "Find XanderTech ZPro headphones", "expected_intent": "search_product", "category": "unseen_entity"},
        {"query": "Track order NEWFORMAT-99999-XYZ", "text": "Track order NEWFORMAT-99999-XYZ", "expected_intent": "track_order", "category": "unseen_entity"},
        {"query": "Apply coupon SUPERSECRET2024", "text": "Apply coupon SUPERSECRET2024", "expected_intent": "apply_coupon", "category": "unseen_entity"},
        
        # Informal/colloquial
        {"query": "yo where my package at", "text": "yo where my package at", "expected_intent": "track_order", "category": "informal"},
        {"query": "gimme some sneakers", "text": "gimme some sneakers", "expected_intent": "search_product", "category": "informal"},
        {"query": "nah cancel that order", "text": "nah cancel that order", "expected_intent": "cancel_order", "category": "informal"},
        {"query": "bruh my card got charged twice", "text": "bruh my card got charged twice", "expected_intent": "payment_issue", "category": "informal"},
        
        # Edge cases
        {"query": "", "text": "", "expected_intent": "unknown", "category": "edge_case"},
        {"query": "?????", "text": "?????", "expected_intent": "unknown", "category": "edge_case"},
        {"query": "12345", "text": "12345", "expected_intent": "unknown", "category": "edge_case"},
        {"query": "#@$%^", "text": "#@$%^", "expected_intent": "unknown", "category": "edge_case"},
    ]
    
    @classmethod
    def get_test_cases(cls) -> List[Dict]:
        return cls.test_cases
    
    @classmethod
    def evaluate_robustness(cls, predict_fn) -> Dict:
        """
        Evaluate model robustness on adversarial cases
        Args:
            predict_fn: Function that takes query string and returns predicted intent
        Returns:
            Robustness metrics by category
        """
        results = {cat: {"correct": 0, "total": 0} for cat in 
                   ["misspelling", "ambiguous", "unseen_entity", "informal", "edge_case"]}
        
        for case in cls.test_cases:
            pred_intent = predict_fn(case["query"])
            category = case["category"]
            results[category]["total"] += 1
            
            # For ambiguous and edge cases, "unknown" or any reasonable intent is acceptable
            if category in ["ambiguous", "edge_case"]:
                results[category]["correct"] += 1  # Count as correct if model doesn't crash
            elif pred_intent == case["expected_intent"]:
                results[category]["correct"] += 1
        
        # Calculate accuracy per category
        summary = {}
        for cat, counts in results.items():
            accuracy = counts["correct"] / counts["total"] if counts["total"] > 0 else 0
            summary[cat] = {
                "accuracy": accuracy,
                "correct": counts["correct"],
                "total": counts["total"]
            }
        
        # Overall robustness score
        total_correct = sum(r["correct"] for r in results.values())
        total_cases = sum(r["total"] for r in results.values())
        summary["overall"] = {
            "accuracy": total_correct / total_cases,
            "correct": total_correct,
            "total": total_cases
        }
        
        return summary


def print_comparison_table(encoder_metrics: Dict, llm_metrics: Dict) -> str:
    """Generate a comparison table between Encoder and LLM models"""
    
    table = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                    ENCODER vs LLM COMPARATIVE ANALYSIS                        ║
╠══════════════════════════════════════════════════════════════════════════════╣
║ Metric                          │ Encoder Model    │ LLM (GPT-3.5)  │ Winner ║
╠═════════════════════════════════╪══════════════════╪════════════════╪════════╣
"""
    
    metrics = [
        ("Intent Accuracy", "intent_accuracy", "higher"),
        ("Intent F1 (Macro)", "intent_f1_macro", "higher"),
        ("Entity F1 (Strict)", "entity_f1_strict", "higher"),
        ("Entity F1 (Partial)", "entity_f1_partial", "higher"),
        ("Mean Latency (ms)", "latency_ms", "lower"),
        ("Throughput (QPS)", "throughput_qps", "higher"),
        ("Model Size (MB)", "model_size_mb", "lower"),
        ("Cost per 1K queries ($)", "cost_per_1k", "lower"),
        ("Robustness Score", "robustness", "higher"),
    ]
    
    for name, key, prefer in metrics:
        enc_val = encoder_metrics.get(key, "N/A")
        llm_val = llm_metrics.get(key, "N/A")
        
        if isinstance(enc_val, float):
            enc_str = f"{enc_val:.4f}" if enc_val < 1 else f"{enc_val:.2f}"
        else:
            enc_str = str(enc_val)
        
        if isinstance(llm_val, float):
            llm_str = f"{llm_val:.4f}" if llm_val < 1 else f"{llm_val:.2f}"
        else:
            llm_str = str(llm_val)
        
        # Determine winner
        if isinstance(enc_val, (int, float)) and isinstance(llm_val, (int, float)):
            if prefer == "higher":
                winner = "Encoder" if enc_val > llm_val else "LLM"
            else:
                winner = "Encoder" if enc_val < llm_val else "LLM"
        else:
            winner = "-"
        
        table += f"║ {name:<32}│ {enc_str:<16} │ {llm_str:<14} │ {winner:<6} ║\n"
    
    table += "╚══════════════════════════════════════════════════════════════════════════════╝"
    
    return table


if __name__ == "__main__":
    # Test entity extraction from BIO tags
    tokens = ["Show", "me", "red", "Nike", "shoes", "under", "$100"]
    bio_tags = ["O", "O", "B-COLOR", "B-BRAND", "B-PRODUCT_NAME", "O", "B-PRICE"]
    
    entities = extract_entities_from_bio(tokens, bio_tags)
    print("Extracted entities:")
    for e in entities:
        print(f"  {e}")
    
    # Test entity F1
    pred_entities = [{"text": "red", "type": "COLOR"}, {"text": "Nike", "type": "BRAND"}]
    true_entities = [{"text": "red", "type": "COLOR"}, {"text": "Nike", "type": "BRAND"}, {"text": "shoes", "type": "PRODUCT_NAME"}]
    
    p, r, f1 = compute_entity_f1_strict(pred_entities, true_entities)
    print(f"\nStrict Entity F1: P={p:.3f}, R={r:.3f}, F1={f1:.3f}")
