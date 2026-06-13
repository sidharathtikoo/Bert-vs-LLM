"""
Configuration settings for NLU Assignment
Encoder vs LLM for Intent & Entity Understanding
"""

# Intent Classes for E-commerce Domain
INTENTS = [
    "search_product",
    "track_order",
    "cancel_order",
    "return_request",
    "payment_issue",
    "apply_coupon",
    "check_availability",
    "shipping_info"
]

# Entity Types
ENTITY_TYPES = [
    "PRODUCT_NAME",
    "ORDER_ID",
    "PRICE",
    "COLOR",
    "SIZE",
    "BRAND",
    "DATE",
    "QUANTITY",
    "PAYMENT_METHOD",
    "COUPON_CODE",
    "LOCATION",
    "TIME_PERIOD"
]

# Model Configuration
MODEL_CONFIG = {
    "vocab_size": 10000,
    "d_model": 256,
    "num_heads": 8,
    "num_layers": 4,
    "d_ff": 512,
    "max_seq_len": 64,
    "dropout": 0.1
}

# Training Configuration
TRAINING_CONFIG = {
    "batch_size": 32,
    "epochs": 10,
    "learning_rate": 0.001,
    "early_stopping_patience": 3,
    "warmup_steps": 100,
    "weight_decay": 0.01,
    "grad_clip": 1.0
}

# LLM Configuration
LLM_CONFIG = {
    "model_name": "gpt-3.5-turbo",
    "max_tokens": 500,
    "temperature": 0.0,
    "timeout": 30
}

# Evaluation Configuration
EVAL_CONFIG = {
    "test_batch_size": 64,
    "num_adversarial_samples": 50
}
