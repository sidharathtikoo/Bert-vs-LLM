"""
Encoder-Based Model (BERT-style) for Joint Intent Classification and Entity Extraction
Implemented from scratch with Multi-Head Self-Attention, FFN, LayerNorm, and Residual Connections
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding"""
    def __init__(self, d_model, max_seq_len=512, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class MultiHeadSelfAttention(nn.Module):
    """Multi-Head Self-Attention mechanism"""
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)
    
    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.shape
        
        # Linear projections
        Q = self.W_q(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(1).unsqueeze(2) == 0, -1e9)
        
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        context = torch.matmul(attn_weights, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        
        return self.W_o(context), attn_weights


class FeedForwardNetwork(nn.Module):
    """Position-wise Feed-Forward Network"""
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()
    
    def forward(self, x):
        return self.linear2(self.dropout(self.activation(self.linear1(x))))


class TransformerEncoderBlock(nn.Module):
    """Single Transformer Encoder Block with Pre-Layer Normalization"""
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.ffn = FeedForwardNetwork(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        # Pre-norm architecture
        # Self-attention with residual connection
        normed_x = self.norm1(x)
        attn_output, attn_weights = self.attention(normed_x, mask)
        x = x + self.dropout(attn_output)
        
        # FFN with residual connection
        normed_x = self.norm2(x)
        ffn_output = self.ffn(normed_x)
        x = x + self.dropout(ffn_output)
        
        return x, attn_weights


class JointIntentEntityEncoder(nn.Module):
    """
    Joint Intent Classification and Entity Extraction Model
    Uses [CLS] token for intent classification and all tokens for entity tagging
    """
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers,
                 num_intents, num_entity_tags, max_seq_len, dropout=0.1, pad_idx=0):
        super().__init__()
        
        self.d_model = d_model
        self.pad_idx = pad_idx
        
        # Embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.positional_encoding = PositionalEncoding(d_model, max_seq_len, dropout)
        
        # Transformer Encoder Stack
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        # Final layer normalization
        self.final_norm = nn.LayerNorm(d_model)
        
        # Task-specific classification heads
        self.intent_classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_intents)
        )
        
        self.entity_tagger = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_entity_tags)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with Xavier uniform"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.02)
                if module.padding_idx is not None:
                    module.weight.data[module.padding_idx].zero_()
    
    def forward(self, input_ids, attention_mask=None):
        """
        Forward pass
        Args:
            input_ids: (batch_size, seq_len) - Token IDs (tensor or numpy array)
            attention_mask: (batch_size, seq_len) - 1 for real tokens, 0 for padding
        Returns:
            intent_logits: (batch_size, num_intents)
            entity_logits: (batch_size, seq_len, num_entity_tags)
        """
        import numpy as np
        
        # Convert numpy arrays to tensors if needed
        if isinstance(input_ids, np.ndarray):
            input_ids = torch.tensor(input_ids, dtype=torch.long)
        if attention_mask is not None and isinstance(attention_mask, np.ndarray):
            attention_mask = torch.tensor(attention_mask, dtype=torch.float)
        
        # Move to same device as model
        device = next(self.parameters()).device
        input_ids = input_ids.to(device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        
        # Create attention mask if not provided
        if attention_mask is None:
            attention_mask = (input_ids != self.pad_idx).float()
        
        # Embeddings
        x = self.token_embedding(input_ids)
        x = x * math.sqrt(self.d_model)  # Scale embeddings
        x = self.positional_encoding(x)
        
        # Store attention weights for analysis
        all_attn_weights = []
        
        # Pass through encoder layers
        for layer in self.encoder_layers:
            x, attn_weights = layer(x, attention_mask)
            all_attn_weights.append(attn_weights)
        
        # Final normalization
        x = self.final_norm(x)
        
        # Intent classification using [CLS] token (position 0)
        cls_output = x[:, 0, :]
        intent_logits = self.intent_classifier(cls_output)
        
        # Entity tagging for all tokens
        entity_logits = self.entity_tagger(x)
        
        # Handle different inference scenarios:
        # 1. Training mode: return tensors with gradients
        # 2. Eval mode inside torch.no_grad() (trainer.evaluate): return tensors for loss computation
        # 3. Eval mode outside torch.no_grad() (notebook inference): return numpy for np.argmax compatibility
        if not self.training and torch.is_grad_enabled():
            # Notebook inference case - convert to numpy
            intent_logits = intent_logits.detach().cpu().numpy()
            entity_logits = entity_logits.detach().cpu().numpy()
        
        # Return only intent_logits and entity_logits for notebook compatibility
        # Attention weights can be accessed via get_attention_weights() if needed
        return intent_logits, entity_logits
    
    def predict(self, input_ids, attention_mask=None):
        """
        Inference method that returns detached tensors (no gradients).
        Use this for inference/prediction to avoid 'requires_grad' errors with numpy.
        
        Args:
            input_ids: (batch_size, seq_len) - Token IDs
            attention_mask: (batch_size, seq_len) - Attention mask
        Returns:
            intent_logits: (batch_size, num_intents) - Detached tensor
            entity_logits: (batch_size, seq_len, num_entity_tags) - Detached tensor
        """
        self.eval()
        with torch.no_grad():
            intent_logits, entity_logits = self.forward(input_ids, attention_mask)
            return intent_logits.detach(), entity_logits.detach()
    
    def predict_numpy(self, input_ids, attention_mask=None):
        """
        Inference method that returns numpy arrays directly.
        Convenient for use with numpy operations like np.argmax.
        
        Args:
            input_ids: (batch_size, seq_len) - Token IDs
            attention_mask: (batch_size, seq_len) - Attention mask
        Returns:
            intent_logits: (batch_size, num_intents) - Numpy array
            entity_logits: (batch_size, seq_len, num_entity_tags) - Numpy array
        """
        intent_logits, entity_logits = self.predict(input_ids, attention_mask)
        return intent_logits.cpu().numpy(), entity_logits.cpu().numpy()
    
    def forward_with_attention(self, input_ids, attention_mask=None):
        """
        Forward pass that also returns attention weights for analysis.
        """
        import numpy as np
        
        # Convert numpy arrays to tensors if needed
        if isinstance(input_ids, np.ndarray):
            input_ids = torch.tensor(input_ids, dtype=torch.long)
        if attention_mask is not None and isinstance(attention_mask, np.ndarray):
            attention_mask = torch.tensor(attention_mask, dtype=torch.float)
        
        # Move to same device as model
        device = next(self.parameters()).device
        input_ids = input_ids.to(device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        
        # Create attention mask if not provided
        if attention_mask is None:
            attention_mask = (input_ids != self.pad_idx).float()
        
        # Embeddings
        x = self.token_embedding(input_ids)
        x = x * math.sqrt(self.d_model)  # Scale embeddings
        x = self.positional_encoding(x)
        
        # Store attention weights for analysis
        all_attn_weights = []
        
        # Pass through encoder layers
        for layer in self.encoder_layers:
            x, attn_weights = layer(x, attention_mask)
            all_attn_weights.append(attn_weights)
        
        # Final normalization
        x = self.final_norm(x)
        
        # Intent classification using [CLS] token (position 0)
        cls_output = x[:, 0, :]
        intent_logits = self.intent_classifier(cls_output)
        
        # Entity tagging for all tokens
        entity_logits = self.entity_tagger(x)
        
        return intent_logits, entity_logits, all_attn_weights


class IntentEntityLoss(nn.Module):
    """Combined loss for joint intent classification and entity extraction"""
    def __init__(self, intent_weight=1.0, entity_weight=1.0, ignore_index=-100):
        super().__init__()
        self.intent_weight = intent_weight
        self.entity_weight = entity_weight
        self.intent_criterion = nn.CrossEntropyLoss()
        self.entity_criterion = nn.CrossEntropyLoss(ignore_index=ignore_index)
    
    def forward(self, intent_logits, entity_logits, intent_labels, entity_labels):
        """
        Compute combined loss
        Args:
            intent_logits: (batch_size, num_intents)
            entity_logits: (batch_size, seq_len, num_tags)
            intent_labels: (batch_size,)
            entity_labels: (batch_size, seq_len)
        """
        intent_loss = self.intent_criterion(intent_logits, intent_labels)
        
        # Flatten for entity loss
        batch_size, seq_len, num_tags = entity_logits.shape
        entity_loss = self.entity_criterion(
            entity_logits.view(-1, num_tags),
            entity_labels.view(-1)
        )
        
        total_loss = self.intent_weight * intent_loss + self.entity_weight * entity_loss
        
        return total_loss, intent_loss, entity_loss


def count_parameters(model):
    """Count trainable parameters in a model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# Test the model
if __name__ == "__main__":
    # Configuration
    config = {
        "vocab_size": 10000,
        "d_model": 256,
        "num_heads": 8,
        "d_ff": 512,
        "num_layers": 4,
        "num_intents": 8,
        "num_entity_tags": 25,
        "max_seq_len": 64,
        "dropout": 0.1
    }
    
    # Create model
    model = JointIntentEntityEncoder(**config)
    print(f"Model created with {count_parameters(model):,} trainable parameters")
    
    # Test forward pass
    batch_size, seq_len = 4, 32
    input_ids = torch.randint(0, config["vocab_size"], (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len)
    
    intent_logits, entity_logits, attn_weights = model(input_ids, attention_mask)
    print(f"Intent logits shape: {intent_logits.shape}")
    print(f"Entity logits shape: {entity_logits.shape}")
    print(f"Number of attention layers: {len(attn_weights)}")
