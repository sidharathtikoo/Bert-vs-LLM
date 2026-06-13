"""
Trainer module for joint intent classification and entity extraction.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from typing import Dict, List, Tuple, Optional
import json
from pathlib import Path


class JointNLUTrainer:
    """Trainer for joint intent classification and entity extraction."""
    
    def __init__(
        self,
        model: nn.Module,
        intent_labels: List[str],
        entity_labels: List[str],
        learning_rate: float = 0.001,
        device: str = None
    ):
        """
        Initialize the trainer.
        
        Args:
            model: The neural network model
            intent_labels: List of intent label names
            entity_labels: List of entity label names (BIO tags)
            learning_rate: Learning rate for optimizer
            device: Device to use ('cuda' or 'cpu')
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        self.intent_labels = intent_labels
        self.entity_labels = entity_labels
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.intent_criterion = nn.CrossEntropyLoss()
        self.entity_criterion = nn.CrossEntropyLoss(ignore_index=-100)
        
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_intent_acc': [],
            'val_intent_acc': [],
            'train_entity_f1': [],
            'val_entity_f1': []
        }
    
    def _prepare_batch(self, batch: Dict[str, np.ndarray]) -> Tuple[torch.Tensor, ...]:
        """
        Convert numpy arrays to PyTorch tensors and move to device.
        
        Args:
            batch: Dictionary with numpy arrays
            
        Returns:
            Tuple of tensors on the correct device
        """
        # Convert numpy arrays to PyTorch tensors
        input_ids = torch.tensor(batch['input_ids'], dtype=torch.long).to(self.device)
        attention_mask = torch.tensor(batch['attention_mask'], dtype=torch.float).to(self.device)
        intent_ids = torch.tensor(batch['intent_ids'], dtype=torch.long).to(self.device)
        tag_ids = torch.tensor(batch['tag_ids'], dtype=torch.long).to(self.device)
        
        return input_ids, attention_mask, intent_ids, tag_ids
    
    def train_epoch(self, train_data: List[Dict]) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            train_data: List of training batches
            
        Returns:
            Dictionary with training metrics
        """
        self.model.train()
        total_loss = 0.0
        intent_correct = 0
        intent_total = 0
        entity_correct = 0
        entity_total = 0
        
        for batch in train_data:
            input_ids, attention_mask, intent_ids, tag_ids = self._prepare_batch(batch)
            
            self.optimizer.zero_grad()
            
            # Forward pass
            intent_logits, entity_logits = self.model(input_ids, attention_mask)
            
            # Compute losses
            intent_loss = self.intent_criterion(intent_logits, intent_ids)
            
            # Reshape entity logits and tags for loss computation
            batch_size, seq_len, num_tags = entity_logits.shape
            entity_logits_flat = entity_logits.view(-1, num_tags)
            tag_ids_flat = tag_ids.view(-1)
            entity_loss = self.entity_criterion(entity_logits_flat, tag_ids_flat)
            
            # Combined loss
            loss = intent_loss + entity_loss
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            
            # Calculate intent accuracy
            intent_preds = torch.argmax(intent_logits, dim=1)
            intent_correct += (intent_preds == intent_ids).sum().item()
            intent_total += intent_ids.size(0)
            
            # Calculate entity accuracy (excluding padding)
            entity_preds = torch.argmax(entity_logits, dim=2)
            mask = tag_ids != -100
            entity_correct += ((entity_preds == tag_ids) & mask).sum().item()
            entity_total += mask.sum().item()
        
        metrics = {
            'loss': total_loss / len(train_data),
            'intent_acc': intent_correct / intent_total if intent_total > 0 else 0,
            'entity_acc': entity_correct / entity_total if entity_total > 0 else 0
        }
        
        return metrics
    
    def evaluate(self, val_data: List[Dict]) -> Dict[str, float]:
        """
        Evaluate the model on validation data.
        
        Args:
            val_data: List of validation batches
            
        Returns:
            Dictionary with evaluation metrics
        """
        self.model.eval()
        total_loss = 0.0
        intent_correct = 0
        intent_total = 0
        entity_correct = 0
        entity_total = 0
        
        with torch.no_grad():
            for batch in val_data:
                input_ids, attention_mask, intent_ids, tag_ids = self._prepare_batch(batch)
                
                # Forward pass
                intent_logits, entity_logits = self.model(input_ids, attention_mask)
                
                # Compute losses
                intent_loss = self.intent_criterion(intent_logits, intent_ids)
                
                batch_size, seq_len, num_tags = entity_logits.shape
                entity_logits_flat = entity_logits.view(-1, num_tags)
                tag_ids_flat = tag_ids.view(-1)
                entity_loss = self.entity_criterion(entity_logits_flat, tag_ids_flat)
                
                loss = intent_loss + entity_loss
                total_loss += loss.item()
                
                # Calculate intent accuracy
                intent_preds = torch.argmax(intent_logits, dim=1)
                intent_correct += (intent_preds == intent_ids).sum().item()
                intent_total += intent_ids.size(0)
                
                # Calculate entity accuracy
                entity_preds = torch.argmax(entity_logits, dim=2)
                mask = tag_ids != -100
                entity_correct += ((entity_preds == tag_ids) & mask).sum().item()
                entity_total += mask.sum().item()
        
        metrics = {
            'loss': total_loss / len(val_data) if len(val_data) > 0 else 0,
            'intent_acc': intent_correct / intent_total if intent_total > 0 else 0,
            'entity_acc': entity_correct / entity_total if entity_total > 0 else 0
        }
        
        return metrics
    
    def train(
        self,
        train_data: List[Dict],
        val_data: List[Dict] = None,
        epochs: int = 10,
        early_stopping_patience: int = 3
    ) -> Dict[str, List[float]]:
        """
        Train the model for multiple epochs.
        
        Args:
            train_data: List of training batches
            val_data: Optional list of validation batches
            epochs: Number of training epochs
            early_stopping_patience: Patience for early stopping
            
        Returns:
            Training history dictionary
        """
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            train_metrics = self.train_epoch(train_data)
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_intent_acc'].append(train_metrics['intent_acc'])
            
            print(f"Epoch {epoch + 1}/{epochs}")
            print(f"  Train Loss: {train_metrics['loss']:.4f}")
            print(f"  Train Intent Acc: {train_metrics['intent_acc']:.4f}")
            print(f"  Train Entity Acc: {train_metrics['entity_acc']:.4f}")
            
            if val_data:
                val_metrics = self.evaluate(val_data)
                self.history['val_loss'].append(val_metrics['loss'])
                self.history['val_intent_acc'].append(val_metrics['intent_acc'])
                
                print(f"  Val Loss: {val_metrics['loss']:.4f}")
                print(f"  Val Intent Acc: {val_metrics['intent_acc']:.4f}")
                print(f"  Val Entity Acc: {val_metrics['entity_acc']:.4f}")
                
                # Early stopping check
                if val_metrics['loss'] < best_val_loss:
                    best_val_loss = val_metrics['loss']
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= early_stopping_patience:
                        print(f"Early stopping triggered at epoch {epoch + 1}")
                        break
            
            print()
        
        return self.history
    
    def predict(self, input_ids: np.ndarray, attention_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions on input data.
        
        Args:
            input_ids: Input token IDs (numpy array)
            attention_mask: Attention mask (numpy array)
            
        Returns:
            Tuple of (intent_predictions, entity_predictions) as numpy arrays
        """
        self.model.eval()
        
        # Convert to tensors
        input_ids_tensor = torch.tensor(input_ids, dtype=torch.long).to(self.device)
        attention_mask_tensor = torch.tensor(attention_mask, dtype=torch.float).to(self.device)
        
        with torch.no_grad():
            intent_logits, entity_logits = self.model(input_ids_tensor, attention_mask_tensor)
            
            intent_preds = torch.argmax(intent_logits, dim=1).cpu().numpy()
            entity_preds = torch.argmax(entity_logits, dim=2).cpu().numpy()
        
        return intent_preds, entity_preds
    
    def save_model(self, path: str):
        """Save the model state dict."""
        torch.save(self.model.state_dict(), path)
        print(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load the model state dict."""
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        print(f"Model loaded from {path}")


def create_batches(
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    intent_ids: np.ndarray,
    tag_ids: np.ndarray,
    batch_size: int = 32
) -> List[Dict[str, np.ndarray]]:
    """
    Create batches from arrays.
    
    Args:
        input_ids: Token ID arrays
        attention_mask: Attention mask arrays
        intent_ids: Intent label IDs
        tag_ids: Entity tag IDs
        batch_size: Batch size
        
    Returns:
        List of batch dictionaries
    """
    num_samples = len(input_ids)
    batches = []
    
    for i in range(0, num_samples, batch_size):
        batch = {
            'input_ids': input_ids[i:i + batch_size],
            'attention_mask': attention_mask[i:i + batch_size],
            'intent_ids': intent_ids[i:i + batch_size],
            'tag_ids': tag_ids[i:i + batch_size]
        }
        batches.append(batch)
    
    return batches


class Trainer:
    """
    Trainer class for the notebook compatibility.
    Wraps the training loop for intent classification and entity extraction.
    """
    
    def __init__(self, model, tokenizer, intent_labels=None, entity_labels=None,
                 loss_fn=None, learning_rate=0.001, device=None):
        """
        Initialize the trainer.
        
        Args:
            model: The neural network model
            tokenizer: The tokenizer for text encoding
            intent_labels: List of intent label names (optional)
            entity_labels: List of entity label names (optional)
            loss_fn: Custom loss function (optional)
            learning_rate: Learning rate for optimizer
            device: Device to use ('cuda' or 'cpu')
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        self.tokenizer = tokenizer
        self.intent_labels = intent_labels or []
        self.entity_labels = entity_labels or []
        self.loss_fn = loss_fn
        self.learning_rate = learning_rate
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.intent_criterion = nn.CrossEntropyLoss()
        self.entity_criterion = nn.CrossEntropyLoss(ignore_index=-100)
        
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_intent_acc': [],
            'val_intent_acc': [],
            'train_intent_accuracy': [],
            'val_intent_accuracy': [],
        }
    
    def _prepare_batch(self, batch_data, max_length=64):
        """Prepare a batch of data for training."""
        texts = [item['text'] for item in batch_data]
        intents = [item['intent'] for item in batch_data]
        
        # Encode texts
        encoded = self.tokenizer.encode_batch(texts, max_length=max_length)
        
        # Convert to tensors
        input_ids = torch.tensor(encoded['input_ids'], dtype=torch.long).to(self.device)
        attention_mask = torch.tensor(encoded['attention_mask'], dtype=torch.float).to(self.device)
        
        # Convert intent labels to IDs
        intent_to_id = {label: i for i, label in enumerate(self.intent_labels)}
        intent_ids = torch.tensor([intent_to_id.get(intent, 0) for intent in intents], dtype=torch.long).to(self.device)
        
        # Create tag IDs (simplified - just use padding)
        batch_size = len(texts)
        tag_ids = torch.full((batch_size, max_length), -100, dtype=torch.long).to(self.device)
        
        return input_ids, attention_mask, intent_ids, tag_ids
    
    def train_step(self, batch_data, max_length=64):
        """Perform a single training step."""
        self.model.train()
        
        input_ids, attention_mask, intent_ids, tag_ids = self._prepare_batch(batch_data, max_length)
        
        self.optimizer.zero_grad()
        
        # Forward pass - handle different output formats
        outputs = self.model(input_ids, attention_mask)
        
        if isinstance(outputs, tuple) and len(outputs) >= 2:
            intent_logits = outputs[0]
            entity_logits = outputs[1]
        else:
            intent_logits = outputs
            entity_logits = None
        
        # Compute intent loss
        intent_loss = self.intent_criterion(intent_logits, intent_ids)
        
        # Compute entity loss if available
        if entity_logits is not None:
            batch_size, seq_len, num_tags = entity_logits.shape
            entity_logits_flat = entity_logits.view(-1, num_tags)
            tag_ids_flat = tag_ids.view(-1)
            entity_loss = self.entity_criterion(entity_logits_flat, tag_ids_flat)
            loss = intent_loss + entity_loss
        else:
            loss = intent_loss
        
        # Backward pass
        loss.backward()
        self.optimizer.step()
        
        # Calculate accuracy
        intent_preds = torch.argmax(intent_logits, dim=1)
        intent_acc = (intent_preds == intent_ids).float().mean().item()
        
        return {
            'loss': loss.item(),
            'intent_acc': intent_acc
        }
    
    def evaluate(self, data, batch_size=16, max_length=64):
        """Evaluate the model on given data."""
        self.model.eval()
        total_loss = 0.0
        total_intent_correct = 0
        total_samples = 0
        
        with torch.no_grad():
            for i in range(0, len(data), batch_size):
                batch_data = data[i:i + batch_size]
                input_ids, attention_mask, intent_ids, tag_ids = self._prepare_batch(batch_data, max_length)
                
                outputs = self.model(input_ids, attention_mask)
                
                if isinstance(outputs, tuple) and len(outputs) >= 2:
                    intent_logits = outputs[0]
                    entity_logits = outputs[1]
                else:
                    intent_logits = outputs
                    entity_logits = None
                
                # Compute loss
                intent_loss = self.intent_criterion(intent_logits, intent_ids)
                
                if entity_logits is not None:
                    batch_size_actual, seq_len, num_tags = entity_logits.shape
                    entity_logits_flat = entity_logits.view(-1, num_tags)
                    tag_ids_flat = tag_ids.view(-1)
                    entity_loss = self.entity_criterion(entity_logits_flat, tag_ids_flat)
                    loss = intent_loss + entity_loss
                else:
                    loss = intent_loss
                
                total_loss += loss.item() * len(batch_data)
                
                # Calculate accuracy
                intent_preds = torch.argmax(intent_logits, dim=1)
                total_intent_correct += (intent_preds == intent_ids).sum().item()
                total_samples += len(batch_data)
        
        return {
            'loss': total_loss / total_samples if total_samples > 0 else 0,
            'intent_acc': total_intent_correct / total_samples if total_samples > 0 else 0
        }
    
    def train(self, train_data, val_data=None, epochs=10, batch_size=16, max_length=64,
              early_stopping_patience=3, checkpoint_path=None):
        """
        Train the model for multiple epochs.
        
        Args:
            train_data: List of training examples
            val_data: Optional list of validation examples
            epochs: Number of training epochs
            batch_size: Batch size
            max_length: Maximum sequence length
            early_stopping_patience: Patience for early stopping
            checkpoint_path: Optional path to save best model
            
        Returns:
            Training history dictionary
        """
        print(f"Starting training for {epochs} epochs...")
        print(f"Train samples: {len(train_data)}, Val samples: {len(val_data) if val_data else 0}")
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            # Training
            epoch_losses = []
            epoch_accs = []
            
            # Shuffle training data
            import random
            shuffled_data = train_data.copy()
            random.shuffle(shuffled_data)
            
            for i in range(0, len(shuffled_data), batch_size):
                batch_data = shuffled_data[i:i + batch_size]
                metrics = self.train_step(batch_data, max_length)
                epoch_losses.append(metrics['loss'])
                epoch_accs.append(metrics['intent_acc'])
            
            train_loss = sum(epoch_losses) / len(epoch_losses)
            train_acc = sum(epoch_accs) / len(epoch_accs)
            
            self.history['train_loss'].append(train_loss)
            self.history['train_intent_acc'].append(train_acc)
            self.history['train_intent_accuracy'].append(train_acc)
            
            print(f"Epoch {epoch + 1}/{epochs}")
            print(f"  Train Loss: {train_loss:.4f}, Train Intent Acc: {train_acc:.4f}")
            
            # Validation
            if val_data:
                val_metrics = self.evaluate(val_data, batch_size, max_length)
                self.history['val_loss'].append(val_metrics['loss'])
                self.history['val_intent_acc'].append(val_metrics['intent_acc'])
                self.history['val_intent_accuracy'].append(val_metrics['intent_acc'])
                
                print(f"  Val Loss: {val_metrics['loss']:.4f}, Val Intent Acc: {val_metrics['intent_acc']:.4f}")
                
                # Early stopping
                if val_metrics['loss'] < best_val_loss:
                    best_val_loss = val_metrics['loss']
                    patience_counter = 0
                    if checkpoint_path:
                        torch.save(self.model.state_dict(), checkpoint_path)
                else:
                    patience_counter += 1
                    if patience_counter >= early_stopping_patience:
                        print(f"Early stopping at epoch {epoch + 1}")
                        break
        
        return self.history
