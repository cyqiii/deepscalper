"""
Macro-level MLP encoder for DeepScalper.

Implements the macro encoder that processes OHLCV data, technical indicators,
and event features as described in the DeepScalper paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)


class MacroMLPEncoder(nn.Module):
    """
    Macro-level MLP encoder for processing market and event features.
    
    This encoder processes:
    - OHLCV data
    - Technical indicators (11 indicators from the paper)
    - Event features (economic events, FOMC meetings, Treasury auctions)
    """
    
    def __init__(self, 
                 input_dim: int,
                 hidden_dims: List[int] = [128, 64],
                 output_dim: int = 64,
                 dropout_rate: float = 0.1,
                 activation: str = 'relu'):
        """
        Initialize macro MLP encoder.
        
        Args:
            input_dim: Input feature dimension
            hidden_dims: List of hidden layer dimensions
            output_dim: Output embedding dimension
            dropout_rate: Dropout rate for regularization
            activation: Activation function ('relu', 'gelu', 'tanh')
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        self.dropout_rate = dropout_rate
        
        # Build MLP layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                self._get_activation(activation),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.mlp = nn.Sequential(*layers)
        
        # Initialize weights
        self._initialize_weights()
        
        logger.info(f"Initialized MacroMLPEncoder: {input_dim} -> {hidden_dims} -> {output_dim}")
    
    def _get_activation(self, activation: str) -> nn.Module:
        """Get activation function module."""
        if activation == 'relu':
            return nn.ReLU()
        elif activation == 'gelu':
            return nn.GELU()
        elif activation == 'tanh':
            return nn.Tanh()
        else:
            raise ValueError(f"Unknown activation: {activation}")
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the macro encoder.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            
        Returns:
            Encoded representation of shape (batch_size, output_dim)
        """
        return self.mlp(x)
    
    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Get embedding without final activation."""
        # Forward through all layers except the last
        for i, layer in enumerate(self.mlp[:-1]):
            x = layer(x)
        
        # Apply final linear layer without activation
        x = self.mlp[-1](x)
        return x


class EventFeatureEncoder(nn.Module):
    """
    Specialized encoder for economic event features.
    
    Processes event features with attention mechanism to focus on
    relevant events for trading decisions.
    """
    
    def __init__(self, 
                 event_input_dim: int,
                 hidden_dim: int = 32,
                 num_attention_heads: int = 4,
                 dropout_rate: float = 0.1):
        """
        Initialize event feature encoder.
        
        Args:
            event_input_dim: Dimension of event features
            hidden_dim: Hidden dimension for processing
            num_attention_heads: Number of attention heads
            dropout_rate: Dropout rate
        """
        super().__init__()
        
        self.event_input_dim = event_input_dim
        self.hidden_dim = hidden_dim
        self.num_attention_heads = num_attention_heads
        
        # Event feature processing
        self.event_mlp = nn.Sequential(
            nn.Linear(event_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Multi-head attention for event importance
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_attention_heads,
            dropout=dropout_rate,
            batch_first=True
        )
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        
        # Initialize weights
        self._initialize_weights()
        
        logger.info(f"Initialized EventFeatureEncoder: {event_input_dim} -> {hidden_dim}")
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through event encoder.
        
        Args:
            x: Event features of shape (batch_size, event_input_dim)
            
        Returns:
            Encoded event representation of shape (batch_size, hidden_dim)
        """
        # Process event features
        event_features = self.event_mlp(x)
        
        # Reshape for attention (batch_size, 1, hidden_dim)
        event_features = event_features.unsqueeze(1)
        
        # Self-attention on event features
        attended_features, _ = self.attention(
            event_features, event_features, event_features
        )
        
        # Output projection
        output = self.output_proj(attended_features.squeeze(1))
        
        return output


class MacroEncoderWithEvents(nn.Module):
    """
    Combined macro encoder that processes both market and event features.
    
    This is the main macro encoder used in DeepScalper, combining:
    - Market features (OHLCV + technical indicators)
    - Event features (economic events, FOMC, auctions)
    """
    
    def __init__(self, 
                 market_input_dim: int,
                 event_input_dim: int,
                 market_hidden_dims: List[int] = [128, 64],
                 event_hidden_dim: int = 32,
                 output_dim: int = 64,
                 dropout_rate: float = 0.1,
                 use_event_attention: bool = True):
        """
        Initialize combined macro encoder.
        
        Args:
            market_input_dim: Dimension of market features
            event_input_dim: Dimension of event features
            market_hidden_dims: Hidden dimensions for market encoder
            event_hidden_dim: Hidden dimension for event encoder
            output_dim: Final output dimension
            dropout_rate: Dropout rate
            use_event_attention: Whether to use attention for events
        """
        super().__init__()
        
        self.market_input_dim = market_input_dim
        self.event_input_dim = event_input_dim
        self.output_dim = output_dim
        self.use_event_attention = use_event_attention
        
        # Market feature encoder
        self.market_encoder = MacroMLPEncoder(
            input_dim=market_input_dim,
            hidden_dims=market_hidden_dims,
            output_dim=output_dim // 2,
            dropout_rate=dropout_rate
        )
        
        # Event feature encoder
        if event_input_dim > 0:
            if use_event_attention:
                self.event_encoder = EventFeatureEncoder(
                    event_input_dim=event_input_dim,
                    hidden_dim=event_hidden_dim,
                    dropout_rate=dropout_rate
                )
                event_output_dim = event_hidden_dim
            else:
                self.event_encoder = MacroMLPEncoder(
                    input_dim=event_input_dim,
                    hidden_dims=[event_hidden_dim],
                    output_dim=event_hidden_dim,
                    dropout_rate=dropout_rate
                )
                event_output_dim = event_hidden_dim
        else:
            self.event_encoder = None
            event_output_dim = 0
        
        # Final fusion layer
        total_output_dim = output_dim // 2 + event_output_dim
        if total_output_dim != output_dim:
            self.fusion_layer = nn.Linear(total_output_dim, output_dim)
        else:
            self.fusion_layer = None
        
        logger.info(f"Initialized MacroEncoderWithEvents: "
                   f"market={market_input_dim}, event={event_input_dim} -> {output_dim}")
    
    def forward(self, 
                market_features: torch.Tensor, 
                event_features: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass through combined encoder.
        
        Args:
            market_features: Market features (OHLCV + technical indicators)
            event_features: Event features (optional)
            
        Returns:
            Combined market and event representation
        """
        # Encode market features
        market_embedding = self.market_encoder(market_features)
        
        # Encode event features if available
        if event_features is not None and self.event_encoder is not None:
            event_embedding = self.event_encoder(event_features)
            
            # Combine embeddings
            combined_embedding = torch.cat([market_embedding, event_embedding], dim=-1)
        else:
            combined_embedding = market_embedding
        
        # Apply fusion layer if needed
        if self.fusion_layer is not None:
            combined_embedding = self.fusion_layer(combined_embedding)
        
        return combined_embedding
    
    def get_market_embedding(self, market_features: torch.Tensor) -> torch.Tensor:
        """Get only market embedding."""
        return self.market_encoder(market_features)
    
    def get_event_embedding(self, event_features: torch.Tensor) -> torch.Tensor:
        """Get only event embedding."""
        if self.event_encoder is None:
            raise ValueError("No event encoder available")
        return self.event_encoder(event_features)


def create_macro_encoder(config: Dict, 
                        market_input_dim: int, 
                        event_input_dim: int = 0) -> MacroEncoderWithEvents:
    """
    Factory function to create macro encoder.
    
    Args:
        config: Configuration dictionary
        market_input_dim: Dimension of market features
        event_input_dim: Dimension of event features
        
    Returns:
        Configured macro encoder
    """
    model_config = config['model']
    
    return MacroEncoderWithEvents(
        market_input_dim=market_input_dim,
        event_input_dim=event_input_dim,
        market_hidden_dims=model_config['macro_hidden_dims'],
        event_hidden_dim=model_config.get('event_hidden_dim', 32),
        output_dim=model_config['shared_hidden_dim'],
        dropout_rate=model_config.get('dropout_rate', 0.1),
        use_event_attention=model_config.get('use_event_attention', True)
    )


if __name__ == "__main__":
    # Example usage
    import yaml
    
    # Load configuration
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Test macro encoder
    market_dim = 20  # OHLCV + technical indicators
    event_dim = 10   # Event features
    
    encoder = create_macro_encoder(config, market_dim, event_dim)
    
    # Test forward pass
    batch_size = 32
    market_features = torch.randn(batch_size, market_dim)
    event_features = torch.randn(batch_size, event_dim)
    
    output = encoder(market_features, event_features)
    print(f"Macro encoder output shape: {output.shape}")
    
    # Test without event features
    output_market_only = encoder(market_features, None)
    print(f"Market-only output shape: {output_market_only.shape}")
    
    # Test individual embeddings
    market_emb = encoder.get_market_embedding(market_features)
    event_emb = encoder.get_event_embedding(event_features)
    print(f"Market embedding shape: {market_emb.shape}")
    print(f"Event embedding shape: {event_emb.shape}")
