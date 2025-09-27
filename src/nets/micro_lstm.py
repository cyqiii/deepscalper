"""
Micro-level LSTM encoder for DeepScalper.

Implements the micro encoder that processes high-frequency data sequences,
including order book data and private state sequences as described in the paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class MicroLSTMEncoder(nn.Module):
    """
    Micro-level LSTM encoder for processing sequential data.
    
    This encoder processes:
    - High-frequency market data sequences
    - Order book data (if available)
    - Private state sequences (position, cash, time)
    """
    
    def __init__(self, 
                 input_dim: int,
                 hidden_dim: int = 64,
                 num_layers: int = 2,
                 dropout_rate: float = 0.1,
                 bidirectional: bool = False,
                 sequence_length: int = 60):
        """
        Initialize micro LSTM encoder.
        
        Args:
            input_dim: Input feature dimension per timestep
            hidden_dim: LSTM hidden dimension
            num_layers: Number of LSTM layers
            dropout_rate: Dropout rate between LSTM layers
            bidirectional: Whether to use bidirectional LSTM
            sequence_length: Length of input sequences
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.sequence_length = sequence_length
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout_rate if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )
        
        # Output projection
        lstm_output_dim = hidden_dim * (2 if bidirectional else 1)
        self.output_proj = nn.Linear(lstm_output_dim, hidden_dim)
        
        # Initialize weights
        self._initialize_weights()
        
        logger.info(f"Initialized MicroLSTMEncoder: {input_dim} -> LSTM({hidden_dim}) -> {hidden_dim}")
    
    def _initialize_weights(self):
        """Initialize LSTM weights."""
        for name, param in self.lstm.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
    
    def forward(self, x: torch.Tensor, hidden: Optional[Tuple] = None) -> Tuple[torch.Tensor, Tuple]:
        """
        Forward pass through LSTM encoder.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_dim)
            hidden: Previous hidden state (optional)
            
        Returns:
            Tuple of (output, hidden_state)
        """
        # LSTM forward pass
        lstm_out, hidden = self.lstm(x, hidden)
        
        # Take the last timestep output
        last_output = lstm_out[:, -1, :]  # (batch_size, lstm_output_dim)
        
        # Project to output dimension
        output = self.output_proj(last_output)
        
        return output, hidden
    
    def get_sequence_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Get embedding for the entire sequence."""
        lstm_out, _ = self.lstm(x)
        return lstm_out  # (batch_size, sequence_length, hidden_dim)


class PrivateStateEncoder(nn.Module):
    """
    Encoder for private state sequences (position, cash, time).
    
    Processes the agent's private state over time to capture
    trading patterns and risk management decisions.
    """
    
    def __init__(self, 
                 private_state_dim: int = 3,
                 hidden_dim: int = 32,
                 sequence_length: int = 60):
        """
        Initialize private state encoder.
        
        Args:
            private_state_dim: Dimension of private state (position, cash, time)
            hidden_dim: Hidden dimension for processing
            sequence_length: Length of private state sequences
        """
        super().__init__()
        
        self.private_state_dim = private_state_dim
        self.hidden_dim = hidden_dim
        self.sequence_length = sequence_length
        
        # Private state processing
        self.private_mlp = nn.Sequential(
            nn.Linear(private_state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Temporal processing
        self.temporal_lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True
        )
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        
        # Initialize weights
        self._initialize_weights()
        
        logger.info(f"Initialized PrivateStateEncoder: {private_state_dim} -> {hidden_dim}")
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, private_states: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through private state encoder.
        
        Args:
            private_states: Private state sequences of shape (batch_size, sequence_length, private_state_dim)
            
        Returns:
            Encoded private state representation
        """
        # Process each private state
        processed_states = self.private_mlp(private_states)
        
        # Temporal processing
        lstm_out, _ = self.temporal_lstm(processed_states)
        
        # Take the last timestep
        last_output = lstm_out[:, -1, :]
        
        # Output projection
        output = self.output_proj(last_output)
        
        return output


class MicroEncoderWithPrivateState(nn.Module):
    """
    Combined micro encoder that processes both market sequences and private state.
    
    This is the main micro encoder used in DeepScalper when micro-level data
    is available (e.g., order book data, high-frequency market data).
    """
    
    def __init__(self, 
                 market_input_dim: int,
                 private_state_dim: int = 3,
                 market_hidden_dim: int = 64,
                 private_hidden_dim: int = 32,
                 output_dim: int = 64,
                 sequence_length: int = 60,
                 dropout_rate: float = 0.1):
        """
        Initialize combined micro encoder.
        
        Args:
            market_input_dim: Dimension of market sequence features
            private_state_dim: Dimension of private state
            market_hidden_dim: Hidden dimension for market encoder
            private_hidden_dim: Hidden dimension for private state encoder
            output_dim: Final output dimension
            sequence_length: Length of input sequences
            dropout_rate: Dropout rate
        """
        super().__init__()
        
        self.market_input_dim = market_input_dim
        self.private_state_dim = private_state_dim
        self.output_dim = output_dim
        self.sequence_length = sequence_length
        
        # Market sequence encoder
        self.market_encoder = MicroLSTMEncoder(
            input_dim=market_input_dim,
            hidden_dim=market_hidden_dim,
            sequence_length=sequence_length,
            dropout_rate=dropout_rate
        )
        
        # Private state encoder
        self.private_encoder = PrivateStateEncoder(
            private_state_dim=private_state_dim,
            hidden_dim=private_hidden_dim,
            sequence_length=sequence_length
        )
        
        # Fusion layer
        total_dim = market_hidden_dim + private_hidden_dim
        if total_dim != output_dim:
            self.fusion_layer = nn.Linear(total_dim, output_dim)
        else:
            self.fusion_layer = None
        
        logger.info(f"Initialized MicroEncoderWithPrivateState: "
                   f"market={market_input_dim}, private={private_state_dim} -> {output_dim}")
    
    def forward(self, 
                market_sequences: torch.Tensor,
                private_sequences: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through combined micro encoder.
        
        Args:
            market_sequences: Market data sequences (batch_size, sequence_length, market_input_dim)
            private_sequences: Private state sequences (batch_size, sequence_length, private_state_dim)
            
        Returns:
            Combined micro representation
        """
        # Encode market sequences
        market_embedding = self.market_encoder(market_sequences)[0]
        
        # Encode private state sequences
        private_embedding = self.private_encoder(private_sequences)
        
        # Combine embeddings
        combined_embedding = torch.cat([market_embedding, private_embedding], dim=-1)
        
        # Apply fusion layer if needed
        if self.fusion_layer is not None:
            combined_embedding = self.fusion_layer(combined_embedding)
        
        return combined_embedding
    
    def get_market_embedding(self, market_sequences: torch.Tensor) -> torch.Tensor:
        """Get only market sequence embedding."""
        return self.market_encoder(market_sequences)[0]
    
    def get_private_embedding(self, private_sequences: torch.Tensor) -> torch.Tensor:
        """Get only private state embedding."""
        return self.private_encoder(private_sequences)


class MicroEncoderFallback(nn.Module):
    """
    Fallback micro encoder for when micro-level data is not available.
    
    This encoder processes only private state sequences when order book
    or high-frequency market data is not available.
    """
    
    def __init__(self, 
                 private_state_dim: int = 3,
                 hidden_dim: int = 64,
                 output_dim: int = 64,
                 sequence_length: int = 60):
        """
        Initialize fallback micro encoder.
        
        Args:
            private_state_dim: Dimension of private state
            hidden_dim: Hidden dimension
            output_dim: Output dimension
            sequence_length: Length of private state sequences
        """
        super().__init__()
        
        self.private_state_dim = private_state_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.sequence_length = sequence_length
        
        # Simple LSTM for private state sequences
        self.lstm = nn.LSTM(
            input_size=private_state_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True
        )
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        
        logger.info(f"Initialized MicroEncoderFallback: {private_state_dim} -> {output_dim}")
    
    def forward(self, private_sequences: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through fallback encoder.
        
        Args:
            private_sequences: Private state sequences (batch_size, sequence_length, private_state_dim)
            
        Returns:
            Encoded representation
        """
        # LSTM processing
        lstm_out, _ = self.lstm(private_sequences)
        
        # Take the last timestep
        last_output = lstm_out[:, -1, :]
        
        # Output projection
        output = self.output_proj(last_output)
        
        return output


def create_micro_encoder(config: Dict, 
                        market_input_dim: int = 0,
                        private_state_dim: int = 3,
                        use_micro_data: bool = False) -> nn.Module:
    """
    Factory function to create micro encoder.
    
    Args:
        config: Configuration dictionary
        market_input_dim: Dimension of market sequence features
        private_state_dim: Dimension of private state
        use_micro_data: Whether micro-level data is available
        
    Returns:
        Configured micro encoder
    """
    model_config = config['model']
    
    if use_micro_data and market_input_dim > 0:
        # Full micro encoder with market sequences
        return MicroEncoderWithPrivateState(
            market_input_dim=market_input_dim,
            private_state_dim=private_state_dim,
            market_hidden_dim=model_config['micro_hidden_dim'],
            private_hidden_dim=model_config.get('private_hidden_dim', 32),
            output_dim=model_config['shared_hidden_dim'],
            sequence_length=config['data'].get('lookback_window', 60),
            dropout_rate=model_config.get('dropout_rate', 0.1)
        )
    else:
        # Fallback encoder with only private state
        return MicroEncoderFallback(
            private_state_dim=private_state_dim,
            hidden_dim=model_config['micro_hidden_dim'],
            output_dim=model_config['shared_hidden_dim'],
            sequence_length=config['data'].get('lookback_window', 60)
        )


if __name__ == "__main__":
    # Example usage
    import yaml
    
    # Load configuration
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Test micro encoder with market data
    market_dim = 20  # Order book features
    private_dim = 3  # Position, cash, time
    
    encoder = create_micro_encoder(config, market_dim, private_dim, use_micro_data=True)
    
    # Test forward pass
    batch_size = 32
    sequence_length = 60
    market_sequences = torch.randn(batch_size, sequence_length, market_dim)
    private_sequences = torch.randn(batch_size, sequence_length, private_dim)
    
    output = encoder(market_sequences, private_sequences)
    print(f"Micro encoder output shape: {output.shape}")
    
    # Test fallback encoder
    fallback_encoder = create_micro_encoder(config, use_micro_data=False)
    fallback_output = fallback_encoder(private_sequences)
    print(f"Fallback encoder output shape: {fallback_output.shape}")
