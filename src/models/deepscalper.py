"""
DeepScalper model implementation.

Implements the complete DeepScalper architecture as described in the paper,
combining macro and micro encoders with BDQ network and hindsight rewards.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any
import logging
import numpy as np

from ..nets.macro_mlp import MacroEncoderWithEvents
from ..nets.micro_lstm import create_micro_encoder
from ..nets.bdq_heads import BDQWithAuxiliary, BDQTargetNetwork
from ..replay import HindsightReplayBuffer

logger = logging.getLogger(__name__)


class DeepScalper(nn.Module):
    """
    DeepScalper model for Treasury futures trading.
    
    Implements the complete architecture from the paper:
    - Macro encoder for market and event features
    - Micro encoder for sequential data (if available)
    - BDQ network for branching actions
    - Auxiliary volatility prediction
    - Hindsight reward bonuses during training
    """
    
    def __init__(self, 
                 config: Dict,
                 market_input_dim: int,
                 event_input_dim: int = 0,
                 private_state_dim: int = 3,
                 price_action_dim: int = 21,
                 quantity_action_dim: int = 11,
                 use_micro_data: bool = False):
        """
        Initialize DeepScalper model.
        
        Args:
            config: Configuration dictionary
            market_input_dim: Dimension of market features
            event_input_dim: Dimension of event features
            private_state_dim: Dimension of private state
            price_action_dim: Number of price actions
            quantity_action_dim: Number of quantity actions
            use_micro_data: Whether micro-level data is available
        """
        super().__init__()
        
        self.config = config
        self.market_input_dim = market_input_dim
        self.event_input_dim = event_input_dim
        self.private_state_dim = private_state_dim
        self.price_action_dim = price_action_dim
        self.quantity_action_dim = quantity_action_dim
        self.use_micro_data = use_micro_data
        
        # Macro encoder for market and event features
        self.macro_encoder = MacroEncoderWithEvents(
            market_input_dim=market_input_dim,
            event_input_dim=event_input_dim,
            market_hidden_dims=config['model']['macro_hidden_dims'],
            event_hidden_dim=config['model'].get('event_hidden_dim', 32),
            output_dim=config['model']['shared_hidden_dim'],
            dropout_rate=config['model'].get('dropout_rate', 0.1)
        )
        
        # Micro encoder for sequential data (if available)
        if use_micro_data:
            self.micro_encoder = create_micro_encoder(
                config, 
                market_input_dim=market_input_dim,
                private_state_dim=private_state_dim,
                use_micro_data=True
            )
            micro_output_dim = config['model']['shared_hidden_dim']
        else:
            self.micro_encoder = None
            micro_output_dim = 0
        
        # Combined input dimension for BDQ network
        bdq_input_dim = config['model']['shared_hidden_dim'] + micro_output_dim
        
        # BDQ network with auxiliary head
        self.bdq_network = BDQWithAuxiliary(
            input_dim=bdq_input_dim,
            price_action_dim=price_action_dim,
            quantity_action_dim=quantity_action_dim,
            shared_hidden_dim=config['model']['shared_hidden_dim'],
            dueling_hidden_dim=config['model']['dueling_hidden_dim'],
            auxiliary_hidden_dim=config['model']['volatility_hidden_dim'],
            auxiliary_output_dim=1,
            dropout_rate=config['model'].get('dropout_rate', 0.1)
        )
        
        # Target network for stable training
        self.target_network = BDQTargetNetwork(
            input_dim=config['model']['shared_hidden_dim'],  # Use shared_hidden_dim as input
            price_action_dim=price_action_dim,
            quantity_action_dim=quantity_action_dim,
            tau=config['training'].get('target_update_tau', 0.005),
            shared_hidden_dim=config['model']['shared_hidden_dim'],
            dueling_hidden_dim=config['model']['dueling_hidden_dim'],
            dropout_rate=config['model'].get('dropout_rate', 0.1)
        )
        
        # Hindsight reward parameters
        self.hindsight_horizons = config['model']['hindsight_horizons']
        self.hindsight_weights = config['model']['hindsight_weights']
        self.volatility_weight = config['model']['volatility_weight']
        
        # Training state
        self.training_mode = True
        
        logger.info(f"Initialized DeepScalper: market={market_input_dim}, event={event_input_dim}, "
                   f"micro={use_micro_data}, actions=({price_action_dim}, {quantity_action_dim})")
    
    def forward(self, 
                market_features: torch.Tensor,
                event_features: Optional[torch.Tensor] = None,
                micro_sequences: Optional[torch.Tensor] = None,
                private_sequences: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Forward pass through DeepScalper model.
        
        Args:
            market_features: Market features (OHLCV + technical indicators)
            event_features: Event features (optional)
            micro_sequences: Micro-level sequences (optional)
            private_sequences: Private state sequences (optional)
            
        Returns:
            Dictionary with model outputs
        """
        # Encode market and event features
        macro_embedding = self.macro_encoder(market_features, event_features)
        
        # Encode micro sequences if available
        if self.use_micro_data and self.micro_encoder is not None:
            if micro_sequences is not None and private_sequences is not None:
                micro_embedding = self.micro_encoder(micro_sequences, private_sequences)
            else:
                # Fallback to private state only
                if private_sequences is not None:
                    micro_embedding = self.micro_encoder(private_sequences)
                else:
                    micro_embedding = torch.zeros(macro_embedding.shape[0], 
                                                self.config['model']['shared_hidden_dim']).to(macro_embedding.device)
        else:
            micro_embedding = torch.zeros(macro_embedding.shape[0], 0).to(macro_embedding.device)
        
        # Combine embeddings
        if micro_embedding.shape[1] > 0:
            combined_embedding = torch.cat([macro_embedding, micro_embedding], dim=-1)
        else:
            combined_embedding = macro_embedding
        
        # Get BDQ outputs
        price_q_values, quantity_q_values, auxiliary_output = self.bdq_network(combined_embedding)
        
        return {
            'price_q_values': price_q_values,
            'quantity_q_values': quantity_q_values,
            'auxiliary_output': auxiliary_output,
            'macro_embedding': macro_embedding,
            'micro_embedding': micro_embedding,
            'combined_embedding': combined_embedding
        }
    
    def get_action(self, 
                   market_features: torch.Tensor,
                   event_features: Optional[torch.Tensor] = None,
                   micro_sequences: Optional[torch.Tensor] = None,
                   private_sequences: Optional[torch.Tensor] = None,
                   epsilon: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get action from the model.
        
        Args:
            market_features: Market features
            event_features: Event features (optional)
            micro_sequences: Micro sequences (optional)
            private_sequences: Private sequences (optional)
            epsilon: Exploration rate for epsilon-greedy
            
        Returns:
            Tuple of (price_action, quantity_action)
        """
        with torch.no_grad():
            outputs = self.forward(market_features, event_features, micro_sequences, private_sequences)
            price_q_values = outputs['price_q_values']
            quantity_q_values = outputs['quantity_q_values']
            
            # Epsilon-greedy action selection
            if epsilon > 0 and self.training_mode:
                # Random actions with probability epsilon
                if torch.rand(1).item() < epsilon:
                    price_action = torch.randint(0, self.price_action_dim, (price_q_values.shape[0],))
                    quantity_action = torch.randint(0, self.quantity_action_dim, (quantity_q_values.shape[0],))
                else:
                    price_action = price_q_values.argmax(dim=1)
                    quantity_action = quantity_q_values.argmax(dim=1)
            else:
                # Greedy action selection
                price_action = price_q_values.argmax(dim=1)
                quantity_action = quantity_q_values.argmax(dim=1)
            
            return price_action, quantity_action
    
    def calculate_loss(self, 
                      batch: Dict[str, torch.Tensor],
                      target_batch: Dict[str, torch.Tensor],
                      hindsight_rewards: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Calculate training loss.
        
        Args:
            batch: Current batch data
            target_batch: Target batch data
            hindsight_rewards: Hindsight reward bonuses (optional)
            
        Returns:
            Dictionary with loss components
        """
        # Get model outputs
        outputs = self.forward(
            batch['market_features'],
            batch.get('event_features'),
            batch.get('micro_sequences'),
            batch.get('private_sequences')
        )
        
        # Q-learning loss for price head
        price_q_values = outputs['price_q_values']
        price_actions = batch['price_actions']
        price_q = price_q_values.gather(1, price_actions.unsqueeze(1)).squeeze(1)
        
        # Q-learning loss for quantity head
        quantity_q_values = outputs['quantity_q_values']
        quantity_actions = batch['quantity_actions']
        quantity_q = quantity_q_values.gather(1, quantity_actions.unsqueeze(1)).squeeze(1)
        
        # Target Q-values from target network
        with torch.no_grad():
            target_outputs = self.target_network.forward(target_batch['combined_embedding'])
            target_price_q = target_outputs[0].max(dim=1)[0]
            target_quantity_q = target_outputs[1].max(dim=1)[0]
        
        # Calculate TD targets
        rewards = batch['rewards']
        dones = batch['dones']
        gamma = self.config['training'].get('gamma', 0.99)
        
        # Add hindsight rewards if available
        if hindsight_rewards is not None:
            rewards = rewards + hindsight_rewards
        
        # Convert boolean dones to float for arithmetic
        dones_float = dones.float()
        price_targets = rewards + gamma * target_price_q * (1 - dones_float)
        quantity_targets = rewards + gamma * target_quantity_q * (1 - dones_float)
        
        # TD errors
        price_errors = F.mse_loss(price_q, price_targets, reduction='none')
        quantity_errors = F.mse_loss(quantity_q, quantity_targets, reduction='none')
        
        # Combined Q-learning loss
        q_loss = price_errors.mean() + quantity_errors.mean()
        
        # Auxiliary volatility loss
        auxiliary_output = outputs['auxiliary_output']
        volatility_targets = batch.get('volatility_targets', torch.zeros_like(auxiliary_output))
        volatility_loss = F.mse_loss(auxiliary_output, volatility_targets)
        
        # Total loss
        total_loss = q_loss + self.volatility_weight * volatility_loss
        
        return {
            'total_loss': total_loss,
            'q_loss': q_loss,
            'price_loss': price_errors.mean(),
            'quantity_loss': quantity_errors.mean(),
            'volatility_loss': volatility_loss,
            'price_errors': price_errors,
            'quantity_errors': quantity_errors
        }
    
    def calculate_hindsight_rewards(self, 
                                  batch: Dict[str, torch.Tensor],
                                  future_returns: torch.Tensor,
                                  positions: torch.Tensor) -> torch.Tensor:
        """
        Calculate hindsight reward bonuses.
        
        Args:
            batch: Current batch data
            future_returns: Future returns for hindsight calculation
            positions: Position sizes
            
        Returns:
            Hindsight reward bonuses
        """
        # Convert rewards to tensor if it's a numpy array
        if isinstance(batch['rewards'], np.ndarray):
            rewards_tensor = torch.FloatTensor(batch['rewards']).to(future_returns.device)
        else:
            rewards_tensor = batch['rewards']
        
        hindsight_rewards = torch.zeros_like(rewards_tensor)
        
        for i, (horizon, weight) in enumerate(zip(self.hindsight_horizons, self.hindsight_weights)):
            if horizon < future_returns.shape[1]:
                # Calculate hindsight bonus for this horizon
                horizon_returns = future_returns[:, horizon]
                horizon_bonus = weight * horizon_returns * positions
                hindsight_rewards += horizon_bonus
        
        return hindsight_rewards
    
    def update_target_network(self):
        """Update target network with soft update."""
        self.target_network.update_target(self.bdq_network)
    
    def set_training_mode(self, training: bool):
        """Set training mode."""
        self.training_mode = training
        self.train(training)
    
    def get_embeddings(self, 
                      market_features: torch.Tensor,
                      event_features: Optional[torch.Tensor] = None,
                      micro_sequences: Optional[torch.Tensor] = None,
                      private_sequences: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Get model embeddings for analysis.
        
        Args:
            market_features: Market features
            event_features: Event features (optional)
            micro_sequences: Micro sequences (optional)
            private_sequences: Private sequences (optional)
            
        Returns:
            Dictionary with embeddings
        """
        with torch.no_grad():
            outputs = self.forward(market_features, event_features, micro_sequences, private_sequences)
            return {
                'macro_embedding': outputs['macro_embedding'],
                'micro_embedding': outputs['micro_embedding'],
                'combined_embedding': outputs['combined_embedding']
            }


def create_deepscalper_model(config: Dict,
                           market_input_dim: int,
                           event_input_dim: int = 0,
                           private_state_dim: int = 3,
                           price_action_dim: int = 21,
                           quantity_action_dim: int = 11,
                           use_micro_data: bool = False) -> DeepScalper:
    """
    Factory function to create DeepScalper model.
    
    Args:
        config: Configuration dictionary
        market_input_dim: Dimension of market features
        event_input_dim: Dimension of event features
        private_state_dim: Dimension of private state
        price_action_dim: Number of price actions
        quantity_action_dim: Number of quantity actions
        use_micro_data: Whether micro-level data is available
        
    Returns:
        Configured DeepScalper model
    """
    return DeepScalper(
        config=config,
        market_input_dim=market_input_dim,
        event_input_dim=event_input_dim,
        private_state_dim=private_state_dim,
        price_action_dim=price_action_dim,
        quantity_action_dim=quantity_action_dim,
        use_micro_data=use_micro_data
    )


if __name__ == "__main__":
    # Example usage
    import yaml
    
    # Load configuration
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Test DeepScalper model
    market_dim = 20
    event_dim = 10
    private_dim = 3
    price_actions = 21
    quantity_actions = 11
    
    model = create_deepscalper_model(
        config=config,
        market_input_dim=market_dim,
        event_input_dim=event_dim,
        private_state_dim=private_dim,
        price_action_dim=price_actions,
        quantity_action_dim=quantity_actions,
        use_micro_data=False
    )
    
    # Test forward pass
    batch_size = 32
    market_features = torch.randn(batch_size, market_dim)
    event_features = torch.randn(batch_size, event_dim)
    
    outputs = model(market_features, event_features)
    print(f"Model outputs:")
    print(f"  Price Q-values: {outputs['price_q_values'].shape}")
    print(f"  Quantity Q-values: {outputs['quantity_q_values'].shape}")
    print(f"  Auxiliary output: {outputs['auxiliary_output'].shape}")
    print(f"  Macro embedding: {outputs['macro_embedding'].shape}")
    
    # Test action selection
    price_action, quantity_action = model.get_action(market_features, event_features)
    print(f"Selected actions - Price: {price_action.shape}, Quantity: {quantity_action.shape}")
    
    # Test loss calculation
    batch = {
        'market_features': market_features,
        'event_features': event_features,
        'price_actions': torch.randint(0, price_actions, (batch_size,)),
        'quantity_actions': torch.randint(0, quantity_actions, (batch_size,)),
        'rewards': torch.randn(batch_size),
        'dones': torch.randint(0, 2, (batch_size,)).bool(),
        'volatility_targets': torch.randn(batch_size, 1)
    }
    
    target_batch = {
        'combined_embedding': outputs['combined_embedding']
    }
    
    losses = model.calculate_loss(batch, target_batch)
    print(f"Loss components:")
    for key, value in losses.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.item():.4f}")
        else:
            print(f"  {key}: {value}")
