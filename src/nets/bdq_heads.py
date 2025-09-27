"""
Branching Dueling Q-Network (BDQ) heads for DeepScalper.

Implements the BDQ architecture as described in the DeepScalper paper,
with separate heads for price and quantity decisions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class DuelingHead(nn.Module):
    """
    Dueling network head that separates value and advantage estimation.
    
    Implements the dueling architecture:
    Q(s,a) = V(s) + A(s,a) - mean(A(s,a'))
    """
    
    def __init__(self, 
                 input_dim: int,
                 action_dim: int,
                 value_hidden_dim: int = 32,
                 advantage_hidden_dim: int = 32,
                 dropout_rate: float = 0.1):
        """
        Initialize dueling head.
        
        Args:
            input_dim: Input feature dimension
            action_dim: Number of possible actions
            value_hidden_dim: Hidden dimension for value head
            advantage_hidden_dim: Hidden dimension for advantage head
            dropout_rate: Dropout rate
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.action_dim = action_dim
        
        # Value head: V(s)
        self.value_head = nn.Sequential(
            nn.Linear(input_dim, value_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(value_hidden_dim, 1)
        )
        
        # Advantage head: A(s,a)
        self.advantage_head = nn.Sequential(
            nn.Linear(input_dim, advantage_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(advantage_hidden_dim, action_dim)
        )
        
        # Initialize weights
        self._initialize_weights()
        
        logger.info(f"Initialized DuelingHead: {input_dim} -> V(1) + A({action_dim})")
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through dueling head.
        
        Args:
            x: Input features of shape (batch_size, input_dim)
            
        Returns:
            Q-values of shape (batch_size, action_dim)
        """
        # Get value and advantage
        value = self.value_head(x)  # (batch_size, 1)
        advantage = self.advantage_head(x)  # (batch_size, action_dim)
        
        # Combine using dueling formula
        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)
        
        return q_values


class BranchingDuelingQNetwork(nn.Module):
    """
    Branching Dueling Q-Network (BDQ) for DeepScalper.
    
    Implements the BDQ architecture with separate heads for price and quantity decisions.
    Each head is a dueling network that estimates Q-values for its respective action space.
    """
    
    def __init__(self, 
                 input_dim: int,
                 price_action_dim: int,
                 quantity_action_dim: int,
                 shared_hidden_dim: int = 64,
                 dueling_hidden_dim: int = 32,
                 dropout_rate: float = 0.1):
        """
        Initialize BDQ network.
        
        Args:
            input_dim: Input feature dimension
            price_action_dim: Number of price actions
            quantity_action_dim: Number of quantity actions
            shared_hidden_dim: Hidden dimension for shared layers
            dueling_hidden_dim: Hidden dimension for dueling heads
            dropout_rate: Dropout rate
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.price_action_dim = price_action_dim
        self.quantity_action_dim = quantity_action_dim
        
        # Shared feature processing
        self.shared_layers = nn.Sequential(
            nn.Linear(input_dim, shared_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(shared_hidden_dim, shared_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # Price dueling head
        self.price_head = DuelingHead(
            input_dim=shared_hidden_dim,
            action_dim=price_action_dim,
            value_hidden_dim=dueling_hidden_dim,
            advantage_hidden_dim=dueling_hidden_dim,
            dropout_rate=dropout_rate
        )
        
        # Quantity dueling head
        self.quantity_head = DuelingHead(
            input_dim=shared_hidden_dim,
            action_dim=quantity_action_dim,
            value_hidden_dim=dueling_hidden_dim,
            advantage_hidden_dim=dueling_hidden_dim,
            dropout_rate=dropout_rate
        )
        
        # Initialize weights
        self._initialize_weights()
        
        logger.info(f"Initialized BDQ: {input_dim} -> Price({price_action_dim}) + Quantity({quantity_action_dim})")
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through BDQ network.
        
        Args:
            x: Input features of shape (batch_size, input_dim)
            
        Returns:
            Tuple of (price_q_values, quantity_q_values)
        """
        # Shared feature processing
        shared_features = self.shared_layers(x)
        
        # Get Q-values for each head
        price_q_values = self.price_head(shared_features)
        quantity_q_values = self.quantity_head(shared_features)
        
        return price_q_values, quantity_q_values
    
    def get_action(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get greedy actions from Q-values.
        
        Args:
            x: Input features
            
        Returns:
            Tuple of (price_action, quantity_action)
        """
        with torch.no_grad():
            price_q_values, quantity_q_values = self.forward(x)
            price_action = price_q_values.argmax(dim=1)
            quantity_action = quantity_q_values.argmax(dim=1)
        
        return price_action, quantity_action
    
    def get_q_values(self, x: torch.Tensor, price_actions: torch.Tensor, quantity_actions: torch.Tensor) -> torch.Tensor:
        """
        Get Q-values for specific actions.
        
        Args:
            x: Input features
            price_actions: Price actions taken
            quantity_actions: Quantity actions taken
            
        Returns:
            Q-values for the taken actions
        """
        price_q_values, quantity_q_values = self.forward(x)
        
        # Gather Q-values for taken actions
        price_q = price_q_values.gather(1, price_actions.unsqueeze(1)).squeeze(1)
        quantity_q = quantity_q_values.gather(1, quantity_actions.unsqueeze(1)).squeeze(1)
        
        return price_q, quantity_q


class BDQWithAuxiliary(nn.Module):
    """
    BDQ network with auxiliary volatility prediction head.
    
    Extends the BDQ network with an auxiliary head that predicts market volatility
    for risk-aware trading decisions.
    """
    
    def __init__(self, 
                 input_dim: int,
                 price_action_dim: int,
                 quantity_action_dim: int,
                 auxiliary_hidden_dim: int = 32,
                 auxiliary_output_dim: int = 1,
                 **bdq_kwargs):
        """
        Initialize BDQ with auxiliary head.
        
        Args:
            input_dim: Input feature dimension
            price_action_dim: Number of price actions
            quantity_action_dim: Number of quantity actions
            auxiliary_hidden_dim: Hidden dimension for auxiliary head
            auxiliary_output_dim: Output dimension for auxiliary prediction
            **bdq_kwargs: Additional arguments for BDQ network
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.auxiliary_output_dim = auxiliary_output_dim
        
        # Main BDQ network
        self.bdq_network = BranchingDuelingQNetwork(
            input_dim=input_dim,
            price_action_dim=price_action_dim,
            quantity_action_dim=quantity_action_dim,
            **bdq_kwargs
        )
        
        # Auxiliary volatility prediction head
        self.auxiliary_head = nn.Sequential(
            nn.Linear(input_dim, auxiliary_hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(auxiliary_hidden_dim, auxiliary_output_dim)
        )
        
        logger.info(f"Initialized BDQWithAuxiliary: {input_dim} -> BDQ + Auxiliary({auxiliary_output_dim})")
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through BDQ with auxiliary head.
        
        Args:
            x: Input features
            
        Returns:
            Tuple of (price_q_values, quantity_q_values, auxiliary_output)
        """
        # Get BDQ outputs
        price_q_values, quantity_q_values = self.bdq_network.forward(x)
        
        # Get auxiliary prediction
        auxiliary_output = self.auxiliary_head(x)
        
        return price_q_values, quantity_q_values, auxiliary_output
    
    def get_action(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get greedy actions from BDQ network."""
        return self.bdq_network.get_action(x)
    
    def get_q_values(self, x: torch.Tensor, price_actions: torch.Tensor, quantity_actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get Q-values for specific actions."""
        return self.bdq_network.get_q_values(x, price_actions, quantity_actions)


class BDQTargetNetwork(nn.Module):
    """
    Target network for BDQ with soft updates.
    
    Implements target network with Polyak averaging for stable training.
    """
    
    def __init__(self, 
                 input_dim: int,
                 price_action_dim: int,
                 quantity_action_dim: int,
                 tau: float = 0.005,
                 **bdq_kwargs):
        """
        Initialize target network.
        
        Args:
            input_dim: Input feature dimension
            price_action_dim: Number of price actions
            quantity_action_dim: Number of quantity actions
            tau: Polyak averaging coefficient
            **bdq_kwargs: Additional arguments for BDQ network
        """
        super().__init__()
        
        self.tau = tau
        
        # Target network (copy of main network)
        self.target_network = BranchingDuelingQNetwork(
            input_dim=input_dim,
            price_action_dim=price_action_dim,
            quantity_action_dim=quantity_action_dim,
            **bdq_kwargs
        )
        
        # Initialize target network with same weights as main network
        self.target_network.load_state_dict(self.target_network.state_dict())
        
        logger.info(f"Initialized BDQTargetNetwork with tau={tau}")
    
    def update_target(self, main_network: nn.Module):
        """
        Update target network with soft update.
        
        Args:
            main_network: Main BDQ network to copy from
        """
        for target_param, main_param in zip(self.target_network.parameters(), main_network.parameters()):
            target_param.data.copy_(self.tau * main_param.data + (1 - self.tau) * target_param.data)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through target network."""
        return self.target_network.forward(x)
    
    def get_action(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get greedy actions from target network."""
        return self.target_network.get_action(x)


def create_bdq_network(config: Dict, 
                       input_dim: int,
                       price_action_dim: int,
                       quantity_action_dim: int,
                       use_auxiliary: bool = True) -> nn.Module:
    """
    Factory function to create BDQ network.
    
    Args:
        config: Configuration dictionary
        input_dim: Input feature dimension
        price_action_dim: Number of price actions
        quantity_action_dim: Number of quantity actions
        use_auxiliary: Whether to include auxiliary head
        
    Returns:
        Configured BDQ network
    """
    model_config = config['model']
    
    bdq_kwargs = {
        'shared_hidden_dim': model_config['shared_hidden_dim'],
        'dueling_hidden_dim': model_config['dueling_hidden_dim'],
        'dropout_rate': model_config.get('dropout_rate', 0.1)
    }
    
    if use_auxiliary:
        return BDQWithAuxiliary(
            input_dim=input_dim,
            price_action_dim=price_action_dim,
            quantity_action_dim=quantity_action_dim,
            auxiliary_hidden_dim=model_config['volatility_hidden_dim'],
            auxiliary_output_dim=1,
            **bdq_kwargs
        )
    else:
        return BranchingDuelingQNetwork(
            input_dim=input_dim,
            price_action_dim=price_action_dim,
            quantity_action_dim=quantity_action_dim,
            **bdq_kwargs
        )


if __name__ == "__main__":
    # Example usage
    import yaml
    
    # Load configuration
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Test BDQ network
    input_dim = 128
    price_actions = 21
    quantity_actions = 11
    
    bdq_network = create_bdq_network(config, input_dim, price_actions, quantity_actions, use_auxiliary=True)
    
    # Test forward pass
    batch_size = 32
    x = torch.randn(batch_size, input_dim)
    
    price_q, quantity_q, auxiliary = bdq_network(x)
    print(f"Price Q-values shape: {price_q.shape}")
    print(f"Quantity Q-values shape: {quantity_q.shape}")
    print(f"Auxiliary output shape: {auxiliary.shape}")
    
    # Test action selection
    price_action, quantity_action = bdq_network.get_action(x)
    print(f"Selected actions - Price: {price_action.shape}, Quantity: {quantity_action.shape}")
    
    # Test target network
    target_network = BDQTargetNetwork(input_dim, price_actions, quantity_actions)
    target_price_q, target_quantity_q = target_network(x)
    print(f"Target Q-values - Price: {target_price_q.shape}, Quantity: {target_quantity_q.shape}")
