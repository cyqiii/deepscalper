"""
Prioritized Experience Replay Buffer for DeepScalper.

Implements prioritized experience replay as used in the DeepScalper paper,
with importance sampling correction and TD error prioritization.
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional, Any
import random
import logging
from collections import deque

logger = logging.getLogger(__name__)


class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay Buffer for DeepScalper.
    
    Implements the prioritized experience replay algorithm with:
    - TD error-based prioritization
    - Importance sampling correction
    - Beta annealing for importance sampling
    """
    
    def __init__(self, 
                 capacity: int,
                 alpha: float = 0.6,
                 beta_start: float = 0.4,
                 beta_end: float = 1.0,
                 beta_decay_steps: int = 100000,
                 epsilon: float = 1e-6):
        """
        Initialize prioritized replay buffer.
        
        Args:
            capacity: Maximum number of experiences to store
            alpha: Prioritization strength (0 = uniform, 1 = full prioritization)
            beta_start: Initial importance sampling correction
            beta_end: Final importance sampling correction
            beta_decay_steps: Steps to anneal beta from start to end
            epsilon: Small constant to avoid zero priorities
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.beta_decay_steps = beta_decay_steps
        self.epsilon = epsilon
        
        # Storage for experiences
        self.states = deque(maxlen=capacity)
        self.actions = deque(maxlen=capacity)
        self.rewards = deque(maxlen=capacity)
        self.next_states = deque(maxlen=capacity)
        self.dones = deque(maxlen=capacity)
        
        # Priority storage
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.max_priority = 1.0
        
        # Sampling state
        self.beta = beta_start
        self.step_count = 0
        
        logger.info(f"Initialized prioritized replay buffer: capacity={capacity}, alpha={alpha}")
    
    def add(self, 
            state: np.ndarray,
            action: np.ndarray,
            reward: float,
            next_state: np.ndarray,
            done: bool,
            priority: Optional[float] = None):
        """
        Add experience to the buffer.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode is done
            priority: Priority for this experience (if None, uses max priority)
        """
        # Store experience
        self.states.append(state.copy())
        self.actions.append(action.copy())
        self.rewards.append(reward)
        self.next_states.append(next_state.copy())
        self.dones.append(done)
        
        # Set priority
        if priority is None:
            priority = self.max_priority
        else:
            priority = max(priority, self.epsilon)
        
        # Update priorities array
        idx = len(self.states) - 1
        if idx < self.capacity:
            self.priorities[idx] = priority ** self.alpha
        else:
            # Buffer is full, find oldest experience to replace
            self.priorities[idx % self.capacity] = priority ** self.alpha
        
        # Update max priority
        self.max_priority = max(self.max_priority, priority)
    
    def sample(self, batch_size: int) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
        """
        Sample a batch of experiences with importance sampling correction.
        
        Args:
            batch_size: Number of experiences to sample
            
        Returns:
            Tuple of (batch_data, importance_weights, indices)
        """
        if len(self.states) < batch_size:
            raise ValueError(f"Not enough experiences: {len(self.states)} < {batch_size}")
        
        # Get valid priorities
        valid_size = min(len(self.states), self.capacity)
        valid_priorities = self.priorities[:valid_size]
        
        # Calculate sampling probabilities
        probabilities = valid_priorities / valid_priorities.sum()
        
        # Sample indices
        indices = np.random.choice(
            valid_size, 
            size=batch_size, 
            replace=False, 
            p=probabilities
        )
        
        # Calculate importance sampling weights
        importance_weights = self._calculate_importance_weights(indices, probabilities)
        
        # Create batch
        batch_data = self._create_batch(indices)
        
        # Update beta
        self._update_beta()
        
        return batch_data, importance_weights, indices
    
    def _calculate_importance_weights(self, 
                                    indices: np.ndarray, 
                                    probabilities: np.ndarray) -> np.ndarray:
        """Calculate importance sampling correction weights."""
        # Get probabilities for sampled indices
        sampled_probs = probabilities[indices]
        
        # Calculate weights
        weights = (len(self.states) * sampled_probs) ** (-self.beta)
        
        # Normalize weights
        weights = weights / weights.max()
        
        return weights.astype(np.float32)
    
    def _create_batch(self, indices: np.ndarray) -> Dict[str, np.ndarray]:
        """Create batch from sampled indices."""
        batch_states = np.array([self.states[i] for i in indices])
        batch_actions = np.array([self.actions[i] for i in indices])
        batch_rewards = np.array([self.rewards[i] for i in indices])
        batch_next_states = np.array([self.next_states[i] for i in indices])
        batch_dones = np.array([self.dones[i] for i in indices])
        
        return {
            'states': batch_states,
            'actions': batch_actions,
            'rewards': batch_rewards,
            'next_states': batch_next_states,
            'dones': batch_dones
        }
    
    def _update_beta(self):
        """Update beta for importance sampling correction."""
        self.step_count += 1
        progress = min(self.step_count / self.beta_decay_steps, 1.0)
        self.beta = self.beta_start + (self.beta_end - self.beta_start) * progress
    
    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray):
        """
        Update priorities for sampled experiences.
        
        Args:
            indices: Indices of experiences to update
            priorities: New priorities for these experiences
        """
        for idx, priority in zip(indices, priorities):
            priority = max(priority, self.epsilon)
            self.priorities[idx] = priority ** self.alpha
            self.max_priority = max(self.max_priority, priority)
    
    def __len__(self) -> int:
        """Get current number of experiences in buffer."""
        return len(self.states)
    
    def is_full(self) -> bool:
        """Check if buffer is full."""
        return len(self.states) == self.capacity
    
    def clear(self):
        """Clear all experiences from buffer."""
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.next_states.clear()
        self.dones.clear()
        self.priorities.fill(0.0)
        self.max_priority = 1.0
        self.beta = self.beta_start
        self.step_count = 0


class HindsightReplayBuffer(PrioritizedReplayBuffer):
    """
    Replay buffer with hindsight experience replay for DeepScalper.
    
    Extends prioritized replay with hindsight reward bonuses during training.
    """
    
    def __init__(self, 
                 capacity: int,
                 hindsight_horizons: List[int],
                 hindsight_weights: List[float],
                 **kwargs):
        """
        Initialize hindsight replay buffer.
        
        Args:
            capacity: Maximum number of experiences to store
            hindsight_horizons: List of hindsight horizons in minutes
            hindsight_weights: List of weights for each horizon
            **kwargs: Additional arguments for base class
        """
        super().__init__(capacity, **kwargs)
        self.hindsight_horizons = hindsight_horizons
        self.hindsight_weights = hindsight_weights
        
        # Store additional data for hindsight
        self.future_prices = deque(maxlen=capacity)
        self.future_returns = deque(maxlen=capacity)
        
        logger.info(f"Initialized hindsight replay buffer with horizons: {hindsight_horizons}")
    
    def add(self, 
            state: np.ndarray,
            action: np.ndarray,
            reward: float,
            next_state: np.ndarray,
            done: bool,
            priority: Optional[float] = None,
            future_prices: Optional[np.ndarray] = None,
            future_returns: Optional[np.ndarray] = None):
        """
        Add experience with hindsight data.
        
        Args:
            state: Current state
            action: Action taken
            reward: Base reward
            next_state: Next state
            done: Whether episode is done
            priority: Priority for this experience
            future_prices: Future prices for hindsight calculation
            future_returns: Future returns for hindsight calculation
        """
        # Add to base buffer
        super().add(state, action, reward, next_state, done, priority)
        
        # Store hindsight data
        if future_prices is not None:
            self.future_prices.append(future_prices.copy())
        else:
            self.future_prices.append(np.array([]))
        
        if future_returns is not None:
            self.future_returns.append(future_returns.copy())
        else:
            self.future_returns.append(np.array([]))
    
    def calculate_hindsight_rewards(self, 
                                  indices: np.ndarray,
                                  positions: np.ndarray) -> np.ndarray:
        """
        Calculate hindsight rewards for sampled experiences.
        
        Args:
            indices: Indices of sampled experiences
            positions: Position sizes for these experiences
            
        Returns:
            Array of hindsight rewards
        """
        hindsight_rewards = np.zeros(len(indices))
        
        for i, idx in enumerate(indices):
            if idx < len(self.future_returns):
                future_returns = self.future_returns[idx]
                position = positions[i]
                
                # Calculate hindsight bonus for each horizon
                for horizon, weight in zip(self.hindsight_horizons, self.hindsight_weights):
                    if horizon < len(future_returns):
                        hindsight_bonus = weight * future_returns[horizon] * position
                        hindsight_rewards[i] += hindsight_bonus
        
        return hindsight_rewards
    
    def _create_batch(self, indices: np.ndarray) -> Dict[str, np.ndarray]:
        """Create batch with hindsight data."""
        batch_data = super()._create_batch(indices)
        
        # Add hindsight data
        batch_future_prices = np.array([self.future_prices[i] for i in indices])
        batch_future_returns = np.array([self.future_returns[i] for i in indices])
        
        batch_data['future_prices'] = batch_future_prices
        batch_data['future_returns'] = batch_future_returns
        
        return batch_data


def create_replay_buffer(config: Dict, buffer_type: str = "prioritized") -> PrioritizedReplayBuffer:
    """
    Factory function to create replay buffers.
    
    Args:
        config: Configuration dictionary
        buffer_type: Type of replay buffer ("prioritized", "hindsight")
        
    Returns:
        Configured replay buffer
    """
    training_config = config['training']
    
    if buffer_type == "prioritized":
        return PrioritizedReplayBuffer(
            capacity=training_config['buffer_size'],
            alpha=training_config.get('alpha', 0.6),
            beta_start=training_config.get('beta_start', 0.4),
            beta_end=training_config.get('beta_end', 1.0),
            beta_decay_steps=training_config.get('beta_decay_steps', 100000)
        )
    elif buffer_type == "hindsight":
        return HindsightReplayBuffer(
            capacity=training_config['buffer_size'],
            hindsight_horizons=config['model']['hindsight_horizons'],
            hindsight_weights=config['model']['hindsight_weights'],
            alpha=training_config.get('alpha', 0.6),
            beta_start=training_config.get('beta_start', 0.4),
            beta_end=training_config.get('beta_end', 1.0),
            beta_decay_steps=training_config.get('beta_decay_steps', 100000)
        )
    else:
        raise ValueError(f"Unknown buffer type: {buffer_type}")


if __name__ == "__main__":
    # Example usage
    config = {
        'training': {
            'buffer_size': 10000,
            'alpha': 0.6,
            'beta_start': 0.4,
            'beta_end': 1.0,
            'beta_decay_steps': 100000
        },
        'model': {
            'hindsight_horizons': [30, 60, 90],
            'hindsight_weights': [0.001, 0.005, 0.01]
        }
    }
    
    # Test prioritized replay buffer
    buffer = create_replay_buffer(config, "prioritized")
    
    # Add some experiences
    for i in range(100):
        state = np.random.randn(10)
        action = np.array([5, 3])
        reward = np.random.randn()
        next_state = np.random.randn(10)
        done = i % 10 == 0
        
        buffer.add(state, action, reward, next_state, done)
    
    # Sample batch
    batch_data, weights, indices = buffer.sample(32)
    print(f"Sampled batch shape: {batch_data['states'].shape}")
    print(f"Importance weights shape: {weights.shape}")
    
    # Test hindsight replay buffer
    hindsight_buffer = create_replay_buffer(config, "hindsight")
    
    # Add experiences with hindsight data
    for i in range(100):
        state = np.random.randn(10)
        action = np.array([5, 3])
        reward = np.random.randn()
        next_state = np.random.randn(10)
        done = i % 10 == 0
        future_prices = np.random.randn(180)  # 3 hours of future data
        future_returns = np.random.randn(180)
        
        hindsight_buffer.add(state, action, reward, next_state, done, 
                           future_prices=future_prices, future_returns=future_returns)
    
    # Sample with hindsight
    batch_data, weights, indices = hindsight_buffer.sample(32)
    hindsight_rewards = hindsight_buffer.calculate_hindsight_rewards(indices, np.ones(32))
    print(f"Hindsight rewards shape: {hindsight_rewards.shape}")
