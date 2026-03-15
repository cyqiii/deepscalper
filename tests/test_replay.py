"""
Tests for replay buffer.
"""

import pytest
import numpy as np
import torch
from src.replay import PrioritizedReplayBuffer, HindsightReplayBuffer, create_replay_buffer


class TestPrioritizedReplayBuffer:
    """Test cases for PrioritizedReplayBuffer."""
    
    @pytest.fixture
    def buffer(self):
        """Create replay buffer."""
        return PrioritizedReplayBuffer(
            capacity=1000,
            alpha=0.6,
            beta_start=0.4,
            beta_end=1.0,
            beta_decay_steps=10000
        )
    
    def test_initialization(self, buffer):
        """Test buffer initialization."""
        assert buffer.capacity == 1000
        assert buffer.alpha == 0.6
        assert buffer.beta_start == 0.4
        assert buffer.beta_end == 1.0
        assert buffer.beta_decay_steps == 10000
        assert buffer.epsilon == 1e-6
        assert len(buffer) == 0
        assert not buffer.is_full()
    
    def test_add_experience(self, buffer):
        """Test adding experience."""
        state = np.random.randn(10)
        action = np.array([5, 3])
        reward = 0.1
        next_state = np.random.randn(10)
        done = False
        
        buffer.add(state, action, reward, next_state, done)
        
        assert len(buffer) == 1
        assert buffer.states[0] is not None
        assert buffer.actions[0] is not None
        assert buffer.rewards[0] == reward
        assert buffer.next_states[0] is not None
        assert buffer.dones[0] == done
    
    def test_add_experience_with_priority(self, buffer):
        """Test adding experience with custom priority."""
        state = np.random.randn(10)
        action = np.array([5, 3])
        reward = 0.1
        next_state = np.random.randn(10)
        done = False
        priority = 0.5
        
        buffer.add(state, action, reward, next_state, done, priority)
        
        assert len(buffer) == 1
        assert buffer.priorities[0] == pytest.approx(priority ** buffer.alpha)
    
    def test_sample_batch(self, buffer):
        """Test sampling batch."""
        # Add some experiences
        for i in range(50):
            state = np.random.randn(10)
            action = np.array([i % 21, i % 11])
            reward = np.random.randn()
            next_state = np.random.randn(10)
            done = i % 10 == 0
            
            buffer.add(state, action, reward, next_state, done)
        
        # Sample batch
        batch_data, importance_weights, indices = buffer.sample(32)
        
        assert len(batch_data['states']) == 32
        assert len(batch_data['actions']) == 32
        assert len(batch_data['rewards']) == 32
        assert len(batch_data['next_states']) == 32
        assert len(batch_data['dones']) == 32
        assert len(importance_weights) == 32
        assert len(indices) == 32
        assert all(0 <= idx < len(buffer) for idx in indices)
    
    def test_sample_batch_insufficient_data(self, buffer):
        """Test sampling batch with insufficient data."""
        # Add only 10 experiences
        for i in range(10):
            state = np.random.randn(10)
            action = np.array([i % 21, i % 11])
            reward = np.random.randn()
            next_state = np.random.randn(10)
            done = i % 10 == 0
            
            buffer.add(state, action, reward, next_state, done)
        
        # Try to sample more than available
        with pytest.raises(ValueError):
            buffer.sample(32)
    
    def test_update_priorities(self, buffer):
        """Test updating priorities."""
        # Add some experiences
        for i in range(10):
            state = np.random.randn(10)
            action = np.array([i % 21, i % 11])
            reward = np.random.randn()
            next_state = np.random.randn(10)
            done = i % 10 == 0
            
            buffer.add(state, action, reward, next_state, done)
        
        # Update priorities
        indices = np.array([0, 1, 2])
        new_priorities = np.array([0.8, 0.9, 0.7])
        
        buffer.update_priorities(indices, new_priorities)
        
        assert buffer.priorities[0] == pytest.approx(0.8 ** buffer.alpha)
        assert buffer.priorities[1] == pytest.approx(0.9 ** buffer.alpha)
        assert buffer.priorities[2] == pytest.approx(0.7 ** buffer.alpha)
    
    def test_beta_update(self, buffer):
        """Test beta update."""
        initial_beta = buffer.beta
        
        # Simulate some steps
        for _ in range(1000):
            buffer._update_beta()
        
        assert buffer.beta > initial_beta
        assert buffer.beta <= buffer.beta_end
    
    def test_clear_buffer(self, buffer):
        """Test clearing buffer."""
        # Add some experiences
        for i in range(10):
            state = np.random.randn(10)
            action = np.array([i % 21, i % 11])
            reward = np.random.randn()
            next_state = np.random.randn(10)
            done = i % 10 == 0
            
            buffer.add(state, action, reward, next_state, done)
        
        assert len(buffer) == 10
        
        # Clear buffer
        buffer.clear()
        
        assert len(buffer) == 0
        assert buffer.beta == buffer.beta_start
        assert buffer.step_count == 0
    
    def test_capacity_overflow(self, buffer):
        """Test capacity overflow."""
        # Add more experiences than capacity
        for i in range(1200):
            state = np.random.randn(10)
            action = np.array([i % 21, i % 11])
            reward = np.random.randn()
            next_state = np.random.randn(10)
            done = i % 10 == 0
            
            buffer.add(state, action, reward, next_state, done)
        
        assert len(buffer) == buffer.capacity
        assert buffer.is_full()


class TestHindsightReplayBuffer:
    """Test cases for HindsightReplayBuffer."""
    
    @pytest.fixture
    def hindsight_buffer(self):
        """Create hindsight replay buffer."""
        return HindsightReplayBuffer(
            capacity=1000,
            hindsight_horizons=[30, 60, 90],
            hindsight_weights=[0.001, 0.005, 0.01],
            alpha=0.6,
            beta_start=0.4,
            beta_end=1.0,
            beta_decay_steps=10000
        )
    
    def test_initialization(self, hindsight_buffer):
        """Test hindsight buffer initialization."""
        assert hindsight_buffer.capacity == 1000
        assert hindsight_buffer.hindsight_horizons == [30, 60, 90]
        assert hindsight_buffer.hindsight_weights == [0.001, 0.005, 0.01]
        assert len(hindsight_buffer) == 0
    
    def test_add_experience_with_hindsight(self, hindsight_buffer):
        """Test adding experience with hindsight data."""
        state = np.random.randn(10)
        action = np.array([5, 3])
        reward = 0.1
        next_state = np.random.randn(10)
        done = False
        future_prices = np.random.randn(180)
        future_returns = np.random.randn(180)
        
        hindsight_buffer.add(
            state, action, reward, next_state, done,
            future_prices=future_prices, future_returns=future_returns
        )
        
        assert len(hindsight_buffer) == 1
        assert len(hindsight_buffer.future_prices) == 1
        assert len(hindsight_buffer.future_returns) == 1
        assert len(hindsight_buffer.future_prices[0]) == 180
        assert len(hindsight_buffer.future_returns[0]) == 180
    
    def test_calculate_hindsight_rewards(self, hindsight_buffer):
        """Test calculating hindsight rewards."""
        # Add experience with hindsight data
        state = np.random.randn(10)
        action = np.array([5, 3])
        reward = 0.1
        next_state = np.random.randn(10)
        done = False
        future_prices = np.random.randn(180)
        future_returns = np.random.randn(180)
        
        hindsight_buffer.add(
            state, action, reward, next_state, done,
            future_prices=future_prices, future_returns=future_returns
        )
        
        # Calculate hindsight rewards
        indices = np.array([0])
        positions = np.array([10.0])
        
        hindsight_rewards = hindsight_buffer.calculate_hindsight_rewards(indices, positions)
        
        assert len(hindsight_rewards) == 1
        assert isinstance(hindsight_rewards[0], (int, float))
    
    def test_create_batch_with_hindsight(self, hindsight_buffer):
        """Test creating batch with hindsight data."""
        # Add some experiences
        for i in range(10):
            state = np.random.randn(10)
            action = np.array([i % 21, i % 11])
            reward = np.random.randn()
            next_state = np.random.randn(10)
            done = i % 10 == 0
            future_prices = np.random.randn(180)
            future_returns = np.random.randn(180)
            
            hindsight_buffer.add(
                state, action, reward, next_state, done,
                future_prices=future_prices, future_returns=future_returns
            )
        
        # Sample batch
        batch_data, importance_weights, indices = hindsight_buffer.sample(5)
        
        assert 'future_prices' in batch_data
        assert 'future_returns' in batch_data
        assert len(batch_data['future_prices']) == 5
        assert len(batch_data['future_returns']) == 5
        assert all(len(fp) == 180 for fp in batch_data['future_prices'])
        assert all(len(fr) == 180 for fr in batch_data['future_returns'])


class TestReplayBufferFactory:
    """Test cases for replay buffer factory function."""
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return {
            'training': {
                'buffer_size': 1000,
                'alpha': 0.6,
                'beta_start': 0.4,
                'beta_end': 1.0,
                'beta_decay_steps': 10000
            },
            'model': {
                'hindsight_horizons': [30, 60, 90],
                'hindsight_weights': [0.001, 0.005, 0.01]
            }
        }
    
    def test_create_prioritized_buffer(self, config):
        """Test creating prioritized replay buffer."""
        buffer = create_replay_buffer(config, "prioritized")
        
        assert isinstance(buffer, PrioritizedReplayBuffer)
        assert buffer.capacity == 1000
        assert buffer.alpha == 0.6
        assert buffer.beta_start == 0.4
        assert buffer.beta_end == 1.0
        assert buffer.beta_decay_steps == 10000
    
    def test_create_hindsight_buffer(self, config):
        """Test creating hindsight replay buffer."""
        buffer = create_replay_buffer(config, "hindsight")
        
        assert isinstance(buffer, HindsightReplayBuffer)
        assert buffer.capacity == 1000
        assert buffer.hindsight_horizons == [30, 60, 90]
        assert buffer.hindsight_weights == [0.001, 0.005, 0.01]
    
    def test_create_unknown_buffer(self, config):
        """Test creating unknown buffer type raises error."""
        with pytest.raises(ValueError):
            create_replay_buffer(config, "unknown")


if __name__ == "__main__":
    pytest.main([__file__])
