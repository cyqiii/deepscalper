"""
Training pipeline for DeepScalper Treasury futures trading.

Implements the complete training loop with:
- Data loading and preprocessing
- Environment setup
- Model training with hindsight rewards
- Validation and checkpointing
- TensorBoard logging
"""

import os
import sys
import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
import logging
from datetime import datetime, timedelta
import random
from tqdm import tqdm
import matplotlib.pyplot as plt
import time

# Add src to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import load_data
from src.features import FeatureProcessor
from src.env import create_trading_env
from src.models.deepscalper import create_deepscalper_model
from src.models.baselines import create_baseline_model
from src.replay import create_replay_buffer
from src.backtest import run_backtest_comparison, create_backtest_report
from src.metrics import calculate_metrics
from src.data_cache import DataCache

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DeepScalperTrainer:
    """Trainer for DeepScalper model."""
    
    def __init__(self, config: Dict):
        """
        Initialize trainer.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.training_config = config['training']
        self.model_config = config['model']
        self.system_config = config['system']
        
        # Set random seeds
        self._set_random_seeds()
        
        # Initialize components
        self.device = torch.device(self.system_config['device'])
        self.model = None
        self.optimizer = None
        self.replay_buffer = None
        self.env = None
        self.feature_processor = None
        
        # Initialize data cache
        self.data_cache = DataCache()
        
        # Training state
        self.step_count = 0
        self.episode_count = 0
        self.best_validation_score = -np.inf
        self.training_losses = []
        self.validation_scores = []
        
        # Timing
        self.start_time = None
        self.episode_times = []
        self.validation_times = []
        
        # Setup directories
        self._setup_directories()
        
        logger.info("DeepScalper trainer initialized")
    
    def _set_random_seeds(self):
        """Set random seeds for reproducibility."""
        seed = self.system_config['random_seed']
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
    
    def _setup_directories(self):
        """Setup directories for logging and checkpoints."""
        self.log_dir = self.system_config['log_dir']
        self.checkpoint_dir = self.system_config['checkpoint_dir']
        
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
    
    def load_data(self):
        """Load and preprocess data with caching."""
        logger.info("Loading data...")
        start_time = time.time()
        
        # Generate cache key
        cache_key = self.data_cache._get_cache_key(self.config)
        logger.info(f"Cache key: {cache_key}")
        
        # Try to load from cache first
        cached_data = self.data_cache.load_processed_data(cache_key)
        
        if cached_data is not None:
            # Use cached data
            train_df, val_df, test_df, event_df, self.feature_processor = cached_data
            logger.info("✅ Using cached data - skipping preprocessing!")
        else:
            # Load and process data
            logger.info("🔄 Cache miss - processing data from scratch...")
            
            # Load raw data
            train_df, val_df, test_df, event_df = load_data('config.yaml')
            
            # Filter to trading hours (7am to 4pm)
            train_df = self._filter_trading_hours(train_df)
            val_df = self._filter_trading_hours(val_df)
            test_df = self._filter_trading_hours(test_df)
            
            # Process features
            self.feature_processor = FeatureProcessor(self.config)
            
            train_df = self.feature_processor.process_features(train_df, fit_scaler=True)
            val_df = self.feature_processor.process_features(val_df, fit_scaler=False)
            test_df = self.feature_processor.process_features(test_df, fit_scaler=False)
            
            # Cache the processed data
            self.data_cache.save_processed_data(
                cache_key, train_df, val_df, test_df, event_df, self.feature_processor
            )
        
        # Store data
        self.train_data = train_df
        self.val_data = val_df
        self.test_data = test_df
        self.event_data = event_df
        
        load_time = time.time() - start_time
        logger.info(f"Data loaded in {load_time:.2f}s - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    def _filter_trading_hours(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter data to trading hours (7am to 4pm)."""
        if df.empty:
            return df
        
        # Convert timestamp to datetime if it's not already
        if not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Extract hour from timestamp
        df['hour'] = df['timestamp'].dt.hour
        
        # Filter to trading hours (7am to 4pm)
        trading_mask = (df['hour'] >= 7) & (df['hour'] <= 16)
        filtered_df = df[trading_mask].copy()
        
        # Remove the temporary hour column
        filtered_df = filtered_df.drop('hour', axis=1)
        
        original_len = len(df)
        filtered_len = len(filtered_df)
        logger.info(f"Filtered to trading hours: {filtered_len}/{original_len} rows ({filtered_len/original_len*100:.1f}%)")
        
        return filtered_df
    
    def setup_environment(self):
        """Setup trading environment."""
        logger.info("Setting up environment...")
        
        # Create environment
        self.env = create_trading_env(self.train_data, self.config)
        
        # Get feature dimensions
        feature_cols = self.feature_processor.get_feature_names(self.train_data)
        self.market_input_dim = len([col for col in feature_cols if not any(
            event_type in col for event_type in ['fomc', 'treasury', 'economic']
        )])
        self.event_input_dim = len([col for col in feature_cols if any(
            event_type in col for event_type in ['fomc', 'treasury', 'economic']
        )])
        
        logger.info(f"Environment setup - Market dim: {self.market_input_dim}, Event dim: {self.event_input_dim}")
    
    def setup_model(self):
        """Setup DeepScalper model."""
        logger.info("Setting up model...")
        
        # Create model
        self.model = create_deepscalper_model(
            config=self.config,
            market_input_dim=self.market_input_dim,
            event_input_dim=self.event_input_dim,
            private_state_dim=3,
            price_action_dim=self.config['trading']['price_buckets'],
            quantity_action_dim=self.config['trading']['quantity_buckets'],
            use_micro_data=False  # Macro-only mode
        )
        
        # Move to device
        self.model = self.model.to(self.device)
        
        # Setup optimizer with reduced learning rate to prevent explosion
        learning_rate = float(self.training_config['learning_rate']) * 0.1  # Reduce by 10x
        logger.info(f"Learning rate: {learning_rate} (reduced from {self.training_config['learning_rate']})")
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=1e-5  # Add weight decay for regularization
        )
        
        # Setup replay buffer
        self.replay_buffer = create_replay_buffer(self.config, "hindsight")
        
        logger.info("Model setup completed")
    
    def train_episode(self) -> Dict[str, float]:
        """Train one episode."""
        episode_start_time = time.time()
        
        # Reset environment
        obs, info = self.env.reset()
        done = False
        episode_reward = 0.0
        episode_loss = 0.0
        episode_steps = 0
        
        # Store episode data
        states = []
        actions = []
        rewards = []
        next_states = []
        dones = []
        
        while not done:
            # Get action from model
            with torch.no_grad():
                market_features = torch.FloatTensor(obs[:self.market_input_dim]).unsqueeze(0).to(self.device)
                event_features = torch.FloatTensor(obs[self.market_input_dim:self.market_input_dim+self.event_input_dim]).unsqueeze(0).to(self.device) if self.event_input_dim > 0 else None
                
                price_action, quantity_action = self.model.get_action(
                    market_features, event_features, epsilon=self._get_epsilon()
                )
            
            # Take action
            action = np.array([price_action.item(), quantity_action.item()])
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            
            # Store experience
            states.append(obs.copy())
            actions.append(action.copy())
            rewards.append(reward)
            next_states.append(next_obs.copy())
            dones.append(done)
            
            # Update state
            obs = next_obs
            episode_reward += reward
            episode_steps += 1
            
            # Train if buffer has enough samples
            if len(self.replay_buffer) >= int(self.training_config['min_buffer_size']):
                loss = self._train_step()
                episode_loss += loss
        
        # Store episode in replay buffer
        self._store_episode(states, actions, rewards, next_states, dones)
        
        # Record episode timing
        episode_time = time.time() - episode_start_time
        self.episode_times.append(episode_time)
        
        return {
            'episode_reward': episode_reward,
            'episode_loss': episode_loss / max(episode_steps, 1),
            'episode_steps': episode_steps,
            'episode_time': episode_time
        }
    
    def _train_step(self) -> float:
        """Train one step."""
        # Sample batch from replay buffer
        batch_data, importance_weights, indices = self.replay_buffer.sample(
            int(self.training_config['batch_size'])
        )
        
        # Convert to tensors
        states = torch.FloatTensor(batch_data['states']).to(self.device)
        actions = torch.LongTensor(batch_data['actions']).to(self.device)
        rewards = torch.FloatTensor(batch_data['rewards']).to(self.device)
        next_states = torch.FloatTensor(batch_data['next_states']).to(self.device)
        dones = torch.BoolTensor(batch_data['dones']).to(self.device)
        importance_weights = torch.FloatTensor(importance_weights).to(self.device)
        
        # Scale rewards to prevent explosion (clip to reasonable range)
        reward_scale = 1e-6  # Scale down massive rewards
        rewards = torch.clamp(rewards * reward_scale, -1.0, 1.0)
        
        # Calculate hindsight rewards if available
        hindsight_rewards = None
        if 'future_returns' in batch_data and len(batch_data['future_returns']) > 0:
            # Extract positions from private state (last 3 elements are position, cash, time_remaining)
            positions = states[:, -3]  # Position is the first element of private state
            future_returns = torch.FloatTensor(batch_data['future_returns']).to(self.device)
            hindsight_rewards = self.model.calculate_hindsight_rewards(
                batch_data, future_returns, positions
            )
        
        # Prepare batch for loss calculation
        market_features = states[:, :self.market_input_dim]
        event_features = states[:, self.market_input_dim:self.market_input_dim+self.event_input_dim] if self.event_input_dim > 0 else None
        
        batch = {
            'market_features': market_features,
            'event_features': event_features,
            'price_actions': actions[:, 0],
            'quantity_actions': actions[:, 1],
            'rewards': rewards,
            'dones': dones
        }
        
        # Get target embeddings by processing next states through the model
        with torch.no_grad():
            next_market_features = next_states[:, :self.market_input_dim]
            next_event_features = next_states[:, self.market_input_dim:self.market_input_dim+self.event_input_dim] if self.event_input_dim > 0 else None
            
            target_outputs = self.model.forward(next_market_features, next_event_features)
            target_combined_embedding = target_outputs['combined_embedding']
        
        target_batch = {
            'combined_embedding': target_combined_embedding
        }
        
        # Calculate loss
        losses = self.model.calculate_loss(batch, target_batch, hindsight_rewards)
        
        # Debug: Log loss components
        if self.step_count % 100 == 0:  # Log every 100 steps
            logger.info(f"Step {self.step_count} - Loss components:")
            logger.info(f"  Total loss: {losses['total_loss'].item():.6f}")
            logger.info(f"  Q loss: {losses['q_loss'].item():.6f}")
            logger.info(f"  Price loss: {losses['price_loss'].item():.6f}")
            logger.info(f"  Quantity loss: {losses['quantity_loss'].item():.6f}")
            logger.info(f"  Volatility loss: {losses['volatility_loss'].item():.6f}")
            logger.info(f"  Batch size: {len(batch['rewards'])}")
            logger.info(f"  Replay buffer size: {len(self.replay_buffer)}")
        
        # Apply importance sampling weights
        total_loss = losses['total_loss']
        weighted_loss = (total_loss * importance_weights).mean()
        
        # Check for NaN or infinite values
        if torch.isnan(weighted_loss) or torch.isinf(weighted_loss):
            logger.warning(f"Invalid loss detected: {weighted_loss.item()}")
            return 0.0
        
        # Check for extremely large losses (explosion)
        if weighted_loss.item() > 1e6:
            logger.warning(f"Extremely large loss detected: {weighted_loss.item():.2e}, skipping step")
            return 0.0
        
        # Backward pass
        self.optimizer.zero_grad()
        weighted_loss.backward()
        
        # Gradient clipping to prevent explosion
        max_grad_norm = 1.0  # Clip gradients to norm of 1.0
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
        
        # Check gradients after clipping
        total_grad_norm = 0.0
        for param in self.model.parameters():
            if param.grad is not None:
                total_grad_norm += param.grad.data.norm(2).item() ** 2
        total_grad_norm = total_grad_norm ** 0.5
        
        if self.step_count % 100 == 0:
            logger.info(f"  Gradient norm (after clipping): {total_grad_norm:.6f}")
        
        self.optimizer.step()
        
        # Update target network
        if self.step_count % int(self.training_config['target_update_freq']) == 0:
            self.model.update_target_network()
        
        # Update priorities
        with torch.no_grad():
            td_errors = losses['price_errors'] + losses['quantity_errors']
            priorities = td_errors.cpu().numpy() + 1e-6
            self.replay_buffer.update_priorities(indices, priorities)
        
        self.step_count += 1
        return weighted_loss.item()
    
    def _get_epsilon(self) -> float:
        """Get current epsilon for exploration."""
        epsilon_start = float(self.training_config['epsilon_start'])
        epsilon_end = float(self.training_config['epsilon_end'])
        epsilon_decay = float(self.training_config['epsilon_decay'])
        
        epsilon = epsilon_start * (epsilon_decay ** self.step_count)
        return max(epsilon, epsilon_end)
    
    def _store_episode(self, states: List, actions: List, rewards: List, next_states: List, dones: List):
        """Store episode in replay buffer."""
        for i in range(len(states)):
            self.replay_buffer.add(
                state=states[i],
                action=actions[i],
                reward=rewards[i],
                next_state=next_states[i],
                done=dones[i]
            )
    
    def validate(self) -> float:
        """Validate model on validation set."""
        logger.info("Validating model...")
        val_start_time = time.time()
        
        # Create validation environment
        val_env = create_trading_env(self.val_data, self.config)
        
        # Run validation episodes
        val_returns = []
        for episode in range(int(self.training_config['eval_episodes'])):
            obs, info = val_env.reset()
            done = False
            episode_return = 0.0
            
            while not done:
                with torch.no_grad():
                    market_features = torch.FloatTensor(obs[:self.market_input_dim]).unsqueeze(0).to(self.device)
                    event_features = torch.FloatTensor(obs[self.market_input_dim:self.market_input_dim+self.event_input_dim]).unsqueeze(0).to(self.device) if self.event_input_dim > 0 else None
                    
                    price_action, quantity_action = self.model.get_action(
                        market_features, event_features, epsilon=0.0  # No exploration during validation
                    )
                
                action = np.array([price_action.item(), quantity_action.item()])
                obs, reward, terminated, truncated, info = val_env.step(action)
                done = terminated or truncated
                episode_return += reward
            
            val_returns.append(episode_return)
        
        # Calculate validation score (Sharpe ratio)
        val_score = np.mean(val_returns) / (np.std(val_returns) + 1e-8)
        
        # Record validation timing
        val_time = time.time() - val_start_time
        self.validation_times.append(val_time)
        
        logger.info(f"Validation score: {val_score:.4f} (took {val_time:.2f}s)")
        return val_score
    
    def save_checkpoint(self, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'step_count': self.step_count,
            'episode_count': self.episode_count,
            'best_validation_score': self.best_validation_score,
            'config': self.config
        }
        
        # Save checkpoint
        checkpoint_path = os.path.join(self.checkpoint_dir, f'checkpoint_{self.step_count}.pt')
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'best_model.pt')
            torch.save(checkpoint, best_path)
            logger.info(f"Best model saved to {best_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.step_count = checkpoint['step_count']
        self.episode_count = checkpoint['episode_count']
        self.best_validation_score = checkpoint['best_validation_score']
        
        logger.info(f"Checkpoint loaded from {checkpoint_path}")
    
    def train(self):
        """Main training loop."""
        logger.info("Starting training...")
        self.start_time = time.time()
        
        # Load data
        self.load_data()
        
        # Setup environment
        self.setup_environment()
        
        # Setup model
        self.setup_model()
        
        # Training loop
        total_episodes = int(self.training_config['num_epochs'])
        logger.info(f"Training for {total_episodes} episodes...")
        
        for episode in range(total_episodes):
            episode_start = time.time()
            
            # Train episode
            episode_metrics = self.train_episode()
            self.episode_count += 1
            
            # Calculate timing statistics
            episode_time = episode_metrics.get('episode_time', 0)
            avg_episode_time = np.mean(self.episode_times) if self.episode_times else 0
            total_time = time.time() - self.start_time
            eta = avg_episode_time * (total_episodes - episode - 1)
            
            # Log training metrics with timing
            logger.info(f"Episode {episode+1}/{total_episodes}: "
                       f"Reward={episode_metrics['episode_reward']:.4f}, "
                       f"Loss={episode_metrics['episode_loss']:.4f}, "
                       f"Time={episode_time:.2f}s, "
                       f"ETA={eta/60:.1f}min")
            
            # Validation
            if episode % int(self.training_config['eval_freq']) == 0:
                val_score = self.validate()
                self.validation_scores.append(val_score)
                
                # Save checkpoint if best
                is_best = val_score > self.best_validation_score
                if is_best:
                    self.best_validation_score = val_score
                
                self.save_checkpoint(is_best)
            
            # Save checkpoint
            if episode % int(self.training_config['save_freq']) == 0:
                self.save_checkpoint()
        
        # Final timing summary
        total_time = time.time() - self.start_time
        avg_episode_time = np.mean(self.episode_times) if self.episode_times else 0
        avg_validation_time = np.mean(self.validation_times) if self.validation_times else 0
        
        logger.info("="*60)
        logger.info("TRAINING COMPLETED!")
        logger.info("="*60)
        logger.info(f"Total training time: {total_time/60:.1f} minutes")
        logger.info(f"Average episode time: {avg_episode_time:.2f} seconds")
        logger.info(f"Average validation time: {avg_validation_time:.2f} seconds")
        logger.info(f"Total episodes: {self.episode_count}")
        logger.info(f"Best validation score: {self.best_validation_score:.4f}")
        logger.info("="*60)


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train DeepScalper model')
    parser.add_argument('--config', type=str, default='config.yaml', help='Configuration file')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create trainer
    trainer = DeepScalperTrainer(config)
    
    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Start training
    trainer.train()


if __name__ == "__main__":
    main()
