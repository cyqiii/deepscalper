"""
Simple evaluation script for DeepScalper model.
"""

import os
import sys
import yaml
import torch
import numpy as np
import pandas as pd
from datetime import datetime

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data import load_data
from src.features import FeatureProcessor
from src.env import create_trading_env
from src.models.deepscalper import create_deepscalper_model

def main():
    """Simple evaluation of the trained model."""
    print("🚀 DeepScalper Model Evaluation")
    print("=" * 50)
    
    # Load configuration
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    print("📊 Loading data...")
    # Load data
    train_df, val_df, test_df, event_df = load_data('config.yaml')
    
    # Process features
    feature_processor = FeatureProcessor(config)
    test_df = feature_processor.process_features(test_df, fit_scaler=False)
    
    # Calculate feature dimensions
    feature_cols = feature_processor.get_feature_names(test_df)
    market_input_dim = len([col for col in feature_cols if not any(
        event_type in col for event_type in ['fomc', 'treasury', 'economic']
    )])
    event_input_dim = len([col for col in feature_cols if any(
        event_type in col for event_type in ['fomc', 'treasury', 'economic']
    )])
    
    print(f"✅ Data loaded - Test: {len(test_df)} rows")
    print(f"✅ Feature dimensions - Market: {market_input_dim}, Event: {event_input_dim}")
    
    # Load model
    print("🤖 Loading trained model...")
    device = torch.device('cpu')  # Use CPU for evaluation
    
    try:
        checkpoint = torch.load('checkpoints/best_model.pt', map_location=device, weights_only=False)
        print("✅ Checkpoint loaded successfully")
        
        # Create model
        model = create_deepscalper_model(
            config=checkpoint['config'],
            market_input_dim=market_input_dim,
            event_input_dim=event_input_dim,
            private_state_dim=3,
            price_action_dim=checkpoint['config']['trading']['price_buckets'],
            quantity_action_dim=checkpoint['config']['trading']['quantity_buckets'],
            use_micro_data=False
        )
        
        # Load state dict
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        model.eval()
        print("✅ Model loaded and set to evaluation mode")
        
        # Show training info
        print(f"📊 Training info:")
        print(f"   - Episodes trained: {checkpoint.get('episode_count', 'Unknown')}")
        print(f"   - Steps completed: {checkpoint.get('step_count', 'Unknown')}")
        print(f"   - Best validation score: {checkpoint.get('best_validation_score', 'Unknown')}")
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # Create test environment
    print("🎯 Creating test environment...")
    test_env = create_trading_env(test_df, config)
    
    # Run evaluation episodes
    print("🏃 Running evaluation episodes...")
    num_episodes = 5  # Run 5 test episodes
    episode_returns = []
    
    for episode in range(num_episodes):
        obs, info = test_env.reset()
        done = False
        episode_return = 0.0
        step_count = 0
        
        while not done and step_count < 1000:  # Limit steps per episode
            with torch.no_grad():
                # Prepare features
                market_features = torch.FloatTensor(obs[:market_input_dim]).unsqueeze(0).to(device)
                event_features = torch.FloatTensor(obs[market_input_dim:market_input_dim+event_input_dim]).unsqueeze(0).to(device) if event_input_dim > 0 else None
                
                # Get action from model
                price_action, quantity_action = model.get_action(
                    market_features, event_features, epsilon=0.0  # No exploration
                )
            
            # Take action
            action = np.array([price_action.item(), quantity_action.item()])
            obs, reward, terminated, truncated, info = test_env.step(action)
            done = terminated or truncated
            
            episode_return += reward
            step_count += 1
        
        episode_returns.append(episode_return)
        print(f"   Episode {episode+1}: Return = {episode_return:.4f}")
    
    # Calculate performance metrics
    mean_return = np.mean(episode_returns)
    std_return = np.std(episode_returns)
    sharpe_ratio = mean_return / (std_return + 1e-8)
    
    print("\n📈 Performance Results:")
    print("=" * 30)
    print(f"Mean Return: {mean_return:.4f}")
    print(f"Std Return: {std_return:.4f}")
    print(f"Sharpe Ratio: {sharpe_ratio:.4f}")
    print(f"Episodes: {num_episodes}")
    
    # Performance assessment
    print("\n🎯 Performance Assessment:")
    if sharpe_ratio > 1.0:
        print("✅ Excellent! Sharpe ratio > 1.0")
    elif sharpe_ratio > 0.5:
        print("✅ Good! Sharpe ratio > 0.5")
    elif sharpe_ratio > 0.0:
        print("⚠️  Positive but low Sharpe ratio")
    else:
        print("❌ Negative Sharpe ratio - needs improvement")
    
    print("\n🎉 Evaluation completed!")

if __name__ == "__main__":
    main()
