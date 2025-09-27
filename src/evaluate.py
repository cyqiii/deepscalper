"""
Evaluation pipeline for DeepScalper Treasury futures trading.

Implements comprehensive evaluation with:
- Model loading and testing
- Baseline comparisons
- Performance metrics calculation
- Visualization and reporting
"""

import os
import sys
import argparse
import yaml
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Any
import logging
from datetime import datetime
import json

# Add src to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import load_data
from src.features import FeatureProcessor
from src.env import create_trading_env
from src.models.deepscalper import create_deepscalper_model
from src.models.baselines import create_baseline_model
from src.backtest import run_backtest_comparison, create_backtest_report
from src.metrics import calculate_metrics, create_performance_report

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DeepScalperEvaluator:
    """Evaluator for DeepScalper model."""
    
    def __init__(self, config: Dict):
        """
        Initialize evaluator.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.evaluation_config = config['evaluation']
        self.system_config = config['system']
        
        # Setup device
        self.device = torch.device(self.system_config['device'])
        
        # Initialize components
        self.model = None
        self.feature_processor = None
        self.baseline_models = {}
        
        # Feature dimensions (will be set during data loading)
        self.market_input_dim = None
        self.event_input_dim = None
        
        # Evaluation results
        self.results = {}
        
        logger.info("DeepScalper evaluator initialized")
    
    def load_data(self):
        """Load and preprocess data."""
        logger.info("Loading data...")
        
        # Load data
        train_df, val_df, test_df, event_df = load_data('config.yaml')
        
        # Process features
        self.feature_processor = FeatureProcessor(self.config)
        
        train_df = self.feature_processor.process_features(train_df, fit_scaler=True)
        val_df = self.feature_processor.process_features(val_df, fit_scaler=False)
        test_df = self.feature_processor.process_features(test_df, fit_scaler=False)
        
        # Store data
        self.train_data = train_df
        self.val_data = val_df
        self.test_data = test_df
        self.event_data = event_df
        
        # Calculate feature dimensions
        feature_cols = self.feature_processor.get_feature_names(train_df)
        self.market_input_dim = len([col for col in feature_cols if not any(
            event_type in col for event_type in ['fomc', 'treasury', 'economic']
        )])
        self.event_input_dim = len([col for col in feature_cols if any(
            event_type in col for event_type in ['fomc', 'treasury', 'economic']
        )])
        
        logger.info(f"Data loaded - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        logger.info(f"Feature dimensions - Market: {self.market_input_dim}, Event: {self.event_input_dim}")
    
    def load_model(self, checkpoint_path: str):
        """Load trained model."""
        logger.info(f"Loading model from {checkpoint_path}")
        
        # Load checkpoint (disable weights_only for compatibility)
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        # Get model configuration
        config = checkpoint['config']
        
        # Get feature dimensions
        feature_cols = self.feature_processor.get_feature_names(self.train_data)
        market_input_dim = len([col for col in feature_cols if not any(
            event_type in col for event_type in ['fomc', 'treasury', 'economic']
        )])
        event_input_dim = len([col for col in feature_cols if any(
            event_type in col for event_type in ['fomc', 'treasury', 'economic']
        )])
        
        # Create model
        self.model = create_deepscalper_model(
            config=config,
            market_input_dim=market_input_dim,
            event_input_dim=event_input_dim,
            private_state_dim=3,
            price_action_dim=config['trading']['price_buckets'],
            quantity_action_dim=config['trading']['quantity_buckets'],
            use_micro_data=False
        )
        
        # Load state dict
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        logger.info("Model loaded successfully")
    
    def setup_baseline_models(self):
        """Setup baseline models for comparison."""
        logger.info("Setting up baseline models...")
        
        # Get feature dimensions
        feature_cols = self.feature_processor.get_feature_names(self.train_data)
        market_input_dim = len([col for col in feature_cols if not any(
            event_type in col for event_type in ['fomc', 'treasury', 'economic']
        )])
        
        # Traditional baselines
        self.baseline_models['Mean Reversion'] = create_baseline_model(self.config, "mean_reversion")
        self.baseline_models['Time Series Momentum'] = create_baseline_model(self.config, "time_series_momentum")
        self.baseline_models['Buy & Hold'] = create_baseline_model(self.config, "buy_and_hold")
        
        # ML baselines
        self.baseline_models['MLP'] = create_baseline_model(self.config, "mlp")
        self.baseline_models['GRU'] = create_baseline_model(self.config, "gru")
        self.baseline_models['LightGBM'] = create_baseline_model(self.config, "lightgbm")
        
        # RL baseline
        self.baseline_models['DQN'] = create_baseline_model(
            self.config, "dqn", 
            input_dim=market_input_dim, 
            action_dim=21
        )
        
        logger.info(f"Setup {len(self.baseline_models)} baseline models")
    
    def train_baseline_models(self):
        """Train baseline models."""
        logger.info("Training baseline models...")
        
        for model_name, model in self.baseline_models.items():
            logger.info(f"Training {model_name}...")
            
            try:
                if hasattr(model, 'train'):
                    model.train(self.train_data)
                logger.info(f"{model_name} trained successfully")
            except Exception as e:
                logger.error(f"Error training {model_name}: {e}")
    
    def evaluate_model(self, model: Any, data: pd.DataFrame, model_name: str) -> Dict[str, Any]:
        """Evaluate a single model."""
        logger.info(f"Evaluating {model_name}...")
        
        # Create environment
        env = create_trading_env(data, self.config)
        
        # Run evaluation episodes
        episode_returns = []
        episode_volumes = []
        episode_trades = []
        
        for episode in range(self.evaluation_config['num_seeds']):
            obs, info = env.reset()
            done = False
            episode_return = 0.0
            episode_volume = 0.0
            episode_trade_count = 0
            
            while not done:
                if hasattr(model, 'get_action'):
                    # RL model
                    with torch.no_grad():
                        market_features = torch.FloatTensor(obs[:self.market_input_dim]).unsqueeze(0).to(self.device)
                        event_features = torch.FloatTensor(obs[self.market_input_dim:self.market_input_dim+self.event_input_dim]).unsqueeze(0).to(self.device) if self.event_input_dim > 0 else None
                        
                        price_action, quantity_action = model.get_action(
                            market_features, event_features, epsilon=0.0
                        )
                    
                    action = np.array([price_action.item(), quantity_action.item()])
                else:
                    # Baseline model
                    action = self._get_baseline_action(model, data, len(episode_returns))
                
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                episode_return += reward
                episode_volume += info.get('episode_volume', 0)
                if info.get('executed', False):
                    episode_trade_count += 1
            
            episode_returns.append(episode_return)
            episode_volumes.append(episode_volume)
            episode_trades.append(episode_trade_count)
        
        # Calculate metrics
        metrics = {
            'mean_return': np.mean(episode_returns),
            'std_return': np.std(episode_returns),
            'sharpe_ratio': np.mean(episode_returns) / (np.std(episode_returns) + 1e-8),
            'mean_volume': np.mean(episode_volumes),
            'mean_trades': np.mean(episode_trades),
            'episode_returns': episode_returns
        }
        
        return metrics
    
    def _get_baseline_action(self, model: Any, data: pd.DataFrame, episode: int) -> np.ndarray:
        """Get action from baseline model."""
        # Simplified baseline action
        if hasattr(model, 'get_positions'):
            positions = model.get_positions(data)
            target_position = positions[-1] if len(positions) > 0 else 0.0
        else:
            target_position = 0.0
        
        # Convert to action format
        if target_position > 0:
            action = np.array([10, 5])  # Buy
        elif target_position < 0:
            action = np.array([10, 5])  # Sell
        else:
            action = np.array([10, 0])  # Hold
        
        return action
    
    def run_evaluation(self):
        """Run comprehensive evaluation."""
        logger.info("Starting evaluation...")
        
        # Load data
        self.load_data()
        
        # Load model
        if hasattr(self, 'checkpoint_path'):
            self.load_model(self.checkpoint_path)
        
        # Setup baselines
        self.setup_baseline_models()
        self.train_baseline_models()
        
        # Evaluate all models
        all_models = {'DeepScalper': self.model}
        all_models.update(self.baseline_models)
        
        results = {}
        for model_name, model in all_models.items():
            if model is not None:
                try:
                    metrics = self.evaluate_model(model, self.test_data, model_name)
                    results[model_name] = metrics
                    logger.info(f"{model_name} - Sharpe: {metrics['sharpe_ratio']:.3f}, "
                               f"Return: {metrics['mean_return']:.4f}")
                except Exception as e:
                    logger.error(f"Error evaluating {model_name}: {e}")
                    results[model_name] = None
        
        self.results = results
        return results
    
    def create_comparison_report(self) -> pd.DataFrame:
        """Create comparison report."""
        if not self.results:
            raise ValueError("No evaluation results available")
        
        report_data = []
        for model_name, metrics in self.results.items():
            if metrics is None:
                continue
            
            report_data.append({
                'Model': model_name,
                'Mean Return': f"{metrics['mean_return']:.4f}",
                'Std Return': f"{metrics['std_return']:.4f}",
                'Sharpe Ratio': f"{metrics['sharpe_ratio']:.3f}",
                'Mean Volume': f"{metrics['mean_volume']:.2f}",
                'Mean Trades': f"{metrics['mean_trades']:.1f}"
            })
        
        return pd.DataFrame(report_data)
    
    def plot_performance_comparison(self, save_path: str = None):
        """Plot performance comparison."""
        if not self.results:
            raise ValueError("No evaluation results available")
        
        # Prepare data for plotting
        model_names = []
        sharpe_ratios = []
        mean_returns = []
        
        for model_name, metrics in self.results.items():
            if metrics is not None:
                model_names.append(model_name)
                sharpe_ratios.append(metrics['sharpe_ratio'])
                mean_returns.append(metrics['mean_return'])
        
        # Create plots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Sharpe ratio comparison
        ax1.bar(model_names, sharpe_ratios)
        ax1.set_title('Sharpe Ratio Comparison')
        ax1.set_ylabel('Sharpe Ratio')
        ax1.tick_params(axis='x', rotation=45)
        
        # Mean return comparison
        ax2.bar(model_names, mean_returns)
        ax2.set_title('Mean Return Comparison')
        ax2.set_ylabel('Mean Return')
        ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Performance comparison plot saved to {save_path}")
        
        plt.show()
    
    def plot_equity_curves(self, save_path: str = None):
        """Plot equity curves for all models."""
        if not self.results:
            raise ValueError("No evaluation results available")
        
        plt.figure(figsize=(12, 8))
        
        for model_name, metrics in self.results.items():
            if metrics is not None and 'episode_returns' in metrics:
                # Calculate cumulative returns
                episode_returns = metrics['episode_returns']
                cumulative_returns = np.cumsum(episode_returns)
                
                plt.plot(cumulative_returns, label=model_name, alpha=0.7)
        
        plt.title('Equity Curves Comparison')
        plt.xlabel('Episode')
        plt.ylabel('Cumulative Return')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Equity curves plot saved to {save_path}")
        
        plt.show()
    
    def save_results(self, output_path: str):
        """Save evaluation results."""
        # Create results summary
        summary = {
            'evaluation_date': datetime.now().isoformat(),
            'config': self.config,
            'results': {}
        }
        
        for model_name, metrics in self.results.items():
            if metrics is not None:
                summary['results'][model_name] = {
                    'mean_return': float(metrics['mean_return']),
                    'std_return': float(metrics['std_return']),
                    'sharpe_ratio': float(metrics['sharpe_ratio']),
                    'mean_volume': float(metrics['mean_volume']),
                    'mean_trades': float(metrics['mean_trades'])
                }
        
        # Save to JSON
        with open(output_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"Results saved to {output_path}")
    
    def run_ablation_study(self):
        """Run ablation study on DeepScalper components."""
        logger.info("Running ablation study...")
        
        if self.model is None:
            raise ValueError("DeepScalper model not loaded")
        
        # Test different configurations
        ablation_results = {}
        
        # Original model
        ablation_results['Full Model'] = self.evaluate_model(self.model, self.test_data, 'Full Model')
        
        # TODO: Implement ablation variants
        # - No hindsight rewards
        # - No auxiliary head
        # - No event features
        # - Different network architectures
        
        return ablation_results


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description='Evaluate DeepScalper model')
    parser.add_argument('--config', type=str, default='config.yaml', help='Configuration file')
    parser.add_argument('--checkpoint', type=str, required=True, help='Model checkpoint path')
    parser.add_argument('--output', type=str, default='evaluation_results.json', help='Output file')
    parser.add_argument('--plot', action='store_true', help='Generate plots')
    
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create evaluator
    evaluator = DeepScalperEvaluator(config)
    evaluator.checkpoint_path = args.checkpoint
    
    # Run evaluation
    results = evaluator.run_evaluation()
    
    # Create report
    report = evaluator.create_comparison_report()
    print("\nPerformance Comparison Report:")
    print("=" * 50)
    print(report.to_string(index=False))
    
    # Generate plots
    if args.plot:
        evaluator.plot_performance_comparison('performance_comparison.png')
        evaluator.plot_equity_curves('equity_curves.png')
    
    # Save results
    evaluator.save_results(args.output)
    
    # Run ablation study
    ablation_results = evaluator.run_ablation_study()
    print(f"\nAblation study completed with {len(ablation_results)} variants")


if __name__ == "__main__":
    main()
