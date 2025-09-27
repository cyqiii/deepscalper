"""
Performance metrics for DeepScalper trading system.

Implements comprehensive performance metrics as specified in the paper:
- Risk-adjusted returns (Sharpe, Sortino, Calmar)
- Risk metrics (Max Drawdown, VaR)
- Trading metrics (Hit Rate, Turnover, Exposure)
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import logging
from scipy import stats

logger = logging.getLogger(__name__)


def calculate_metrics(returns: np.ndarray, 
                     portfolio_values: np.ndarray, 
                     daily_returns: np.ndarray) -> Dict[str, float]:
    """
    Calculate comprehensive performance metrics.
    
    Args:
        returns: Array of period returns
        portfolio_values: Array of portfolio values
        daily_returns: Array of daily returns
        
    Returns:
        Dictionary of performance metrics
    """
    metrics = {}
    
    # Basic return metrics
    metrics.update(_calculate_return_metrics(returns, portfolio_values))
    
    # Risk-adjusted return metrics
    metrics.update(_calculate_risk_adjusted_metrics(returns, daily_returns))
    
    # Risk metrics
    metrics.update(_calculate_risk_metrics(returns, portfolio_values))
    
    # Trading metrics
    metrics.update(_calculate_trading_metrics(returns, portfolio_values))
    
    # Additional metrics
    metrics.update(_calculate_additional_metrics(returns, portfolio_values))
    
    return metrics


def _calculate_return_metrics(returns: np.ndarray, portfolio_values: np.ndarray) -> Dict[str, float]:
    """Calculate basic return metrics."""
    metrics = {}
    
    # Total return
    if len(portfolio_values) > 1:
        total_return = (portfolio_values[-1] - portfolio_values[0]) / portfolio_values[0]
    else:
        total_return = 0.0
    metrics['total_return'] = total_return
    
    # Annualized return (assuming 252 trading days)
    if len(returns) > 0:
        annualized_return = np.mean(returns) * 252
    else:
        annualized_return = 0.0
    metrics['annualized_return'] = annualized_return
    
    # Cumulative return
    cumulative_return = np.cumprod(1 + returns) - 1
    metrics['cumulative_return'] = cumulative_return[-1] if len(cumulative_return) > 0 else 0.0
    
    return metrics


def _calculate_risk_adjusted_metrics(returns: np.ndarray, daily_returns: np.ndarray) -> Dict[str, float]:
    """Calculate risk-adjusted return metrics."""
    metrics = {}
    
    if len(returns) == 0:
        metrics.update({
            'sharpe_ratio': 0.0,
            'sortino_ratio': 0.0,
            'calmar_ratio': 0.0,
            'information_ratio': 0.0
        })
        return metrics
    
    # Sharpe ratio
    mean_return = np.mean(returns)
    std_return = np.std(returns)
    sharpe_ratio = mean_return / std_return if std_return > 0 else 0.0
    metrics['sharpe_ratio'] = sharpe_ratio
    
    # Sortino ratio (downside deviation)
    downside_returns = returns[returns < 0]
    if len(downside_returns) > 0:
        downside_std = np.std(downside_returns)
        sortino_ratio = mean_return / downside_std if downside_std > 0 else 0.0
    else:
        sortino_ratio = np.inf if mean_return > 0 else 0.0
    metrics['sortino_ratio'] = sortino_ratio
    
    # Calmar ratio (return / max drawdown)
    max_drawdown = _calculate_max_drawdown(returns)
    calmar_ratio = mean_return / abs(max_drawdown) if max_drawdown < 0 else np.inf
    metrics['calmar_ratio'] = calmar_ratio
    
    # Information ratio (vs benchmark)
    # For now, assume zero benchmark return
    benchmark_return = 0.0
    excess_returns = returns - benchmark_return
    tracking_error = np.std(excess_returns)
    information_ratio = np.mean(excess_returns) / tracking_error if tracking_error > 0 else 0.0
    metrics['information_ratio'] = information_ratio
    
    return metrics


def _calculate_risk_metrics(returns: np.ndarray, portfolio_values: np.ndarray) -> Dict[str, float]:
    """Calculate risk metrics."""
    metrics = {}
    
    if len(returns) == 0:
        metrics.update({
            'volatility': 0.0,
            'max_drawdown': 0.0,
            'var_95': 0.0,
            'cvar_95': 0.0,
            'skewness': 0.0,
            'kurtosis': 0.0
        })
        return metrics
    
    # Volatility (annualized)
    volatility = np.std(returns) * np.sqrt(252)
    metrics['volatility'] = volatility
    
    # Maximum drawdown
    max_drawdown = _calculate_max_drawdown(returns)
    metrics['max_drawdown'] = max_drawdown
    
    # Value at Risk (95%)
    var_95 = np.percentile(returns, 5)
    metrics['var_95'] = var_95
    
    # Conditional Value at Risk (95%)
    cvar_95 = np.mean(returns[returns <= var_95])
    metrics['cvar_95'] = cvar_95
    
    # Higher moments
    skewness = stats.skew(returns)
    kurtosis = stats.kurtosis(returns)
    metrics['skewness'] = skewness
    metrics['kurtosis'] = kurtosis
    
    return metrics


def _calculate_trading_metrics(returns: np.ndarray, portfolio_values: np.ndarray) -> Dict[str, float]:
    """Calculate trading-specific metrics."""
    metrics = {}
    
    if len(returns) == 0:
        metrics.update({
            'hit_rate': 0.0,
            'turnover': 0.0,
            'exposure': 0.0,
            'leverage': 0.0
        })
        return metrics
    
    # Hit rate (percentage of profitable periods)
    hit_rate = np.mean(returns > 0)
    metrics['hit_rate'] = hit_rate
    
    # Turnover (average absolute position changes)
    if len(portfolio_values) > 1:
        # Simplified turnover calculation
        position_changes = np.abs(np.diff(portfolio_values))
        turnover = np.mean(position_changes) / np.mean(portfolio_values)
    else:
        turnover = 0.0
    metrics['turnover'] = turnover
    
    # Exposure (average absolute position size)
    # Simplified: assume exposure based on return volatility
    exposure = np.std(returns) * 100  # Convert to percentage
    metrics['exposure'] = exposure
    
    # Leverage (ratio of gross exposure to net exposure)
    # Simplified calculation
    leverage = 1.0 + exposure / 100.0
    metrics['leverage'] = leverage
    
    return metrics


def _calculate_additional_metrics(returns: np.ndarray, portfolio_values: np.ndarray) -> Dict[str, float]:
    """Calculate additional performance metrics."""
    metrics = {}
    
    if len(returns) == 0:
        metrics.update({
            'win_rate': 0.0,
            'loss_rate': 0.0,
            'avg_win': 0.0,
            'avg_loss': 0.0,
            'profit_factor': 0.0,
            'recovery_factor': 0.0
        })
        return metrics
    
    # Win/Loss analysis
    winning_returns = returns[returns > 0]
    losing_returns = returns[returns < 0]
    
    win_rate = len(winning_returns) / len(returns)
    loss_rate = len(losing_returns) / len(returns)
    metrics['win_rate'] = win_rate
    metrics['loss_rate'] = loss_rate
    
    # Average win/loss
    avg_win = np.mean(winning_returns) if len(winning_returns) > 0 else 0.0
    avg_loss = np.mean(losing_returns) if len(losing_returns) > 0 else 0.0
    metrics['avg_win'] = avg_win
    metrics['avg_loss'] = avg_loss
    
    # Profit factor
    total_wins = np.sum(winning_returns)
    total_losses = abs(np.sum(losing_returns))
    profit_factor = total_wins / total_losses if total_losses > 0 else np.inf
    metrics['profit_factor'] = profit_factor
    
    # Recovery factor
    max_drawdown = _calculate_max_drawdown(returns)
    recovery_factor = np.sum(returns) / abs(max_drawdown) if max_drawdown < 0 else np.inf
    metrics['recovery_factor'] = recovery_factor
    
    return metrics


def _calculate_max_drawdown(returns: np.ndarray) -> float:
    """Calculate maximum drawdown."""
    if len(returns) == 0:
        return 0.0
    
    # Calculate cumulative returns
    cumulative_returns = np.cumprod(1 + returns)
    
    # Calculate running maximum
    running_max = np.maximum.accumulate(cumulative_returns)
    
    # Calculate drawdown
    drawdown = (cumulative_returns - running_max) / running_max
    
    # Return maximum drawdown
    return np.min(drawdown)


def calculate_rolling_metrics(returns: np.ndarray, 
                              window: int = 252) -> pd.DataFrame:
    """
    Calculate rolling performance metrics.
    
    Args:
        returns: Array of returns
        window: Rolling window size
        
    Returns:
        DataFrame with rolling metrics
    """
    if len(returns) < window:
        return pd.DataFrame()
    
    rolling_metrics = []
    
    for i in range(window, len(returns) + 1):
        window_returns = returns[i-window:i]
        metrics = calculate_metrics(window_returns, np.array([]), window_returns)
        rolling_metrics.append(metrics)
    
    return pd.DataFrame(rolling_metrics)


def calculate_attribution_metrics(returns: np.ndarray, 
                                 benchmark_returns: np.ndarray) -> Dict[str, float]:
    """
    Calculate performance attribution metrics.
    
    Args:
        returns: Portfolio returns
        benchmark_returns: Benchmark returns
        
    Returns:
        Dictionary of attribution metrics
    """
    if len(returns) != len(benchmark_returns):
        raise ValueError("Returns and benchmark returns must have same length")
    
    # Excess returns
    excess_returns = returns - benchmark_returns
    
    # Attribution metrics
    metrics = {
        'excess_return': np.mean(excess_returns),
        'tracking_error': np.std(excess_returns),
        'information_ratio': np.mean(excess_returns) / np.std(excess_returns) if np.std(excess_returns) > 0 else 0.0,
        'beta': np.cov(returns, benchmark_returns)[0, 1] / np.var(benchmark_returns) if np.var(benchmark_returns) > 0 else 0.0,
        'alpha': np.mean(excess_returns) - 0.0  # Assuming zero risk-free rate
    }
    
    return metrics


def create_performance_report(metrics: Dict[str, float]) -> str:
    """
    Create formatted performance report.
    
    Args:
        metrics: Dictionary of performance metrics
        
    Returns:
        Formatted report string
    """
    report = "Performance Report\n"
    report += "=" * 50 + "\n\n"
    
    # Return metrics
    report += "Return Metrics:\n"
    report += f"  Total Return: {metrics.get('total_return', 0):.2%}\n"
    report += f"  Annualized Return: {metrics.get('annualized_return', 0):.2%}\n"
    report += f"  Cumulative Return: {metrics.get('cumulative_return', 0):.2%}\n\n"
    
    # Risk metrics
    report += "Risk Metrics:\n"
    report += f"  Volatility: {metrics.get('volatility', 0):.2%}\n"
    report += f"  Max Drawdown: {metrics.get('max_drawdown', 0):.2%}\n"
    report += f"  VaR (95%): {metrics.get('var_95', 0):.2%}\n"
    report += f"  CVaR (95%): {metrics.get('cvar_95', 0):.2%}\n\n"
    
    # Risk-adjusted metrics
    report += "Risk-Adjusted Metrics:\n"
    report += f"  Sharpe Ratio: {metrics.get('sharpe_ratio', 0):.3f}\n"
    report += f"  Sortino Ratio: {metrics.get('sortino_ratio', 0):.3f}\n"
    report += f"  Calmar Ratio: {metrics.get('calmar_ratio', 0):.3f}\n"
    report += f"  Information Ratio: {metrics.get('information_ratio', 0):.3f}\n\n"
    
    # Trading metrics
    report += "Trading Metrics:\n"
    report += f"  Hit Rate: {metrics.get('hit_rate', 0):.2%}\n"
    report += f"  Turnover: {metrics.get('turnover', 0):.3f}\n"
    report += f"  Exposure: {metrics.get('exposure', 0):.2%}\n"
    report += f"  Leverage: {metrics.get('leverage', 0):.2f}\n\n"
    
    # Additional metrics
    report += "Additional Metrics:\n"
    report += f"  Win Rate: {metrics.get('win_rate', 0):.2%}\n"
    report += f"  Loss Rate: {metrics.get('loss_rate', 0):.2%}\n"
    report += f"  Avg Win: {metrics.get('avg_win', 0):.4f}\n"
    report += f"  Avg Loss: {metrics.get('avg_loss', 0):.4f}\n"
    report += f"  Profit Factor: {metrics.get('profit_factor', 0):.3f}\n"
    report += f"  Recovery Factor: {metrics.get('recovery_factor', 0):.3f}\n"
    
    return report


if __name__ == "__main__":
    # Example usage
    # Generate sample returns
    np.random.seed(42)
    returns = np.random.normal(0.001, 0.02, 1000)
    portfolio_values = np.cumprod(1 + returns) * 1000000
    daily_returns = returns[::390]  # Daily returns
    
    # Calculate metrics
    metrics = calculate_metrics(returns, portfolio_values, daily_returns)
    
    # Print report
    report = create_performance_report(metrics)
    print(report)
    
    # Test rolling metrics
    rolling_df = calculate_rolling_metrics(returns, window=100)
    print(f"\nRolling metrics shape: {rolling_df.shape}")
    print(f"Rolling Sharpe ratio (last 5): {rolling_df['sharpe_ratio'].tail().values}")
