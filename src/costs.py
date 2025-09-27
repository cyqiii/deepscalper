"""
Cost models for Treasury futures trading.

Implements commission and slippage models as specified in the DeepScalper paper,
with Treasury futures-specific parameters.
"""

import numpy as np
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)


class CostModel:
    """
    Cost model for Treasury futures trading.
    
    Implements commission and slippage costs as per the DeepScalper paper,
    with Treasury futures-specific parameters.
    """
    
    def __init__(self, trading_config: Dict):
        """
        Initialize cost model.
        
        Args:
            trading_config: Trading configuration dictionary
        """
        self.commission_rate = float(trading_config.get('commission_rate', 3e-6))  # 3e-6 for bonds
        self.slippage_rate = float(trading_config.get('slippage_rate', 0.0))
        
        # Treasury futures specific parameters
        self.tick_size = 0.015625  # 1/64 for Treasury futures
        self.tick_value = 15.625  # Dollar value per tick
        
        logger.info(f"Initialized cost model: commission={self.commission_rate:.2e}, slippage={self.slippage_rate:.2e}")
    
    def calculate_cost(self, 
                      quantity: float, 
                      price: float, 
                      previous_position: float) -> float:
        """
        Calculate total trading cost for a trade.
        
        Args:
            quantity: Trade quantity (positive for buy, negative for sell)
            price: Execution price
            previous_position: Previous position size
            
        Returns:
            Total cost in dollars
        """
        if quantity == 0:
            return 0.0
        
        # Commission cost
        commission_cost = self._calculate_commission(quantity, price)
        
        # Slippage cost
        slippage_cost = self._calculate_slippage(quantity, price)
        
        # Market impact cost (simplified)
        impact_cost = self._calculate_market_impact(quantity, price, previous_position)
        
        total_cost = commission_cost + slippage_cost + impact_cost
        
        logger.debug(f"Cost breakdown - Commission: {commission_cost:.4f}, "
                    f"Slippage: {slippage_cost:.4f}, Impact: {impact_cost:.4f}, "
                    f"Total: {total_cost:.4f}")
        
        return total_cost
    
    def _calculate_commission(self, quantity: float, price: float) -> float:
        """
        Calculate commission cost.
        
        Commission = |quantity| * price * commission_rate
        """
        return abs(quantity) * price * self.commission_rate
    
    def _calculate_slippage(self, quantity: float, price: float) -> float:
        """
        Calculate slippage cost.
        
        Slippage = |quantity| * price * slippage_rate
        """
        return abs(quantity) * price * self.slippage_rate
    
    def _calculate_market_impact(self, 
                               quantity: float, 
                               price: float, 
                               previous_position: float) -> float:
        """
        Calculate market impact cost.
        
        Simplified model: impact increases with trade size and position change.
        """
        # Position change magnitude
        position_change = abs(quantity)
        
        # Market impact factor (increases with trade size)
        impact_factor = min(position_change / 10.0, 1.0)  # Cap at 1.0
        
        # Base impact cost
        impact_cost = position_change * price * impact_factor * 1e-5
        
        return impact_cost
    
    def calculate_turnover_cost(self, 
                              position_changes: np.ndarray, 
                              prices: np.ndarray) -> float:
        """
        Calculate total turnover cost for a sequence of trades.
        
        Args:
            position_changes: Array of position changes
            prices: Array of corresponding prices
            
        Returns:
            Total turnover cost
        """
        if len(position_changes) == 0:
            return 0.0
        
        total_cost = 0.0
        for quantity, price in zip(position_changes, prices):
            total_cost += self.calculate_cost(quantity, price, 0.0)  # Simplified
        
        return total_cost


class AdaptiveCostModel(CostModel):
    """
    Adaptive cost model that adjusts costs based on market conditions.
    """
    
    def __init__(self, trading_config: Dict):
        super().__init__(trading_config)
        self.volatility_factor = 1.0
        self.liquidity_factor = 1.0
        
    def update_market_conditions(self, 
                               volatility: float, 
                               volume: float,
                               spread: float):
        """
        Update cost model based on current market conditions.
        
        Args:
            volatility: Current market volatility
            volume: Current trading volume
            spread: Current bid-ask spread
        """
        # Adjust costs based on volatility
        self.volatility_factor = 1.0 + min(volatility * 10, 0.5)  # Cap at 1.5x
        
        # Adjust costs based on liquidity (volume)
        self.liquidity_factor = max(1.0 - volume / 1000000, 0.5)  # Min 0.5x
        
        logger.debug(f"Updated market conditions: vol_factor={self.volatility_factor:.3f}, "
                    f"liq_factor={self.liquidity_factor:.3f}")
    
    def _calculate_commission(self, quantity: float, price: float) -> float:
        """Calculate commission with market condition adjustments."""
        base_commission = super()._calculate_commission(quantity, price)
        return base_commission * self.volatility_factor
    
    def _calculate_slippage(self, quantity: float, price: float) -> float:
        """Calculate slippage with market condition adjustments."""
        base_slippage = super()._calculate_slippage(quantity, price)
        return base_slippage * self.volatility_factor * self.liquidity_factor


class TreasuryFuturesCostModel(CostModel):
    """
    Treasury futures specific cost model with tick-based calculations.
    """
    
    def __init__(self, trading_config: Dict, contract_type: str = "ZN"):
        """
        Initialize Treasury futures cost model.
        
        Args:
            trading_config: Trading configuration
            contract_type: Treasury futures contract type (ZN, ZF, ZT, ZB)
        """
        super().__init__(trading_config)
        self.contract_type = contract_type
        
        # Contract-specific parameters
        self.contract_params = self._get_contract_parameters(contract_type)
        
    def _get_contract_parameters(self, contract_type: str) -> Dict:
        """Get contract-specific parameters."""
        params = {
            "ZN": {"tick_size": 0.015625, "tick_value": 15.625, "multiplier": 1000},
            "ZF": {"tick_size": 0.0078125, "tick_value": 7.8125, "multiplier": 1000},
            "ZT": {"tick_size": 0.00390625, "tick_value": 3.90625, "multiplier": 1000},
            "ZB": {"tick_size": 0.03125, "tick_value": 31.25, "multiplier": 1000}
        }
        
        return params.get(contract_type, params["ZN"])  # Default to ZN
    
    def _calculate_commission(self, quantity: float, price: float) -> float:
        """
        Calculate commission for Treasury futures.
        
        Uses contract-specific parameters and tick-based calculations.
        """
        # Base commission
        base_commission = abs(quantity) * price * self.commission_rate
        
        # Add tick-based minimum commission
        tick_commission = abs(quantity) * self.contract_params["tick_value"] * 0.1
        
        return max(base_commission, tick_commission)
    
    def _calculate_slippage(self, quantity: float, price: float) -> float:
        """
        Calculate slippage for Treasury futures.
        
        Slippage is typically minimal for liquid Treasury futures.
        """
        # Base slippage
        base_slippage = abs(quantity) * price * self.slippage_rate
        
        # Add tick-based slippage
        tick_slippage = abs(quantity) * self.contract_params["tick_size"] * 0.5
        
        return base_slippage + tick_slippage


def create_cost_model(trading_config: Dict, model_type: str = "basic") -> CostModel:
    """
    Factory function to create cost models.
    
    Args:
        trading_config: Trading configuration
        model_type: Type of cost model ("basic", "adaptive", "treasury")
        
    Returns:
        Configured cost model
    """
    if model_type == "basic":
        return CostModel(trading_config)
    elif model_type == "adaptive":
        return AdaptiveCostModel(trading_config)
    elif model_type == "treasury":
        return TreasuryFuturesCostModel(trading_config)
    else:
        raise ValueError(f"Unknown cost model type: {model_type}")


if __name__ == "__main__":
    # Example usage
    trading_config = {
        'commission_rate': 3e-6,
        'slippage_rate': 0.0,
        'max_position': 50
    }
    
    # Test basic cost model
    cost_model = create_cost_model(trading_config, "basic")
    
    # Test cost calculation
    quantity = 10.0
    price = 100.0
    previous_position = 0.0
    
    cost = cost_model.calculate_cost(quantity, price, previous_position)
    print(f"Cost for {quantity} units at ${price}: ${cost:.4f}")
    
    # Test Treasury futures cost model
    treasury_model = create_cost_model(trading_config, "treasury")
    treasury_cost = treasury_model.calculate_cost(quantity, price, previous_position)
    print(f"Treasury futures cost: ${treasury_cost:.4f}")
    
    # Test adaptive cost model
    adaptive_model = create_cost_model(trading_config, "adaptive")
    adaptive_model.update_market_conditions(volatility=0.02, volume=500000, spread=0.01)
    adaptive_cost = adaptive_model.calculate_cost(quantity, price, previous_position)
    print(f"Adaptive cost: ${adaptive_cost:.4f}")
