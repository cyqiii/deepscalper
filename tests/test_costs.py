"""
Tests for cost models.
"""

import pytest
import numpy as np
from src.costs import CostModel, AdaptiveCostModel, TreasuryFuturesCostModel, create_cost_model


class TestCostModel:
    """Test cases for basic CostModel."""
    
    @pytest.fixture
    def trading_config(self):
        """Create trading configuration."""
        return {
            'commission_rate': 3e-6,
            'slippage_rate': 0.0,
            'max_position': 50
        }
    
    @pytest.fixture
    def cost_model(self, trading_config):
        """Create cost model."""
        return CostModel(trading_config)
    
    def test_initialization(self, cost_model):
        """Test cost model initialization."""
        assert cost_model.commission_rate == 3e-6
        assert cost_model.slippage_rate == 0.0
        assert cost_model.tick_size == 0.015625
        assert cost_model.tick_value == 15.625
    
    def test_commission_calculation(self, cost_model):
        """Test commission calculation."""
        # Buy order
        cost = cost_model._calculate_commission(10.0, 100.0)
        expected = 10.0 * 100.0 * 3e-6
        assert abs(cost - expected) < 1e-8
        
        # Sell order
        cost = cost_model._calculate_commission(-10.0, 100.0)
        expected = 10.0 * 100.0 * 3e-6
        assert abs(cost - expected) < 1e-8
        
        # No trade
        cost = cost_model._calculate_commission(0.0, 100.0)
        assert cost == 0.0
    
    def test_slippage_calculation(self, cost_model):
        """Test slippage calculation."""
        cost_model.slippage_rate = 0.001
        
        cost = cost_model._calculate_slippage(10.0, 100.0)
        expected = 10.0 * 100.0 * 0.001
        assert abs(cost - expected) < 1e-8
    
    def test_market_impact_calculation(self, cost_model):
        """Test market impact calculation."""
        # Small trade
        cost = cost_model._calculate_market_impact(5.0, 100.0, 0.0)
        assert cost > 0
        
        # Large trade
        cost = cost_model._calculate_market_impact(50.0, 100.0, 0.0)
        assert cost > 0
        
        # No trade
        cost = cost_model._calculate_market_impact(0.0, 100.0, 0.0)
        assert cost == 0.0
    
    def test_total_cost_calculation(self, cost_model):
        """Test total cost calculation."""
        # Buy order
        cost = cost_model.calculate_cost(10.0, 100.0, 0.0)
        assert cost > 0
        
        # Sell order
        cost = cost_model.calculate_cost(-10.0, 100.0, 0.0)
        assert cost > 0
        
        # No trade
        cost = cost_model.calculate_cost(0.0, 100.0, 0.0)
        assert cost == 0.0
    
    def test_turnover_cost_calculation(self, cost_model):
        """Test turnover cost calculation."""
        position_changes = np.array([10.0, -5.0, 15.0])
        prices = np.array([100.0, 101.0, 99.0])
        
        total_cost = cost_model.calculate_turnover_cost(position_changes, prices)
        assert total_cost > 0
        
        # Empty arrays
        total_cost = cost_model.calculate_turnover_cost(np.array([]), np.array([]))
        assert total_cost == 0.0


class TestAdaptiveCostModel:
    """Test cases for AdaptiveCostModel."""
    
    @pytest.fixture
    def trading_config(self):
        """Create trading configuration."""
        return {
            'commission_rate': 3e-6,
            'slippage_rate': 0.0,
            'max_position': 50
        }
    
    @pytest.fixture
    def adaptive_cost_model(self, trading_config):
        """Create adaptive cost model."""
        return AdaptiveCostModel(trading_config)
    
    def test_initialization(self, adaptive_cost_model):
        """Test adaptive cost model initialization."""
        assert adaptive_cost_model.volatility_factor == 1.0
        assert adaptive_cost_model.liquidity_factor == 1.0
    
    def test_market_conditions_update(self, adaptive_cost_model):
        """Test market conditions update."""
        # Update with high volatility
        adaptive_cost_model.update_market_conditions(0.05, 100000, 0.01)
        assert adaptive_cost_model.volatility_factor > 1.0
        assert adaptive_cost_model.liquidity_factor < 1.0
        
        # Update with low volatility
        adaptive_cost_model.update_market_conditions(0.01, 1000000, 0.005)
        assert adaptive_cost_model.volatility_factor > 1.0
        assert adaptive_cost_model.liquidity_factor < 1.0
    
    def test_adaptive_commission(self, adaptive_cost_model):
        """Test adaptive commission calculation."""
        # High volatility
        adaptive_cost_model.update_market_conditions(0.05, 100000, 0.01)
        cost = adaptive_cost_model._calculate_commission(10.0, 100.0)
        base_cost = 10.0 * 100.0 * 3e-6
        assert cost > base_cost
        
        # Low volatility
        adaptive_cost_model.update_market_conditions(0.01, 1000000, 0.005)
        cost = adaptive_cost_model._calculate_commission(10.0, 100.0)
        assert cost > base_cost
    
    def test_adaptive_slippage(self, adaptive_cost_model):
        """Test adaptive slippage calculation."""
        # High volatility, low liquidity
        adaptive_cost_model.slippage_rate = 0.001
        adaptive_cost_model.update_market_conditions(0.05, 100000, 0.01)
        cost = adaptive_cost_model._calculate_slippage(10.0, 100.0)
        base_cost = 10.0 * 100.0 * 0.001
        assert cost > base_cost


class TestTreasuryFuturesCostModel:
    """Test cases for TreasuryFuturesCostModel."""
    
    @pytest.fixture
    def trading_config(self):
        """Create trading configuration."""
        return {
            'commission_rate': 3e-6,
            'slippage_rate': 0.0,
            'max_position': 50
        }
    
    def test_zn_contract_parameters(self, trading_config):
        """Test ZN contract parameters."""
        model = TreasuryFuturesCostModel(trading_config, "ZN")
        
        assert model.contract_type == "ZN"
        assert model.contract_params["tick_size"] == 0.015625
        assert model.contract_params["tick_value"] == 15.625
        assert model.contract_params["multiplier"] == 1000
    
    def test_zf_contract_parameters(self, trading_config):
        """Test ZF contract parameters."""
        model = TreasuryFuturesCostModel(trading_config, "ZF")
        
        assert model.contract_type == "ZF"
        assert model.contract_params["tick_size"] == 0.0078125
        assert model.contract_params["tick_value"] == 7.8125
        assert model.contract_params["multiplier"] == 1000
    
    def test_zt_contract_parameters(self, trading_config):
        """Test ZT contract parameters."""
        model = TreasuryFuturesCostModel(trading_config, "ZT")
        
        assert model.contract_type == "ZT"
        assert model.contract_params["tick_size"] == 0.00390625
        assert model.contract_params["tick_value"] == 3.90625
        assert model.contract_params["multiplier"] == 1000
    
    def test_zb_contract_parameters(self, trading_config):
        """Test ZB contract parameters."""
        model = TreasuryFuturesCostModel(trading_config, "ZB")
        
        assert model.contract_type == "ZB"
        assert model.contract_params["tick_size"] == 0.03125
        assert model.contract_params["tick_value"] == 31.25
        assert model.contract_params["multiplier"] == 1000
    
    def test_unknown_contract_defaults_to_zn(self, trading_config):
        """Test unknown contract defaults to ZN."""
        model = TreasuryFuturesCostModel(trading_config, "UNKNOWN")
        
        assert model.contract_type == "UNKNOWN"
        assert model.contract_params["tick_size"] == 0.015625  # ZN defaults
        assert model.contract_params["tick_value"] == 15.625
    
    def test_treasury_commission_calculation(self, trading_config):
        """Test Treasury futures commission calculation."""
        model = TreasuryFuturesCostModel(trading_config, "ZN")
        
        cost = model._calculate_commission(10.0, 100.0)
        assert cost > 0
        
        # Should include tick-based minimum
        expected_base = 10.0 * 100.0 * 3e-6
        expected_tick = 10.0 * 15.625 * 0.1
        expected = max(expected_base, expected_tick)
        assert abs(cost - expected) < 1e-6
    
    def test_treasury_slippage_calculation(self, trading_config):
        """Test Treasury futures slippage calculation."""
        model = TreasuryFuturesCostModel(trading_config, "ZN")
        
        cost = model._calculate_slippage(10.0, 100.0)
        assert cost > 0
        
        # Should include tick-based slippage
        expected_base = 10.0 * 100.0 * 0.0  # No base slippage
        expected_tick = 10.0 * 0.015625 * 0.5
        expected = expected_base + expected_tick
        assert abs(cost - expected) < 1e-6


class TestCostModelFactory:
    """Test cases for cost model factory function."""
    
    @pytest.fixture
    def trading_config(self):
        """Create trading configuration."""
        return {
            'commission_rate': 3e-6,
            'slippage_rate': 0.0,
            'max_position': 50
        }
    
    def test_create_basic_cost_model(self, trading_config):
        """Test creating basic cost model."""
        model = create_cost_model(trading_config, "basic")
        assert isinstance(model, CostModel)
        assert model.commission_rate == 3e-6
    
    def test_create_adaptive_cost_model(self, trading_config):
        """Test creating adaptive cost model."""
        model = create_cost_model(trading_config, "adaptive")
        assert isinstance(model, AdaptiveCostModel)
        assert model.commission_rate == 3e-6
    
    def test_create_treasury_cost_model(self, trading_config):
        """Test creating Treasury futures cost model."""
        model = create_cost_model(trading_config, "treasury")
        assert isinstance(model, TreasuryFuturesCostModel)
        assert model.contract_type == "ZN"  # Default
    
    def test_create_unknown_cost_model(self, trading_config):
        """Test creating unknown cost model raises error."""
        with pytest.raises(ValueError):
            create_cost_model(trading_config, "unknown")


if __name__ == "__main__":
    pytest.main([__file__])
