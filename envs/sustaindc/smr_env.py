"""
SMR Environment Wrapper

This module provides a Gymnasium environment interface for the SMR (Small Modular Reactor) model.
It enables reinforcement learning agents to control SMR power output while considering
datacenter load, carbon intensity, and operational costs.

Author: SMR Integration for SustainCluster
Date: 2025-11-01
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Any, Tuple, Optional

from envs.sustaindc.smr_model import SMRModel


class SMREnvFwd(gym.Env):
    """
    SMR Environment with forward-looking capabilities.

    This environment wraps the SMRModel to provide a Gym interface for
    reinforcement learning control of SMR power output.

    Parameters
    ----------
    env_config : dict
        Environment configuration containing:
        - smr_rated_power_MW (float): SMR rated power capacity in MW
        - smr_ramp_rate_MW_per_min (float): Ramp rate in MW/min
        - smr_min_load_fraction (float): Minimum load fraction
        - smr_thermal_efficiency (float): Thermal efficiency
        - max_dc_pw_MW (float): Maximum DC power in MW
        - dcload_max (float): Maximum DC load
        - dcload_min (float): Minimum DC load
        - timestep_minutes (float): Timestep duration in minutes
        - n_fwd_steps (int): Number of forward-looking steps
        - discrete_actions (bool): Use discrete vs continuous actions
        - num_discrete_levels (int): Number of discrete power levels (if discrete)
    """

    metadata = {'render.modes': []}

    def __init__(self, env_config: Dict[str, Any]) -> None:
        """Initialize SMR environment."""
        super(SMREnvFwd, self).__init__()

        # Extract SMR configuration
        self.smr_rated_power_MW = env_config.get('smr_rated_power_MW', 300.0)
        self.smr_ramp_rate_MW_per_min = env_config.get('smr_ramp_rate_MW_per_min', 5.0)
        self.smr_min_load_fraction = env_config.get('smr_min_load_fraction', 0.2)
        self.smr_thermal_efficiency = env_config.get('smr_thermal_efficiency', 0.33)
        self.timestep_minutes = env_config.get('timestep_minutes', 5.0)

        # DC configuration
        self.max_dc_pw_MW = env_config.get('max_dc_pw_MW', 10.0)
        self.dcload_max = env_config.get('dcload_max', 10.0)
        self.dcload_min = env_config.get('dcload_min', 0.5)

        # Forward-looking configuration
        self.n_fwd_steps = env_config.get('n_fwd_steps', 12)

        # Action space configuration
        self.discrete_actions = env_config.get('discrete_actions', True)
        self.num_discrete_levels = env_config.get('num_discrete_levels', 11)

        if self.discrete_actions:
            # Discrete action space: 0 = 0%, 1 = 10%, ..., 10 = 100% of rated power
            self.action_space = spaces.Discrete(self.num_discrete_levels)
        else:
            # Continuous action space: [0, 1] representing fraction of rated power
            self.action_space = spaces.Box(
                low=0.0,
                high=1.0,
                shape=(1,),
                dtype=np.float32
            )

        # Observation space
        # [dcload, smr_power, smr_load_fraction, smr_is_online, smr_startup_progress,
        #  fuel_consumed, ci_current, ...future CI values]
        obs_dim = 7 + self.n_fwd_steps
        self.observation_space = spaces.Box(
            low=np.float32(-1.0 * np.ones(obs_dim)),
            high=np.float32(1.0 * np.ones(obs_dim)),
            dtype=np.float32
        )

        # Observation normalization bounds
        self.observation_max = np.array([
            self.max_dc_pw_MW,           # DC load
            self.smr_rated_power_MW,     # SMR power
            1.0,                          # SMR load fraction
            1.0,                          # SMR is online
            1.0,                          # SMR startup progress
            1000.0,                       # Cumulative fuel consumed (kg)
            1000.0,                       # Carbon intensity (gCO2/kWh)
            *[1000.0] * self.n_fwd_steps  # Future CI values
        ])

        self.observation_min = np.array([
            0.0,                          # DC load
            0.0,                          # SMR power
            0.0,                          # SMR load fraction
            0.0,                          # SMR is online
            0.0,                          # SMR startup progress
            0.0,                          # Cumulative fuel consumed
            0.0,                          # Carbon intensity
            *[0.0] * self.n_fwd_steps     # Future CI values
        ])

        self.delta = self.observation_max - self.observation_min

        # Initialize SMR model
        self.smr = SMRModel(
            rated_power_MW=self.smr_rated_power_MW,
            thermal_efficiency=self.smr_thermal_efficiency,
            ramp_rate_MW_per_min=self.smr_ramp_rate_MW_per_min,
            min_load_fraction=self.smr_min_load_fraction,
            initial_power_MW=0.0,
            initial_status=False
        )

        # State variables
        self.dcload = 0.0
        self.ci = 0.0
        self.ci_forecast = np.zeros(self.n_fwd_steps)
        self.temp_state = None
        self.total_co2_emissions = 0.0
        self.total_grid_energy_MWh = 0.0
        self.total_smr_energy_MWh = 0.0

        # Cost parameters
        self.fuel_cost_per_kg = env_config.get('fuel_cost_per_kg', 50000.0)
        self.operational_cost_per_MWh = env_config.get('operational_cost_per_MWh', 10.0)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset SMR environment to initial state.

        Parameters
        ----------
        seed : int, optional
            Random seed
        options : dict, optional
            Additional reset options

        Returns
        -------
        observation : np.ndarray
            Initial observation
        info : dict
            Additional information
        """
        super().reset(seed=seed)

        # Reset SMR model
        initial_online = options.get('initial_online', False) if options else False
        initial_power = options.get('initial_power_MW', 0.0) if options else 0.0
        self.smr.reset(initial_power_MW=initial_power, initial_status=initial_online)

        # Reset state variables
        self.dcload = self.dcload_min
        self.ci = 0.0
        self.ci_forecast = np.zeros(self.n_fwd_steps)
        self.total_co2_emissions = 0.0
        self.total_grid_energy_MWh = 0.0
        self.total_smr_energy_MWh = 0.0

        # Generate initial observation
        self.raw_obs = self._collect_observation()
        self.temp_state = self._process_obs(self.raw_obs)

        info = {
            'smr_action': -1,
            'smr_power_MW': 0.0,
            'smr_fuel_consumed_kg': 0.0,
            'smr_is_online': False,
            'smr_CO2_emissions': 0.0,
            'smr_grid_energy_MWh': 0.0,
            'smr_smr_energy_MWh': 0.0,
        }

        return self.temp_state, info

    def step(
        self,
        action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one timestep of the SMR environment.

        Parameters
        ----------
        action : int or float
            Action to take (discrete level or continuous fraction)

        Returns
        -------
        observation : np.ndarray
            Current observation
        reward : float
            Reward value (calculated by parent environment)
        done : bool
            Episode termination flag
        truncated : bool
            Episode truncation flag
        info : dict
            Additional information
        """
        # Convert action to target power
        target_power_MW = self._action_to_power(action)

        # Update SMR model
        smr_result = self.smr.update(
            target_power_MW=target_power_MW,
            timestep_minutes=self.timestep_minutes
        )

        # Calculate energy flows
        smr_power_MW = smr_result['electrical_power_MW']
        grid_power_MW = max(0, self.dcload - smr_power_MW)

        timestep_hours = self.timestep_minutes / 60.0
        smr_energy_MWh = smr_power_MW * timestep_hours
        grid_energy_MWh = grid_power_MW * timestep_hours

        # Calculate CO2 emissions (only from grid)
        co2_emissions_kg = grid_energy_MWh * 1000 * self.ci  # kWh * gCO2/kWh -> g -> kg

        # Update cumulative metrics
        self.total_co2_emissions += co2_emissions_kg
        self.total_grid_energy_MWh += grid_energy_MWh
        self.total_smr_energy_MWh += smr_energy_MWh

        # Calculate costs
        fuel_cost = smr_result['fuel_consumed_kg'] * self.fuel_cost_per_kg
        operational_cost = smr_energy_MWh * self.operational_cost_per_MWh
        total_smr_cost = fuel_cost + operational_cost

        # Update observation
        self.raw_obs = self._collect_observation()
        self.temp_state = self._process_obs(self.raw_obs)

        # Reward is calculated by parent environment
        reward = 0.0

        # Prepare info dictionary
        info = {
            'smr_action': action,
            'smr_target_power_MW': target_power_MW,
            'smr_actual_power_MW': smr_power_MW,
            'smr_grid_power_MW': grid_power_MW,
            'smr_fuel_consumed_kg': smr_result['fuel_consumed_kg'],
            'smr_total_fuel_kg': self.smr.total_fuel_consumed_kg,
            'smr_is_online': smr_result['is_online'],
            'smr_load_fraction': smr_result['load_fraction'],
            'smr_startup_progress': smr_result['startup_progress'],
            'smr_heat_available_MW': smr_result['heat_available_MW'],
            'smr_CO2_emissions_kg': co2_emissions_kg,
            'smr_total_CO2_kg': self.total_co2_emissions,
            'smr_grid_energy_MWh': grid_energy_MWh,
            'smr_smr_energy_MWh': smr_energy_MWh,
            'smr_fuel_cost': fuel_cost,
            'smr_operational_cost': operational_cost,
            'smr_total_cost': total_smr_cost,
            'smr_ci': self.ci,
        }

        # Done and truncated are managed by parent environment
        done = False
        truncated = False

        return self.temp_state, reward, done, truncated, info

    def _action_to_power(self, action: int) -> float:
        """
        Convert action to target power output.

        Parameters
        ----------
        action : int or float
            Action value

        Returns
        -------
        float
            Target power output in MW
        """
        if self.discrete_actions:
            # Map discrete action to power level
            # 0 -> 0 MW, num_levels-1 -> rated_power_MW
            power_fraction = action / (self.num_discrete_levels - 1)
            return power_fraction * self.smr_rated_power_MW
        else:
            # Continuous action is already a fraction
            return float(action) * self.smr_rated_power_MW

    def _collect_observation(self) -> np.ndarray:
        """
        Collect raw observation data.

        Returns
        -------
        np.ndarray
            Raw observation values
        """
        smr_state = self.smr.get_state()

        obs = np.array([
            self.dcload,
            smr_state['current_power_output_MW'],
            smr_state['load_fraction'],
            float(smr_state['is_online']),
            smr_state['startup_progress'],
            smr_state['total_fuel_consumed_kg'],
            self.ci,
            *self.ci_forecast
        ], dtype=np.float32)

        return obs

    def _process_obs(self, state: np.ndarray) -> np.ndarray:
        """
        Normalize observations to [-1, 1] range.

        Parameters
        ----------
        state : np.ndarray
            Raw observation values

        Returns
        -------
        np.ndarray
            Normalized observations
        """
        # Avoid division by zero
        scaled_value = (state - self.observation_min) / (self.delta + 1e-9)
        # Map [0, 1] to [-1, 1]
        scaled_value = 2 * scaled_value - 1
        return np.float32(scaled_value)

    def update_ci(self, ci: float, ci_forecast: np.ndarray):
        """
        Update carbon intensity values.

        Parameters
        ----------
        ci : float
            Current carbon intensity (gCO2/kWh)
        ci_forecast : np.ndarray
            Future carbon intensity forecast
        """
        self.ci = ci
        self.ci_forecast = np.array(ci_forecast[:self.n_fwd_steps])

    def set_dcload(self, dc_load: float):
        """
        Set current datacenter load.

        Parameters
        ----------
        dc_load : float
            Datacenter power consumption in MW
        """
        self.dcload = dc_load

    def get_smr_power(self) -> float:
        """
        Get current SMR power output.

        Returns
        -------
        float
            Current SMR power output in MW
        """
        return self.smr.current_power_output_MW

    def get_smr_state(self) -> Dict[str, Any]:
        """
        Get current SMR state.

        Returns
        -------
        dict
            SMR state dictionary
        """
        return self.smr.get_state()

    def get_grid_power(self) -> float:
        """
        Get current grid power draw.

        Returns
        -------
        float
            Grid power in MW
        """
        return max(0, self.dcload - self.smr.current_power_output_MW)

    def get_smr_contribution_fraction(self) -> float:
        """
        Get fraction of DC load supplied by SMR.

        Returns
        -------
        float
            SMR contribution fraction [0, 1]
        """
        if self.dcload > 0:
            return min(1.0, self.smr.current_power_output_MW / self.dcload)
        return 0.0

    def __repr__(self) -> str:
        """String representation of environment."""
        return (
            f"SMREnvFwd(rated_power={self.smr_rated_power_MW}MW, "
            f"dcload={self.dcload:.2f}MW, "
            f"smr_power={self.smr.current_power_output_MW:.2f}MW)"
        )
