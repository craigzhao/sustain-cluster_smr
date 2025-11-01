"""
Small Modular Reactor (SMR) Dynamic Model

This module implements a dynamic model of a Small Modular Reactor for datacenter power generation.
The model includes:
- Power output control with ramp rate constraints
- Thermal efficiency and heat output calculation
- Fuel consumption tracking
- Operational constraints (min/max load, startup/shutdown)
- Load following capabilities

Author: SMR Integration for SustainCluster
Date: 2025-11-01
"""

import numpy as np
from typing import Tuple, Optional


class SMRModel:
    """
    Small Modular Reactor dynamic model for datacenter power generation.

    This class models the behavior of an SMR with realistic operational constraints
    including ramp rates, thermal efficiency, and fuel consumption.

    Parameters
    ----------
    rated_power_MW : float
        Maximum rated electrical power output in MW (default: 300 MW)
    thermal_efficiency : float
        Electrical to thermal conversion efficiency (default: 0.33 for 33%)
    ramp_rate_MW_per_min : float
        Maximum rate of power change in MW per minute (default: 5 MW/min)
    min_load_fraction : float
        Minimum operational load as fraction of rated power (default: 0.2 for 20%)
    max_load_fraction : float
        Maximum operational load as fraction of rated power (default: 1.0 for 100%)
    startup_time_hours : float
        Time required for cold startup in hours (default: 24 hours)
    fuel_energy_density_MWh_per_kg : float
        Energy density of nuclear fuel in MWh per kg (default: 24000 MWh/kg for enriched uranium)
    burnup_fraction : float
        Fraction of fuel energy actually extracted (default: 0.05 for 5% burnup)

    Attributes
    ----------
    current_power_output_MW : float
        Current electrical power output in MW
    is_online : bool
        Reactor operational status (True if online, False if offline)
    total_fuel_consumed_kg : float
        Cumulative fuel consumption in kg
    total_energy_generated_MWh : float
        Cumulative electrical energy generated in MWh
    startup_progress_hours : float
        Hours elapsed in current startup sequence
    """

    def __init__(
        self,
        rated_power_MW: float = 300.0,
        thermal_efficiency: float = 0.33,
        ramp_rate_MW_per_min: float = 5.0,
        min_load_fraction: float = 0.2,
        max_load_fraction: float = 1.0,
        startup_time_hours: float = 24.0,
        fuel_energy_density_MWh_per_kg: float = 24000.0,
        burnup_fraction: float = 0.05,
        initial_power_MW: float = 0.0,
        initial_status: bool = False
    ):
        """Initialize the SMR model with specified parameters."""

        # Technical specifications
        self.rated_power_MW = rated_power_MW
        self.thermal_efficiency = thermal_efficiency
        self.ramp_rate_MW_per_min = ramp_rate_MW_per_min
        self.min_load_fraction = min_load_fraction
        self.max_load_fraction = max_load_fraction
        self.startup_time_hours = startup_time_hours
        self.fuel_energy_density_MWh_per_kg = fuel_energy_density_MWh_per_kg
        self.burnup_fraction = burnup_fraction

        # Operational state
        self.current_power_output_MW = initial_power_MW if initial_status else 0.0
        self.is_online = initial_status
        self.startup_progress_hours = 0.0 if not initial_status else startup_time_hours

        # Tracking variables
        self.total_fuel_consumed_kg = 0.0
        self.total_energy_generated_MWh = 0.0
        self.total_thermal_energy_MWh = 0.0

        # Derived parameters
        self.min_power_MW = self.rated_power_MW * self.min_load_fraction
        self.max_power_MW = self.rated_power_MW * self.max_load_fraction

        # Effective fuel energy accounting for burnup
        self.effective_fuel_energy_MWh_per_kg = (
            self.fuel_energy_density_MWh_per_kg * self.burnup_fraction
        )

    def update(
        self,
        target_power_MW: float,
        timestep_minutes: float
    ) -> dict:
        """
        Update the SMR state for one timestep.

        Parameters
        ----------
        target_power_MW : float
            Desired electrical power output in MW
        timestep_minutes : float
            Length of the timestep in minutes

        Returns
        -------
        dict
            Dictionary containing:
            - 'electrical_power_MW': Actual electrical power output (MW)
            - 'thermal_power_MW': Thermal power output (MW)
            - 'fuel_consumed_kg': Fuel consumed this timestep (kg)
            - 'energy_generated_MWh': Electrical energy generated this timestep (MWh)
            - 'is_online': Operational status
            - 'heat_available_MW': Waste heat available for recovery (MW)
        """

        timestep_hours = timestep_minutes / 60.0

        # Handle startup sequence
        if not self.is_online and target_power_MW > 0:
            self.startup_progress_hours += timestep_hours
            if self.startup_progress_hours >= self.startup_time_hours:
                self.is_online = True
                self.current_power_output_MW = self.min_power_MW
            else:
                # Still in startup, no power output
                return self._get_zero_output()

        # Handle shutdown
        if self.is_online and target_power_MW == 0:
            # Ramp down to zero
            ramp_MW = self.ramp_rate_MW_per_min * timestep_minutes
            self.current_power_output_MW = max(0, self.current_power_output_MW - ramp_MW)

            if self.current_power_output_MW == 0:
                self.is_online = False
                self.startup_progress_hours = 0.0

        # If offline, return zero output
        if not self.is_online:
            return self._get_zero_output()

        # Apply operational constraints
        target_power_MW = np.clip(target_power_MW, self.min_power_MW, self.max_power_MW)

        # Apply ramp rate constraints
        max_ramp_MW = self.ramp_rate_MW_per_min * timestep_minutes
        power_change_MW = target_power_MW - self.current_power_output_MW

        if abs(power_change_MW) > max_ramp_MW:
            power_change_MW = np.sign(power_change_MW) * max_ramp_MW

        self.current_power_output_MW += power_change_MW
        self.current_power_output_MW = np.clip(
            self.current_power_output_MW,
            self.min_power_MW,
            self.max_power_MW
        )

        # Calculate thermal power (inverse of efficiency)
        thermal_power_MW = self.current_power_output_MW / self.thermal_efficiency

        # Calculate waste heat available for recovery
        waste_heat_MW = thermal_power_MW - self.current_power_output_MW

        # Calculate energy generation and fuel consumption
        energy_generated_MWh = self.current_power_output_MW * timestep_hours
        thermal_energy_MWh = thermal_power_MW * timestep_hours
        fuel_consumed_kg = thermal_energy_MWh / self.effective_fuel_energy_MWh_per_kg

        # Update tracking variables
        self.total_energy_generated_MWh += energy_generated_MWh
        self.total_thermal_energy_MWh += thermal_energy_MWh
        self.total_fuel_consumed_kg += fuel_consumed_kg

        return {
            'electrical_power_MW': self.current_power_output_MW,
            'thermal_power_MW': thermal_power_MW,
            'fuel_consumed_kg': fuel_consumed_kg,
            'energy_generated_MWh': energy_generated_MWh,
            'is_online': self.is_online,
            'heat_available_MW': waste_heat_MW,
            'load_fraction': self.current_power_output_MW / self.rated_power_MW,
            'startup_progress': self.startup_progress_hours / self.startup_time_hours if not self.is_online else 1.0
        }

    def _get_zero_output(self) -> dict:
        """Return a dictionary with zero output values."""
        return {
            'electrical_power_MW': 0.0,
            'thermal_power_MW': 0.0,
            'fuel_consumed_kg': 0.0,
            'energy_generated_MWh': 0.0,
            'is_online': False,
            'heat_available_MW': 0.0,
            'load_fraction': 0.0,
            'startup_progress': self.startup_progress_hours / self.startup_time_hours
        }

    def get_state(self) -> dict:
        """
        Get the current state of the SMR.

        Returns
        -------
        dict
            Current state including power output, status, and cumulative metrics
        """
        return {
            'current_power_output_MW': self.current_power_output_MW,
            'is_online': self.is_online,
            'load_fraction': self.current_power_output_MW / self.rated_power_MW,
            'total_fuel_consumed_kg': self.total_fuel_consumed_kg,
            'total_energy_generated_MWh': self.total_energy_generated_MWh,
            'startup_progress': self.startup_progress_hours / self.startup_time_hours if not self.is_online else 1.0,
            'rated_power_MW': self.rated_power_MW,
            'min_power_MW': self.min_power_MW,
            'max_power_MW': self.max_power_MW
        }

    def reset(self, initial_power_MW: float = 0.0, initial_status: bool = False):
        """
        Reset the SMR to initial conditions.

        Parameters
        ----------
        initial_power_MW : float
            Initial power output in MW (default: 0.0)
        initial_status : bool
            Initial operational status (default: False/offline)
        """
        self.current_power_output_MW = initial_power_MW if initial_status else 0.0
        self.is_online = initial_status
        self.startup_progress_hours = 0.0 if not initial_status else self.startup_time_hours
        self.total_fuel_consumed_kg = 0.0
        self.total_energy_generated_MWh = 0.0
        self.total_thermal_energy_MWh = 0.0

    def get_max_power_next_step(self, timestep_minutes: float) -> float:
        """
        Calculate maximum power achievable in next timestep given ramp constraints.

        Parameters
        ----------
        timestep_minutes : float
            Length of the timestep in minutes

        Returns
        -------
        float
            Maximum achievable power output in MW
        """
        if not self.is_online:
            return 0.0

        max_ramp_MW = self.ramp_rate_MW_per_min * timestep_minutes
        return min(self.current_power_output_MW + max_ramp_MW, self.max_power_MW)

    def get_min_power_next_step(self, timestep_minutes: float) -> float:
        """
        Calculate minimum power achievable in next timestep given ramp constraints.

        Parameters
        ----------
        timestep_minutes : float
            Length of the timestep in minutes

        Returns
        -------
        float
            Minimum achievable power output in MW
        """
        if not self.is_online:
            return 0.0

        max_ramp_MW = self.ramp_rate_MW_per_min * timestep_minutes
        return max(self.current_power_output_MW - max_ramp_MW, self.min_power_MW)

    def can_meet_demand(self, demand_MW: float, timestep_minutes: float) -> bool:
        """
        Check if SMR can meet specified demand in next timestep.

        Parameters
        ----------
        demand_MW : float
            Required power demand in MW
        timestep_minutes : float
            Length of the timestep in minutes

        Returns
        -------
        bool
            True if demand can be met, False otherwise
        """
        if not self.is_online:
            return demand_MW == 0

        max_achievable = self.get_max_power_next_step(timestep_minutes)
        min_achievable = self.get_min_power_next_step(timestep_minutes)

        return min_achievable <= demand_MW <= max_achievable

    def get_fuel_cost(self, fuel_price_per_kg: float) -> float:
        """
        Calculate fuel cost for total consumed fuel.

        Parameters
        ----------
        fuel_price_per_kg : float
            Price per kg of nuclear fuel

        Returns
        -------
        float
            Total fuel cost
        """
        return self.total_fuel_consumed_kg * fuel_price_per_kg

    def get_efficiency(self) -> float:
        """
        Get the thermal efficiency of the reactor.

        Returns
        -------
        float
            Thermal efficiency (electrical output / thermal power)
        """
        return self.thermal_efficiency

    def __repr__(self) -> str:
        """String representation of SMR state."""
        status = "ONLINE" if self.is_online else "OFFLINE"
        return (
            f"SMRModel(status={status}, "
            f"power={self.current_power_output_MW:.1f}/{self.rated_power_MW:.1f} MW, "
            f"load={self.current_power_output_MW/self.rated_power_MW*100:.1f}%, "
            f"total_energy={self.total_energy_generated_MWh:.1f} MWh)"
        )
