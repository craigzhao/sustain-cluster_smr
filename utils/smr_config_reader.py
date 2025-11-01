"""
SMR Configuration Reader

This module provides functionality to read Small Modular Reactor (SMR) configuration
from JSON files and expose parameters as class attributes.

Author: SMR Integration for SustainCluster
Date: 2025-11-01
"""

import os
import json
from typing import Optional, Dict, Any


class SMR_Config:
    """
    SMR configuration reader class.

    This class loads SMR configuration from a JSON file and provides
    easy access to all SMR parameters through class attributes.

    Parameters
    ----------
    smr_config_file : str
        Path to the SMR configuration JSON file
    override_params : dict, optional
        Dictionary of parameters to override from config file

    Attributes
    ----------
    rated_power_MW : float
        Maximum rated electrical power output in MW
    thermal_efficiency : float
        Electrical to thermal conversion efficiency
    ramp_rate_MW_per_min : float
        Maximum rate of power change in MW per minute
    min_load_fraction : float
        Minimum operational load as fraction of rated power
    max_load_fraction : float
        Maximum operational load as fraction of rated power
    startup_time_hours : float
        Time required for cold startup in hours
    fuel_energy_density_MWh_per_kg : float
        Energy density of nuclear fuel in MWh per kg
    burnup_fraction : float
        Fraction of fuel energy actually extracted
    initial_power_MW : float
        Initial power output in MW
    initial_status : bool
        Initial operational status
    """

    def __init__(
        self,
        smr_config_file: str = 'configs/dcs/smr_config.json',
        override_params: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize SMR configuration.

        Parameters
        ----------
        smr_config_file : str
            Path to the SMR configuration JSON file
        override_params : dict, optional
            Dictionary of parameters to override from config file
        """
        self.config_path = os.path.abspath(smr_config_file)

        # Load the JSON data from the configuration file
        self.config_data = self._load_config()

        # Set up configuration parameters
        self._setup_config()

        # Apply any overrides
        if override_params:
            self._apply_overrides(override_params)

    def _load_config(self) -> Dict[str, Any]:
        """
        Load the SMR configuration from the specified JSON file.

        Returns
        -------
        dict
            A dictionary containing the loaded configuration data

        Raises
        ------
        FileNotFoundError
            If the configuration file does not exist
        json.JSONDecodeError
            If the configuration file is not valid JSON
        """
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"SMR config file not found: {self.config_path}")

        with open(self.config_path, 'r') as file:
            return json.load(file)

    def _setup_config(self):
        """
        Parse configuration data and set up class attributes.
        """
        # SMR technical configuration
        smr = self.config_data.get('smr_configuration', {})
        self.rated_power_MW = smr.get('rated_power_MW', 300.0)
        self.thermal_efficiency = smr.get('thermal_efficiency', 0.33)
        self.ramp_rate_MW_per_min = smr.get('ramp_rate_MW_per_min', 5.0)
        self.min_load_fraction = smr.get('min_load_fraction', 0.2)
        self.max_load_fraction = smr.get('max_load_fraction', 1.0)
        self.startup_time_hours = smr.get('startup_time_hours', 24.0)
        self.fuel_energy_density_MWh_per_kg = smr.get('fuel_energy_density_MWh_per_kg', 24000.0)
        self.burnup_fraction = smr.get('burnup_fraction', 0.05)
        self.initial_power_MW = smr.get('initial_power_MW', 0.0)
        self.initial_status = smr.get('initial_status', False)

        # Operational parameters
        ops = self.config_data.get('operational_parameters', {})
        self.fuel_cost_per_kg = ops.get('fuel_cost_per_kg', 50000.0)
        self.operational_cost_per_MWh = ops.get('operational_cost_per_MWh', 10.0)
        self.maintenance_interval_hours = ops.get('maintenance_interval_hours', 8760)
        self.maintenance_duration_hours = ops.get('maintenance_duration_hours', 168)
        self.availability_factor = ops.get('availability_factor', 0.92)

        # Heat recovery configuration
        heat = self.config_data.get('heat_recovery', {})
        self.enable_heat_recovery = heat.get('enable_heat_recovery', True)
        self.heat_recovery_efficiency = heat.get('heat_recovery_efficiency', 0.65)
        self.heat_exchanger_approach_temp = heat.get('heat_exchanger_approach_temp', 5.0)
        self.district_heating_target_temp = heat.get('district_heating_target_temp', 90.0)

        # Safety parameters
        safety = self.config_data.get('safety_parameters', {})
        self.scram_threshold_temp = safety.get('scram_threshold_temp', 350.0)
        self.max_thermal_power_MW = safety.get('max_thermal_power_MW', 909.0)
        self.coolant_type = safety.get('coolant_type', 'light_water')
        self.containment_type = safety.get('containment_type', 'steel')

        # Description / metadata
        desc = self.config_data.get('description', {})
        self.model_type = desc.get('model_type', 'SMR-300')
        self.manufacturer = desc.get('manufacturer', 'Generic SMR Vendor')
        self.reactor_type = desc.get('reactor_type', 'PWR')
        self.coolant = desc.get('coolant', 'Light Water')
        self.moderator = desc.get('moderator', 'Light Water')
        self.design_life_years = desc.get('design_life_years', 60)
        self.refueling_interval_months = desc.get('refueling_interval_months', 24)

        # Derived parameters
        self.min_power_MW = self.rated_power_MW * self.min_load_fraction
        self.max_power_MW = self.rated_power_MW * self.max_load_fraction

    def _apply_overrides(self, override_params: Dict[str, Any]):
        """
        Apply parameter overrides.

        Parameters
        ----------
        override_params : dict
            Dictionary of parameters to override
        """
        for key, value in override_params.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                print(f"Warning: Override parameter '{key}' not found in SMR_Config")

    def get_smr_init_params(self) -> Dict[str, Any]:
        """
        Get parameters for initializing an SMRModel instance.

        Returns
        -------
        dict
            Dictionary of parameters suitable for SMRModel.__init__()
        """
        return {
            'rated_power_MW': self.rated_power_MW,
            'thermal_efficiency': self.thermal_efficiency,
            'ramp_rate_MW_per_min': self.ramp_rate_MW_per_min,
            'min_load_fraction': self.min_load_fraction,
            'max_load_fraction': self.max_load_fraction,
            'startup_time_hours': self.startup_time_hours,
            'fuel_energy_density_MWh_per_kg': self.fuel_energy_density_MWh_per_kg,
            'burnup_fraction': self.burnup_fraction,
            'initial_power_MW': self.initial_power_MW,
            'initial_status': self.initial_status
        }

    def get_operational_params(self) -> Dict[str, Any]:
        """
        Get operational cost parameters.

        Returns
        -------
        dict
            Dictionary of operational parameters
        """
        return {
            'fuel_cost_per_kg': self.fuel_cost_per_kg,
            'operational_cost_per_MWh': self.operational_cost_per_MWh,
            'maintenance_interval_hours': self.maintenance_interval_hours,
            'maintenance_duration_hours': self.maintenance_duration_hours,
            'availability_factor': self.availability_factor
        }

    def get_heat_recovery_params(self) -> Dict[str, Any]:
        """
        Get heat recovery parameters.

        Returns
        -------
        dict
            Dictionary of heat recovery parameters
        """
        return {
            'enable_heat_recovery': self.enable_heat_recovery,
            'heat_recovery_efficiency': self.heat_recovery_efficiency,
            'heat_exchanger_approach_temp': self.heat_exchanger_approach_temp,
            'district_heating_target_temp': self.district_heating_target_temp
        }

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert configuration to a dictionary.

        Returns
        -------
        dict
            Dictionary containing all configuration parameters
        """
        return {
            'smr_configuration': {
                'rated_power_MW': self.rated_power_MW,
                'thermal_efficiency': self.thermal_efficiency,
                'ramp_rate_MW_per_min': self.ramp_rate_MW_per_min,
                'min_load_fraction': self.min_load_fraction,
                'max_load_fraction': self.max_load_fraction,
                'startup_time_hours': self.startup_time_hours,
                'fuel_energy_density_MWh_per_kg': self.fuel_energy_density_MWh_per_kg,
                'burnup_fraction': self.burnup_fraction,
                'initial_power_MW': self.initial_power_MW,
                'initial_status': self.initial_status
            },
            'operational_parameters': self.get_operational_params(),
            'heat_recovery': self.get_heat_recovery_params(),
            'safety_parameters': {
                'scram_threshold_temp': self.scram_threshold_temp,
                'max_thermal_power_MW': self.max_thermal_power_MW,
                'coolant_type': self.coolant_type,
                'containment_type': self.containment_type
            },
            'description': {
                'model_type': self.model_type,
                'manufacturer': self.manufacturer,
                'reactor_type': self.reactor_type,
                'coolant': self.coolant,
                'moderator': self.moderator,
                'design_life_years': self.design_life_years,
                'refueling_interval_months': self.refueling_interval_months
            }
        }

    def __repr__(self) -> str:
        """String representation of SMR configuration."""
        return (
            f"SMR_Config("
            f"model={self.model_type}, "
            f"rated_power={self.rated_power_MW}MW, "
            f"efficiency={self.thermal_efficiency:.1%}, "
            f"ramp_rate={self.ramp_rate_MW_per_min}MW/min)"
        )


# Convenience function for creating SMR config
def create_smr_config(
    smr_config_file: str = 'configs/dcs/smr_config.json',
    **override_params
) -> SMR_Config:
    """
    Create an SMR_Config instance with optional parameter overrides.

    Parameters
    ----------
    smr_config_file : str
        Path to the SMR configuration JSON file
    **override_params
        Keyword arguments to override config file parameters

    Returns
    -------
    SMR_Config
        Configured SMR_Config instance

    Examples
    --------
    >>> config = create_smr_config(rated_power_MW=500)
    >>> config.rated_power_MW
    500.0
    """
    return SMR_Config(smr_config_file, override_params=override_params)
