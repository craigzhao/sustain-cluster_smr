# SMR Integration for SustainCluster

## Overview

This document describes the integration of a **Small Modular Reactor (SMR)** dynamic model into the SustainCluster datacenter environment. SMRs provide low-carbon, reliable baseload power for datacenters, reducing reliance on grid electricity and associated carbon emissions.

## Features

The SMR integration provides:

- **Dynamic power output control** with realistic ramp rate constraints
- **Thermal efficiency modeling** with waste heat recovery potential
- **Fuel consumption tracking** for operational cost analysis
- **Startup/shutdown dynamics** with configurable startup times
- **Load following capabilities** within operational constraints
- **Gym-compatible environment** for reinforcement learning applications

## Architecture

### Core Components

1. **SMRModel** (`envs/sustaindc/smr_model.py`)
   - Core SMR physics and dynamics
   - Power output control with ramp constraints
   - Fuel consumption and thermal efficiency
   - Operational state management

2. **SMREnvFwd** (`envs/sustaindc/smr_env.py`)
   - Gymnasium environment wrapper
   - RL-compatible interface
   - Carbon intensity integration
   - Observation and action spaces

3. **SMR_Config** (`utils/smr_config_reader.py`)
   - Configuration file reader
   - Parameter validation
   - Override capabilities

4. **Configuration Files**
   - `configs/dcs/smr_config.json` - SMR parameters
   - `configs/env/datacenters.yaml` - Per-DC SMR settings

## SMR Model Specifications

### Default Parameters

| Parameter | Default Value | Description |
|-----------|--------------|-------------|
| Rated Power | 300 MW | Maximum electrical output |
| Thermal Efficiency | 33% | Electrical/thermal conversion |
| Ramp Rate | 5 MW/min | Maximum power change rate |
| Min Load Fraction | 20% | Minimum operational load |
| Max Load Fraction | 100% | Maximum operational load |
| Startup Time | 24 hours | Cold startup duration |
| Fuel Energy Density | 24,000 MWh/kg | Enriched uranium energy |
| Burnup Fraction | 5% | Fuel utilization efficiency |

### Operational Characteristics

**Startup Sequence:**
- Cold startup requires ~24 hours
- No power output during startup
- Startup progress tracked continuously

**Ramping Behavior:**
- Maximum ramp rate: 5 MW/min (configurable)
- Ramp up and ramp down symmetrical
- Constraints enforced at each timestep

**Load Constraints:**
- Minimum load: 20% of rated power (60 MW for 300 MW reactor)
- Maximum load: 100% of rated power (300 MW)
- Cannot operate below minimum load

**Thermal Characteristics:**
- Thermal efficiency: 33% (electrical output / thermal power)
- Waste heat available for recovery: ~67% of thermal power
- Heat output calculated continuously

## Usage

### Creating an SMR Environment

```python
from utils.make_envs import make_smr_env

# Create SMR environment
smr_env = make_smr_env(
    month=1,
    smr_rated_power_MW=300.0,
    smr_ramp_rate_MW_per_min=5.0,
    smr_min_load_fraction=0.2,
    smr_thermal_efficiency=0.33,
    max_dc_pw_MW=250.0,
    dcload_max=250.0,
    dcload_min=50.0,
    timestep_minutes=15.0,
    discrete_actions=True,
    num_discrete_levels=11,
)

# Reset environment
obs, info = smr_env.reset()

# Run simulation
for step in range(100):
    # Set datacenter load
    smr_env.set_dcload(dc_load_MW)

    # Set carbon intensity
    smr_env.update_ci(ci_current, ci_forecast)

    # Choose action (0-10 for discrete, representing 0%-100% power)
    action = 5  # 50% power

    # Step environment
    obs, reward, done, truncated, info = smr_env.step(action)

    print(f"SMR Power: {info['smr_actual_power_MW']:.1f} MW")
    print(f"Grid Power: {info['smr_grid_power_MW']:.1f} MW")
    print(f"CO2 Emissions: {info['smr_CO2_emissions_kg']:.1f} kg")
```

### Using SMR Model Directly

```python
from envs.sustaindc.smr_model import SMRModel

# Create SMR model
smr = SMRModel(
    rated_power_MW=300.0,
    thermal_efficiency=0.33,
    ramp_rate_MW_per_min=5.0,
    min_load_fraction=0.2,
)

# Update SMR state
result = smr.update(
    target_power_MW=200.0,
    timestep_minutes=15.0
)

# Access results
print(f"Electrical Power: {result['electrical_power_MW']:.1f} MW")
print(f"Thermal Power: {result['thermal_power_MW']:.1f} MW")
print(f"Heat Available: {result['heat_available_MW']:.1f} MW")
print(f"Fuel Consumed: {result['fuel_consumed_kg']:.6f} kg")
print(f"Online: {result['is_online']}")
```

### Configuration via YAML

Add SMR configuration to datacenter definition in `configs/env/datacenters.yaml`:

```yaml
datacenters:
  - dc_id: 1
    location: "US-CAL-CISO"
    total_cores: 50000
    total_gpus: 1000
    total_mem: 80000
    dc_config_file: "configs/dcs/dc_config.json"

    # SMR Configuration
    use_smr: true
    smr_config_file: "configs/dcs/smr_config.json"
    smr_rated_power_MW: 300.0
```

### Configuration via JSON

Create or modify `configs/dcs/smr_config.json`:

```json
{
  "smr_configuration": {
    "rated_power_MW": 300.0,
    "thermal_efficiency": 0.33,
    "ramp_rate_MW_per_min": 5.0,
    "min_load_fraction": 0.2,
    "max_load_fraction": 1.0,
    "startup_time_hours": 24.0
  },
  "operational_parameters": {
    "fuel_cost_per_kg": 50000.0,
    "operational_cost_per_MWh": 10.0
  },
  "heat_recovery": {
    "enable_heat_recovery": true,
    "heat_recovery_efficiency": 0.65
  }
}
```

## Examples

### Basic Test

Run the basic SMR model test:

```bash
python examples/test_smr_basic.py
```

This demonstrates:
- SMR startup sequence
- Ramp rate constraints
- Load following capability
- Fuel consumption tracking

### Full Integration Test

Run the full SMR environment test with visualization:

```bash
python examples/test_smr_integration.py
```

This demonstrates:
- SMR + Grid power management
- Carbon emission reduction
- Energy source optimization
- Performance visualization

## Key Information

### Observation Space

The SMR environment provides the following observations (normalized to [-1, 1]):

1. Datacenter load (MW)
2. SMR power output (MW)
3. SMR load fraction (0-1)
4. SMR operational status (0/1)
5. SMR startup progress (0-1)
6. Cumulative fuel consumed (kg)
7. Current carbon intensity (gCO2/kWh)
8. Future carbon intensity forecast (n_fwd_steps values)

### Action Space

**Discrete Actions (default):**
- 11 discrete levels (0-10)
- Each level represents 0%, 10%, 20%, ..., 100% of rated power
- Example: Action 5 → 150 MW for 300 MW reactor

**Continuous Actions (optional):**
- Single continuous value in [0, 1]
- Represents fraction of rated power
- Example: 0.5 → 150 MW for 300 MW reactor

### Info Dictionary

Each step returns an info dictionary with:

```python
{
    'smr_action': int,                    # Action taken
    'smr_target_power_MW': float,         # Target power setpoint
    'smr_actual_power_MW': float,         # Actual power output
    'smr_grid_power_MW': float,           # Grid power needed
    'smr_fuel_consumed_kg': float,        # Fuel consumed this step
    'smr_total_fuel_kg': float,           # Total fuel consumed
    'smr_is_online': bool,                # Operational status
    'smr_load_fraction': float,           # Load fraction (0-1)
    'smr_startup_progress': float,        # Startup progress (0-1)
    'smr_heat_available_MW': float,       # Waste heat available
    'smr_CO2_emissions_kg': float,        # CO2 from grid this step
    'smr_total_CO2_kg': float,            # Total CO2 from grid
    'smr_grid_energy_MWh': float,         # Grid energy this step
    'smr_smr_energy_MWh': float,          # SMR energy this step
    'smr_fuel_cost': float,               # Fuel cost this step
    'smr_operational_cost': float,        # Operational cost this step
    'smr_total_cost': float,              # Total cost this step
}
```

## Benefits

1. **Carbon Reduction**: SMR provides zero-carbon electricity, reducing grid carbon emissions
2. **Cost Optimization**: Balance between SMR operational costs and grid electricity prices
3. **Reliability**: Baseload power independent of weather conditions
4. **Heat Recovery**: Waste heat can be used for district heating or other applications
5. **Load Following**: SMR can adjust output to match datacenter demand variations

## Limitations

1. **Startup Time**: 24-hour cold startup delay limits responsiveness
2. **Minimum Load**: Cannot operate below 20% capacity
3. **Ramp Constraints**: Limited power change rate (5 MW/min default)
4. **Capital Cost**: Not modeled in current implementation (focus on operational costs)

## Performance Metrics

From basic test (100 steps @ 15 min):

- **Total Energy Generated**: 488.75 MWh
- **Fuel Consumption**: 1.2342 kg
- **Fuel Rate**: 0.002525 kg/MWh
- **Startup Time**: ~23.8 hours
- **Load Following**: Successfully tracked 10-step varying load pattern

## Future Enhancements

Potential extensions to the SMR integration:

1. **Multiple SMR Units**: Support for multiple reactors with coordinated control
2. **Maintenance Scheduling**: Planned and unplanned outages
3. **Fuel Cycle Management**: Refueling intervals and inventory tracking
4. **Advanced Heat Recovery**: Integration with datacenter HVAC systems
5. **Safety Systems**: Automatic shutdown triggers and safety margins
6. **Economic Models**: Capital costs, financing, and lifecycle analysis
7. **Grid Integration**: Reactive power, frequency regulation, ancillary services

## References

- SMR Technology: https://www.iaea.org/topics/small-modular-reactors
- Nuclear Efficiency: Typical PWR thermal efficiency ~33%
- Ramp Rates: Based on modern nuclear plant capabilities
- Fuel Characteristics: Enriched uranium energy density

## Support

For questions or issues related to SMR integration:

1. Check the example scripts in `examples/`
2. Review the source code documentation in `envs/sustaindc/smr_model.py`
3. Verify configuration in `configs/dcs/smr_config.json`

## License

This SMR integration follows the same license as the SustainCluster project.

---

**Last Updated**: 2025-11-01
**Version**: 1.0
**Author**: SMR Integration for SustainCluster
