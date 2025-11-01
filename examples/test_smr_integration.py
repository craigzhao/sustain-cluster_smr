"""
Example script demonstrating SMR (Small Modular Reactor) integration.

This script shows how to:
1. Create an SMR environment
2. Run a simple control loop
3. Monitor power output, fuel consumption, and carbon emissions
4. Visualize SMR performance

Author: SMR Integration for SustainCluster
Date: 2025-11-01
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import matplotlib.pyplot as plt
from utils.make_envs import make_smr_env


def simple_smr_test():
    """Run a simple test of the SMR environment."""

    print("=" * 80)
    print("SMR Integration Test")
    print("=" * 80)

    # Create SMR environment
    print("\n1. Creating SMR environment...")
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
        n_fwd_steps=12,
        discrete_actions=True,
        num_discrete_levels=11,
    )
    print(f"   SMR environment created: {smr_env}")

    # Reset environment
    print("\n2. Resetting environment...")
    obs, info = smr_env.reset()
    print(f"   Initial observation shape: {obs.shape}")
    print(f"   Action space: {smr_env.action_space}")

    # Simulation parameters
    num_steps = 200  # ~50 hours at 15-min timesteps

    # Storage for results
    results = {
        'timestep': [],
        'dc_load_MW': [],
        'smr_power_MW': [],
        'grid_power_MW': [],
        'smr_load_fraction': [],
        'fuel_consumed_kg': [],
        'co2_emissions_kg': [],
        'is_online': [],
    }

    print("\n3. Running simulation...")
    print("   Timestep | DC Load | SMR Power | Grid Power | Load % | Online | CO2 (kg)")
    print("   " + "-" * 78)

    # Simulate varying datacenter load
    for step in range(num_steps):
        # Create varying DC load pattern (daily cycle)
        hour_of_day = (step * 0.25) % 24  # 15-min timesteps
        base_load = 150.0  # MW
        variation = 50.0 * np.sin(2 * np.pi * hour_of_day / 24)
        dc_load = base_load + variation

        # Set datacenter load
        smr_env.set_dcload(dc_load)

        # Set carbon intensity (varying with time of day)
        ci = 300 + 200 * np.sin(2 * np.pi * hour_of_day / 24)  # gCO2/kWh
        ci_forecast = np.array([ci] * smr_env.n_fwd_steps)
        smr_env.update_ci(ci, ci_forecast)

        # Choose action based on simple policy:
        # Try to match DC load with SMR power
        target_fraction = min(1.0, dc_load / smr_env.smr_rated_power_MW)
        action = int(target_fraction * (smr_env.num_discrete_levels - 1))

        # Take step
        obs, reward, done, truncated, info = smr_env.step(action)

        # Store results
        results['timestep'].append(step)
        results['dc_load_MW'].append(dc_load)
        results['smr_power_MW'].append(info['smr_actual_power_MW'])
        results['grid_power_MW'].append(info['smr_grid_power_MW'])
        results['smr_load_fraction'].append(info['smr_load_fraction'])
        results['fuel_consumed_kg'].append(info['smr_fuel_consumed_kg'])
        results['co2_emissions_kg'].append(info['smr_CO2_emissions_kg'])
        results['is_online'].append(info['smr_is_online'])

        # Print every 10 steps
        if step % 10 == 0 or step < 5:
            status = "ONLINE" if info['smr_is_online'] else "OFFLINE"
            print(f"   {step:4d}     | {dc_load:7.1f} | {info['smr_actual_power_MW']:9.1f} | "
                  f"{info['smr_grid_power_MW']:10.1f} | {info['smr_load_fraction']*100:5.1f}% | "
                  f"{status:7s} | {info['smr_CO2_emissions_kg']:8.2f}")

    print("\n4. Simulation complete!")

    # Calculate summary statistics
    total_smr_energy = sum([results['smr_power_MW'][i] * 0.25
                            for i in range(len(results['smr_power_MW']))])  # 15 min = 0.25 hr
    total_grid_energy = sum([results['grid_power_MW'][i] * 0.25
                             for i in range(len(results['grid_power_MW']))])
    total_energy = total_smr_energy + total_grid_energy
    total_fuel = sum(results['fuel_consumed_kg'])
    total_co2 = sum(results['co2_emissions_kg'])

    smr_fraction = total_smr_energy / total_energy if total_energy > 0 else 0

    print("\n5. Summary Statistics:")
    print(f"   Total SMR Energy:        {total_smr_energy:,.1f} MWh")
    print(f"   Total Grid Energy:       {total_grid_energy:,.1f} MWh")
    print(f"   SMR Energy Fraction:     {smr_fraction*100:.1f}%")
    print(f"   Total Fuel Consumed:     {total_fuel:.4f} kg")
    print(f"   Total CO2 Emissions:     {total_co2:,.1f} kg")
    print(f"   Avg CO2 Intensity:       {total_co2/total_energy if total_energy > 0 else 0:.1f} kgCO2/MWh")

    # Plot results
    print("\n6. Generating plots...")
    plot_results(results)
    print("   Plots saved to 'smr_test_results.png'")

    print("\n" + "=" * 80)
    print("Test completed successfully!")
    print("=" * 80)


def plot_results(results):
    """Plot SMR performance results."""

    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    fig.suptitle('SMR Integration Test Results', fontsize=16, fontweight='bold')

    timesteps = results['timestep']
    hours = [t * 0.25 for t in timesteps]  # Convert to hours

    # Plot 1: Power flows
    ax = axes[0, 0]
    ax.plot(hours, results['dc_load_MW'], label='DC Load', linewidth=2, color='black')
    ax.plot(hours, results['smr_power_MW'], label='SMR Power', linewidth=2, color='green')
    ax.plot(hours, results['grid_power_MW'], label='Grid Power', linewidth=2, color='red', alpha=0.7)
    ax.set_xlabel('Time (hours)')
    ax.set_ylabel('Power (MW)')
    ax.set_title('Power Flows')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 2: SMR load fraction
    ax = axes[0, 1]
    ax.plot(hours, [f * 100 for f in results['smr_load_fraction']],
            linewidth=2, color='blue')
    ax.axhline(y=20, color='r', linestyle='--', label='Min Load (20%)', alpha=0.5)
    ax.axhline(y=100, color='g', linestyle='--', label='Max Load (100%)', alpha=0.5)
    ax.set_xlabel('Time (hours)')
    ax.set_ylabel('SMR Load Fraction (%)')
    ax.set_title('SMR Load Fraction')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 110])

    # Plot 3: Cumulative fuel consumption
    ax = axes[1, 0]
    cumulative_fuel = np.cumsum(results['fuel_consumed_kg'])
    ax.plot(hours, cumulative_fuel, linewidth=2, color='orange')
    ax.set_xlabel('Time (hours)')
    ax.set_ylabel('Cumulative Fuel (kg)')
    ax.set_title('Fuel Consumption')
    ax.grid(True, alpha=0.3)

    # Plot 4: Cumulative CO2 emissions
    ax = axes[1, 1]
    cumulative_co2 = np.cumsum(results['co2_emissions_kg'])
    ax.plot(hours, [c / 1000 for c in cumulative_co2], linewidth=2, color='red')
    ax.set_xlabel('Time (hours)')
    ax.set_ylabel('Cumulative CO2 (tonnes)')
    ax.set_title('CO2 Emissions (from grid only)')
    ax.grid(True, alpha=0.3)

    # Plot 5: Energy sources stacked area
    ax = axes[2, 0]
    smr_energy = [p * 0.25 for p in results['smr_power_MW']]  # Convert to MWh
    grid_energy = [p * 0.25 for p in results['grid_power_MW']]

    cumulative_smr = np.cumsum(smr_energy)
    cumulative_grid = np.cumsum(grid_energy)

    ax.fill_between(hours, 0, cumulative_smr, label='SMR Energy', color='green', alpha=0.7)
    ax.fill_between(hours, cumulative_smr, cumulative_smr + cumulative_grid,
                    label='Grid Energy', color='red', alpha=0.7)
    ax.set_xlabel('Time (hours)')
    ax.set_ylabel('Cumulative Energy (MWh)')
    ax.set_title('Energy Sources (Stacked)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 6: SMR operational status
    ax = axes[2, 1]
    ax.fill_between(hours, 0, results['is_online'],
                    label='SMR Online', color='green', alpha=0.5, step='post')
    ax.set_xlabel('Time (hours)')
    ax.set_ylabel('Operational Status')
    ax.set_title('SMR Operational Status')
    ax.set_ylim([-0.1, 1.1])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['Offline', 'Online'])
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('smr_test_results.png', dpi=150, bbox_inches='tight')
    print("   Plot saved as: smr_test_results.png")


if __name__ == "__main__":
    # Run the test
    simple_smr_test()
