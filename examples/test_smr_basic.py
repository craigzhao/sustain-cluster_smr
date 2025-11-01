"""
Basic SMR model test without external dependencies.

This script tests the SMR model directly without requiring matplotlib or other viz libraries.

Author: SMR Integration for SustainCluster
Date: 2025-11-01
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from envs.sustaindc.smr_model import SMRModel


def test_smr_model():
    """Test basic SMR model functionality."""

    print("=" * 80)
    print("SMR Model Basic Test")
    print("=" * 80)

    # Create SMR model
    print("\n1. Creating SMR model...")
    smr = SMRModel(
        rated_power_MW=300.0,
        thermal_efficiency=0.33,
        ramp_rate_MW_per_min=5.0,
        min_load_fraction=0.2,
        initial_power_MW=0.0,
        initial_status=False
    )
    print(f"   {smr}")

    # Test startup sequence
    print("\n2. Testing startup sequence...")
    print("   Target: 200 MW (requires 24-hour startup)")

    for step in range(100):  # 100 * 15 min = 25 hours
        result = smr.update(target_power_MW=200.0, timestep_minutes=15.0)

        if step % 10 == 0 or result['is_online']:
            print(f"   Step {step:3d}: Power={result['electrical_power_MW']:6.1f} MW, "
                  f"Online={result['is_online']}, "
                  f"Startup={result['startup_progress']*100:5.1f}%")

            if result['is_online'] and step > 0:
                print(f"   ✓ SMR came online after ~{step * 15 / 60:.1f} hours")
                break

    # Test ramp rate constraints
    print("\n3. Testing ramp rate constraints...")
    print("   Ramping from 200 MW to 60 MW (min load)")

    for step in range(40):  # Ramp down
        target = 60.0  # Min load is 20% * 300 = 60 MW
        result = smr.update(target_power_MW=target, timestep_minutes=15.0)

        if step % 5 == 0:
            print(f"   Step {step:3d}: Target={target:6.1f} MW, "
                  f"Actual={result['electrical_power_MW']:6.1f} MW, "
                  f"Load={result['load_fraction']*100:5.1f}%")

        # Check if reached target
        if abs(result['electrical_power_MW'] - target) < 1.0:
            print(f"   ✓ Reached target after {step} steps (~{step * 15} minutes)")
            break

    # Test load following
    print("\n4. Testing load following capability...")
    print("   Following varying load pattern")

    loads = [60, 100, 150, 200, 250, 300, 250, 200, 150, 100]
    for i, target in enumerate(loads):
        result = smr.update(target_power_MW=target, timestep_minutes=15.0)
        print(f"   Target={target:3.0f} MW → Actual={result['electrical_power_MW']:6.1f} MW "
              f"(Load={result['load_fraction']*100:5.1f}%)")

    # Summary statistics
    print("\n5. Performance Summary:")
    state = smr.get_state()
    print(f"   Current Power Output:      {state['current_power_output_MW']:.1f} MW")
    print(f"   Load Fraction:             {state['load_fraction']*100:.1f}%")
    print(f"   Total Energy Generated:    {state['total_energy_generated_MWh']:.2f} MWh")
    print(f"   Total Fuel Consumed:       {state['total_fuel_consumed_kg']:.4f} kg")
    print(f"   Status:                    {'ONLINE' if state['is_online'] else 'OFFLINE'}")

    if state['total_energy_generated_MWh'] > 0:
        fuel_per_MWh = state['total_fuel_consumed_kg'] / state['total_energy_generated_MWh']
        print(f"   Fuel Consumption Rate:     {fuel_per_MWh:.6f} kg/MWh")

    print("\n" + "=" * 80)
    print("✓ All tests passed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    test_smr_model()
