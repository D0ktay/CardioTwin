"""
CircAdapt Installation Test
===========================

This script verifies that CircAdapt really works. It loads the
VanOsta2024 model (a ready-made heart-vessel-valve-circulation system),
simulates a heartbeat and plots the left ventricle (the heart's main
chamber that pumps blood to the body) pressure/volume curve.

This is a COMPLETELY different engine from your PK/PD model -- here what
is simulated is how a real heart contracts mechanically, when the valves
open and close, and how blood pressure is generated.
"""

import matplotlib.pyplot as plt
from circadapt import VanOsta2024

print("Loading the VanOsta2024 model...")
model = VanOsta2024()

print("Running the model (a few heartbeats until it reaches a stable state)...")
model.run(stable=True)

print("Simulation finished, plotting the results...")

# Time axis (we convert seconds -> milliseconds so that it is easier to read)
t = model['Solver']['t'] * 1e3

# Left ventricle (LV) pressure (we convert Pa -> mmHg: 1 mmHg = 133.322 Pa)
lv_pressure = model['Cavity']['p'][:, 'cLv'] / 133.322

# Left ventricle volume (we convert m^3 -> mL)
lv_volume = model['Cavity']['V'][:, 'cLv'] * 1e6

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(t, lv_pressure, color="crimson")
axes[0].set_xlabel("Time (ms)")
axes[0].set_ylabel("Left ventricular pressure (mmHg)")
axes[0].set_title("Left Ventricular Pressure — Single Heartbeat")

axes[1].plot(lv_volume, lv_pressure, color="navy")
axes[1].set_xlabel("Left ventricular volume (mL)")
axes[1].set_ylabel("Left ventricular pressure (mmHg)")
axes[1].set_title("Pressure-Volume Relationship (PV Loop)\nThe famous plot from cardiology textbooks")

plt.tight_layout()
plt.savefig("circadapt_test_sonucu.png", dpi=150)
print("\nSUCCESS! Plot saved: circadapt_test_sonucu.png")
print(f"Maximum LV pressure: {lv_pressure.max():.1f} mmHg (normal range: 100-140)")
print(f"Maximum LV volume: {lv_volume.max():.1f} mL (normal range: 100-150)")
