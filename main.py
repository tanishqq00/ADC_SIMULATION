import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 1. Configuration Matrix (Choose your target resolution)
ADC_BITS = 16          # Change to 20 to test 20-bit precision levels
V_REF = 3.3            # System Microcontroller reference ceiling

# Compute boundary constraints
MAX_DIGITAL_CODE = (2**ADC_BITS) - 1
VOLTAGE_PER_LSB = V_REF / MAX_DIGITAL_CODE

print(f"--- {ADC_BITS}-Bit ADC Simulation Settings ---")
print(f"Total Available Resolution Steps: {2**ADC_BITS}")
print(f"Voltage Step Resolution (1 LSB): {VOLTAGE_PER_LSB * 1e6:.3f} uV\n")

# 2. Ingest the data exported from LTspice
# Read the time and voltage columns, ignoring standard metadata rows if any
time_axis = []
voltage_axis = []

with open('analogtodigi.txt', 'r') as file:
    for line in file:
        # Clean up spacing anomalies and isolate values
        parts = line.strip().split()
        if len(parts) == 2:
            try:
                t = float(parts[0])
                v = float(parts[1])
                time_axis.append(t)
                voltage_axis.append(v)
            except ValueError:
                # Catches text header headers if present
                continue

# Convert data sets to numpy tracking arrays
time_arr = np.array(time_axis)
volt_arr = np.array(voltage_axis)

# 3. Simulate Quantization (The Hardware Handshake)
# Map the analog float arrays to precise discrete digital register integers
raw_digital_counts = np.floor((volt_arr / V_REF) * MAX_DIGITAL_CODE).astype(int)

# Enforce hardware boundary clamping (safety guardrail against rail clipping)
raw_digital_counts = np.clip(raw_digital_counts, 0, MAX_DIGITAL_CODE)

# 4. Decode Phase: Simulate Microcontroller Floating Math
# This mimics what your C++ variable calculation yields inside the firmware main loop
reconstructed_voltages = (raw_digital_counts / MAX_DIGITAL_CODE) * V_REF

# 5. Diagnostic Output Reports
print("--- Captured Sample Snippets ---")
for i in range(15, 25):
    print(f"Time: {time_arr[i]*1000:6.3f}ms | Analog In: {volt_arr[i]:.5f}V | "
          f"Digital Code: {raw_digital_counts[i]:5d} | Translated Loop Volts: {reconstructed_voltages[i]:.5f}V")


plt.figure(1, figsize=(10, 4))
plt.plot(time_arr * 1000, volt_arr, label='Raw LTspice Analog Trace', color='#ff5500', linewidth=2)
plt.title('Captured Analog Frontend Signal')
plt.xlabel('Time Duration (ms)')
plt.ylabel('Voltage Potential (V)')
plt.xlim(0, 30)  # Zooming into 0-30ms to see the smooth curve clearly
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(loc='upper right')
plt.savefig('analog_signal_pure.png', dpi=300)


plt.figure(2, figsize=(10, 4))
# Using 'step' instead of 'plot' makes it look like a true digital staircase!
plt.step(time_arr * 1000, raw_digital_counts, label='Discrete Digital Codes', color='#0044cc', where='mid')
plt.title(f'Microcontroller Register Representation ({ADC_BITS}-Bit)')
plt.xlabel('Time Duration (ms)')
plt.ylabel('Digital Register Value (Counts)')
plt.xlim(0, 30)  # Zooming into the same window to compare steps
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(loc='upper right')
plt.savefig('digital_quantized_steps.png', dpi=300)

print("Both images successfully split and saved separately!")