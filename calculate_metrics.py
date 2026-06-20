import numpy as np
import matplotlib
matplotlib.use('Agg')   # Safe backend for VS Code / Windows
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq



FILE_NAME = "analogtodigi.txt"

time_axis = []
voltage_axis = []

try:
    with open(FILE_NAME, 'r') as file:

        for line in file:

            parts = line.strip().split()

            if len(parts) == 2:

                try:
                    t = float(parts[0])
                    v = float(parts[1])

                    time_axis.append(t)
                    voltage_axis.append(v)

                except ValueError:
                    continue

except FileNotFoundError:
    print(f"ERROR: {FILE_NAME} not found.")
    exit()

time_arr = np.array(time_axis)
volt_arr = np.array(voltage_axis)

if len(time_arr) == 0:
    print("ERROR: No valid data loaded.")
    exit()

print(f"Loaded {len(time_arr)} LTspice samples")



fs_fixed = 100000.0      # 100 kHz sampling frequency
dt = 1.0 / fs_fixed

t_uniform = np.arange(
    time_arr[0],
    time_arr[-1],
    dt
)

volt_uniform = np.interp(
    t_uniform,
    time_arr,
    volt_arr
)

print(f"Uniformly resampled to {len(t_uniform)} samples")
print(f"Sampling Frequency = {fs_fixed/1000:.1f} kHz")



ADC_BITS = 16
V_REF = 3.3

MAX_CODE = (2**ADC_BITS) - 1

# Remove NaN/Inf corruption
volt_uniform = np.nan_to_num(
    volt_uniform,
    nan=0.0,
    posinf=V_REF,
    neginf=0.0
)

# Clip to ADC input range
volt_clipped = np.clip(
    volt_uniform,
    0,
    V_REF
)

# ADC quantization
digital_counts = np.round(
    (volt_clipped / V_REF) * MAX_CODE
).astype(np.int32)

adc_resolution = V_REF / MAX_CODE

print(f"ADC Resolution = {adc_resolution:.3e} V/LSB")



N_total = len(digital_counts)


settle_cutoff = int(0.1 * N_total)

clean_counts = digital_counts[settle_cutoff:]
t_clean = t_uniform[settle_cutoff:]

N_clean = len(clean_counts)

print(f"Steady-state samples = {N_clean}")



reconstructed_voltage = (
    clean_counts / MAX_CODE
) * V_REF

# Remove DC offset
signal_ac = reconstructed_voltage - np.mean(reconstructed_voltage)



window = np.hanning(N_clean)

windowed_signal = signal_ac * window

# Coherent gain correction
coherent_gain = np.mean(window)



yf = fft(windowed_signal)

xf = fftfreq(N_clean, dt)

# Keep only positive frequencies
half = N_clean // 2

xf = xf[:half]

yf = yf[:half]

# Proper FFT normalization
magnitude = (
    2.0 / (N_clean * coherent_gain)
) * np.abs(yf)

# Prevent log(0)
magnitude_dbfs = 20 * np.log10(
    magnitude + 1e-15
)



peak_idx = np.argmax(magnitude[1:]) + 1

signal_freq = xf[peak_idx]

print(f"Detected Fundamental = {signal_freq:.2f} Hz")



bin_width = 3

start_bin = max(
    1,
    peak_idx - bin_width
)

end_bin = min(
    len(magnitude),
    peak_idx + bin_width + 1
)

signal_power = np.sum(
    magnitude[start_bin:end_bin] ** 2
)


total_power = np.sum(
    magnitude[1:] ** 2
)

noise_distortion_power = (
    total_power - signal_power
)

if noise_distortion_power <= 0:
    noise_distortion_power = 1e-15


sinad = 10 * np.log10(
    signal_power / noise_distortion_power
)

enob = (
    sinad - 1.76
) / 6.02



print("\n--- Corrected Steady-State Diagnostic Report ---")

print(f"Steady-State Samples Analyzed: {N_clean}")

print(
    f"Detected Peak Fundamental Frequency: "
    f"{signal_freq:.2f} Hz"
)

print(
    f"Calculated SINAD: "
    f"{sinad:.2f} dB"
)

print(
    f"Effective Number of Bits (ENOB): "
    f"{enob:.2f} Bits"
)



plt.figure(figsize=(10, 5))

samples_to_plot = 3000

plt.plot(
    t_clean[:samples_to_plot],
    reconstructed_voltage[:samples_to_plot],
    linewidth=1.2
)

plt.title("Quantized ADC Output Waveform")

plt.xlabel("Time (s)")
plt.ylabel("Voltage (V)")

plt.grid(
    True,
    linestyle=':'
)

plt.tight_layout()

plt.savefig(
    "quantized_output.png",
    dpi=300
)



plt.figure(figsize=(10, 5))

plt.plot(
    xf,
    magnitude_dbfs,
    linewidth=1.2
)

plt.title("Corrected Frequency Spectrum")

plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude (dBFS)")

plt.xlim(0, 5000)
plt.ylim(-140, 10)

plt.grid(
    True,
    which='both',
    linestyle=':'
)

plt.tight_layout()

plt.savefig(
    "frequency_spectrum_fft.png",
    dpi=300
)

print("\nPlots saved:")
print("1. quantized_output.png")
print("2. frequency_spectrum_fft.png")