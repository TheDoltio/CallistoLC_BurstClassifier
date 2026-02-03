import glob
import numpy as np
import matplotlib.pyplot as plt

from astropy.io import fits
from scipy.signal import savgol_filter
from statsmodels.nonparametric.smoothers_lowess import lowess

burst = glob.glob('../data/*.fit*')
FREQS = [50, 55, 60, 65, 70, 75, 80, 85]

def read_fits(file_path):
    with fits.open(file_path) as hdul:
        data = hdul[0].data
        freqs = hdul[1].data["Frequency"][0]
    return data, freqs

def find_channel(freqs, target):
    for i, f in enumerate(freqs):
        if f <= target:
            return i
    raise ValueError("Frecuencia no encontrada.")

for b in burst:
    for FREQ in FREQS:
        data, freqs = read_fits(b)

        N = data.shape[1]
        t_minutes = np.linspace(0, 15, N)

        ch = find_channel(freqs, FREQ)
        y = data[ch, :]
        y_smooth = savgol_filter(y, 51, 3)
        
        frac = 0.05
        loess_fit = lowess(y_smooth, t_minutes, frac=frac, return_sorted=False)

        plt.plot(t_minutes, loess_fit-np.median(y_smooth), '--', label=f"LOESS {FREQ}MHz", linewidth=2)

plt.xlabel("Time [min]")
plt.legend()
plt.tight_layout()
plt.show()


