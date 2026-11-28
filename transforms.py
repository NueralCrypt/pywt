import numpy as np
from scipy.signal import correlate

def upsample(x, factor=2):
    """Upsamples a signal by repeating values."""
    return np.kron(x, np.ones(factor))

def downsample(x, factor=2):
    """Downsamples a signal by taking even indices."""
    return x[::factor]

def convolution(signal, filter):
    """Convolves a signal with a filter."""
    return correlate(signal, filter, mode="valid")

def dwt(signal, wavelet):
    """Performs 1-level Discrete Wavelet Transform (DWT)."""
    low_pass, high_pass = wavelet.get_filters()

    # Convolve with filters
    cA = convolution(signal, low_pass)  # Approximation coefficients
    cD = convolution(signal, high_pass)  # Detail coefficients

    # Downsample
    cA = downsample(cA)
    cD = downsample(cD)

    return cA, cD

def idwt(cA, cD, wavelet):
    """Performs Inverse Discrete Wavelet Transform (IDWT)."""
    low_pass, high_pass = wavelet.get_filters()

    # Upsample
    cA_up = upsample(cA)
    cD_up = upsample(cD)

    # Convolve with dual filters (for orthogonal wavelets)
    signal = np.zeros(len(cA_up) + len(low_pass) - 1)
    signal[:len(cA_up)] += cA_up * low_pass
    signal[-len(cD_up):] += cD_up * high_pass

    return signal

def wavedec(signal, wavelet, level=3):
    """Multi-level wavelet decomposition."""
    cA = signal.copy()
    cD_list = []

    for _ in range(level):
        cA, cD = dwt(cA, wavelet)
        cD_list.append(cD)

    return cA, cD_list

def waverec(cA, cD_list, wavelet):
    """Reconstruct signal from wavelet coefficients."""
    for cD in reversed(cD_list):
        signal = idwt(cA, cD, wavelet)
        cA = signal
    return cA

