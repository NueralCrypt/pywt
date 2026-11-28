import numpy as np

class Wavelet:
    """Base class for wavelet filters."""

    def __init__(self, name):
        self.name = name
        self.low_pass = None
        self.high_pass = None

    def get_filters(self):
        """Returns low-pass and high-pass filters."""
        return self.low_pass, self.high_pass

class HaarWavelet(Wavelet):
    """Haar wavelet (simplest wavelet)."""

    def __init__(self):
        super().__init__("haar")
        self.low_pass = np.array([1, 1])  # Low-pass filter
        self.high_pass = np.array([1, -1])  # High-pass filter

class Daubechies2(Wavelet):
    """Daubechies db2 wavelet."""

    def __init__(self):
        super().__init__("db2")
        self.low_pass = np.array([1 + np.sqrt(3), 3 + np.sqrt(3), 3 - np.sqrt(3), 1 - np.sqrt(3)]) / (4 * np.sqrt(2))
        self.high_pass = np.array([-1 + np.sqrt(3), -(3 - np.sqrt(3)), (3 + np.sqrt(3)), -1 - np.sqrt(3)]) / (4 * np.sqrt(2))

class Daubechies4(Wavelet):
    """Daubechies db4 wavelet."""

    def __init__(self):
        super().__init__("db4")
        c = np.sqrt(2)
        self.low_pass = np.array([
            -0.0106, 0.0329, 0.0308, -0.1870,
            -0.0279, 0.6359, 0.7148, 0.2304
        ]) / c
        self.high_pass = np.array([
            0.2304, -0.7148, 0.6359, 0.0279,
            -0.1870, -0.0308, 0.0329, 0.0106
        ]) / c

def get_wavelet(wavelet_name):
    """Factory function to get wavelet by name."""
    wavelets = {
        "haar": HaarWavelet(),
        "db2": Daubechies2(),
        "db4": Daubechies4(),
    }
    return wavelets.get(wavelet_name.lower(), HaarWavelet())

