import numpy as np
import scipy.stats as stats
from scipy.signal import find_peaks, welch

def calculate_statistical_features(epoch):
    """
    Computes time-domain statistical metrics for a PPG waveform array.
    """
    # Central Tendency and Dispersion
    me = np.mean(epoch)
    std = np.std(epoch)
    mad = np.mean(np.abs(epoch - me))
    mabd = np.median(np.abs(epoch - np.median(epoch))) # Median Absolute Deviation
    iqr = stats.iqr(epoch)
    rms = np.sqrt(np.mean(np.square(epoch)))
    
    # Shape and Extremes
    sf = rms / me if me != 0 else 0           # Shape Factor
    tme25 = stats.trim_mean(epoch, 0.25)      # 25% Trimmed Mean
    tme50 = stats.trim_mean(epoch, 0.50)      # 50% Trimmed Mean
    gme = stats.gmean(np.abs(epoch) + 1e-10)  # Geometric Mean
    
    max_val = np.max(epoch)
    min_val = np.min(epoch)
    
    # Distribution
    sk = stats.skew(epoch)                    # Skewness
    ku = stats.kurtosis(epoch)                # Kurtosis
    ncm_3 = stats.moment(epoch, moment=3)     # 3rd Central Moment
    
    # Curve Length
    acl = np.sum(np.abs(np.diff(epoch)))      # Average Curve Length

    return [mad, mabd, iqr, ncm_3, acl, sf, me, std, rms, tme25, tme50, gme, max_val, min_val, sk, ku]

def _higuchi_fd(x, kmax=10):
    """Computes Higuchi Fractal Dimension (HFD) using numpy vectorization."""
    N = len(x)
    if N < 2: return 0.0
    L = np.zeros(kmax)
    x_val = np.zeros(kmax)
    for k in range(1, kmax + 1):
        Lk = []
        for m in range(k):
            idx = np.arange(m, N, k)
            if len(idx) > 1:
                Lmk = np.sum(np.abs(np.diff(x[idx])))
                n_max = len(idx) - 1
                Lmk = Lmk * (N - 1) / (n_max * k)
                Lk.append(Lmk)
        if Lk:
            L[k-1] = np.log(np.mean(Lk) + 1e-10)
            x_val[k-1] = np.log(1.0 / k)
    if len(L) > 1:
        slope, _, _, _, _ = stats.linregress(x_val, L)
        return slope
    return 0.0

def _katz_fd(x):
    """Computes Katz Fractal Dimension (KFD)."""
    N = len(x)
    if N < 2: return 0.0
    L = np.sum(np.abs(np.diff(x)))
    d = np.max(np.abs(x - x[0]))
    if L == 0 or d == 0: return 0.0
    n = N - 1
    return np.log10(n) / (np.log10(d / L) + np.log10(n))

def calculate_nonlinear_features(epoch):
    """
    Analyzes intrinsic dynamics and PPG signal irregularity.
    """
    # Poincare Features (Lag 1)
    x = epoch[:-1]
    y = epoch[1:]
    sd1 = np.sqrt(np.var(x - y) / 2)
    sd2 = np.sqrt(np.var(x + y) / 2)
    sd1rsd2 = sd1 / sd2 if sd2 != 0 else 0

    # Hjorth Parameters
    dy = np.diff(epoch)
    ddy = np.diff(dy)
    var_zero = np.var(epoch)
    var_first = np.var(dy)
    var_second = np.var(ddy)
    
    hjm = np.sqrt(var_first / var_zero) if var_zero != 0 else 0  # Mobility
    hjc = np.sqrt(var_second / var_first) / hjm if hjm != 0 else 0  # Complexity
    
    # True nonlinear complex extractions (KFD / HFD / CCM)
    hfd = _higuchi_fd(epoch, kmax=10)
    kfd = _katz_fd(epoch)
    ccm = 0.0 # Phase Space Reconstruction remains a placeholder computation
    
    return [sd1, sd2, sd1rsd2, hjm, hjc, hfd, kfd, ccm]

def calculate_temporal_features(epoch, fs):
    """
    Captures timing-related characteristics of the PPG waveform within a 30s epoch.
    """
    # Guard against completely flat/empty epochs
    if len(epoch) == 0 or np.std(epoch) < 1e-6:
        return [0.0, 0.0, 0.0, 0.0]

    # Zero-Crossing Rate
    zero_crossings = np.where(np.diff(np.sign(epoch)))[0]
    zcr = len(zero_crossings) / len(epoch)

    # Peak Count (peaks per second)
    # A human heartbeat maxes around 150-180 BPM normally, min ~0.4s between peaks
    distance_req = int(fs * 0.4) if (fs * 0.4) > 1 else 1
    peaks, _ = find_peaks(epoch, distance=distance_req)
    peak_count = len(peaks) / (len(epoch) / fs)

    # Mean Inter-Peak Interval (seconds)
    ipi = np.mean(np.diff(peaks)) / fs if len(peaks) > 1 else 0.0

    # Mean Rise Time (trough-to-next-peak, in seconds)
    troughs, _ = find_peaks(-epoch, distance=distance_req)
    rise_times = []
    
    if len(troughs) > 0 and len(peaks) > 0:
        for peak in peaks:
            preceding = troughs[troughs < peak]
            if len(preceding) > 0:
                rise_times.append((peak - preceding[-1]) / fs)

    mean_rise_time = np.mean(rise_times) if len(rise_times) > 0 else 0.0

    return [zcr, peak_count, ipi, mean_rise_time]

def calculate_frequency_features(epoch, fs):
    """
    Computes Frequency Domain Features (Spectral Power) using Welch's method.
    Focuses on VLF, LF, and HF bands to capture Delta-like rhythms (N3)
    and high-frequency noise (Wake).
    """
    if len(epoch) == 0 or np.std(epoch) < 1e-6:
        return [0.0, 0.0, 0.0, 0.0]

    # Compute Welch's power spectral density
    # To capture frequencies down to ~0.03 Hz, the frequency resolution (fs/nperseg) 
    # must be very small. Using 256 yields a 0.39 Hz resolution (LF and VLF bands vanish).
    # Using the entire epoch length provides maximum resolution for 30 seconds.
    nperseg = len(epoch) 
    f, pxx = welch(epoch, fs=fs, nperseg=nperseg)

    # Frequency Bands typical for HRV/PPG:
    # VLF (Very Low Frequency): 0.003 - 0.04 Hz (Delta-like)
    # LF (Low Frequency): 0.04 - 0.15 Hz
    # HF (High Frequency): 0.15 - 0.4 Hz
    
    vlf_mask = (f >= 0.003) & (f < 0.04)
    lf_mask = (f >= 0.04) & (f < 0.15)
    hf_mask = (f >= 0.15) & (f < 0.4)
    
    vlf_power = np.trapz(pxx[vlf_mask], f[vlf_mask]) if np.any(vlf_mask) else 0.0
    lf_power = np.trapz(pxx[lf_mask], f[lf_mask]) if np.any(lf_mask) else 0.0
    hf_power = np.trapz(pxx[hf_mask], f[hf_mask]) if np.any(hf_mask) else 0.0
    
    total_power = vlf_power + lf_power + hf_power
    lf_hf_ratio = lf_power / hf_power if hf_power > 0 else 0.0

    return [vlf_power, lf_power, hf_power, lf_hf_ratio]

def build_feature_vector(epochs, fs=125):
    """
    Main extraction loop.
    Expects (num_epochs, samples_per_epoch).
    fs: sampling frequency of the PPG signal (default 125 Hz for SLPDB).
    """
    feature_matrix = []
    for epoch in epochs:
        stat_feats = calculate_statistical_features(epoch)
        temp_feats = calculate_temporal_features(epoch, fs)
        nl_feats = calculate_nonlinear_features(epoch)
        freq_feats = calculate_frequency_features(epoch, fs)
        feature_matrix.append(stat_feats + temp_feats + nl_feats + freq_feats)

    base_features = np.array(feature_matrix)
    
    # Calculate Delta Features (X_t - X_{t-1})
    # For the first epoch, copy the second epoch's delta (or keep 0)
    deltas = np.zeros_like(base_features)
    if base_features.shape[0] > 1:
        deltas[1:] = base_features[1:] - base_features[:-1]
        deltas[0] = deltas[1] # Prevent zero-variance column for the first epoch if dataset is tiny
    
    # Handle any potential NaNs generated from zero divisions in feature calculation
    final_features = np.hstack((base_features, deltas))
    final_features = np.nan_to_num(final_features, nan=0.0, posinf=0.0, neginf=0.0)

    return final_features

def get_feature_names():
    """
    Returns the ordered list of feature names including Delta and Frequency features.
    """
    base_names = [
        # Statistical (16)
        "MAD", "MABD", "IQR", "3rd_NCM", "ACL", "Shape_Factor", "Mean",
        "Std_Dev", "RMS", "Trimmed_Mean_25", "Trimmed_Mean_50", "Geometric_Mean",
        "Max_Val", "Min_Val", "Skewness", "Kurtosis",
        # Temporal (4)
        "ZCR", "Peak_Count", "IPI", "Rise_Time",
        # Nonlinear (8)
        "Poincare_SD1", "Poincare_SD2", "SD1_to_SD2_Ratio", "Hjorth_Mobility",
        "Hjorth_Complexity", "Higuchi_FD", "Katz_FD", "CCM",
        # Frequency (4)
        "VLF_Power", "LF_Power", "HF_Power", "LF_HF_Ratio"
    ]
    
    # Add Delta feature names
    delta_names = [f"Delta_{name}" for name in base_names]
    
    return base_names + delta_names
