# weee_loader.py
import pandas as pd
import numpy as np
from pathlib import Path
import logging
from datetime import datetime, timezone, timedelta

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("weee_loader")
def _is_unix_timestamp(x):
    """Rudimentary check if x looks like a unix timestamp in seconds (or ms)."""
    try:
        v = float(x)
    except Exception:
        return False
    # allow seconds (>= 1e9) or milliseconds (>=1e12)
    return (1e9 <= abs(v) <= 5e10) or (1e12 <= abs(v) <= 5e13)

def _is_plausible_sample_rate(x):
    try:
        v = float(x)
    except Exception:
        return False
    return 0 < v <= 5000  # allow up to 5000 Hz (safe upper bound)

def _to_datetime_from_unix(ts):
    # accept seconds or milliseconds
    ts = float(ts)
    if ts > 1e12:  # milliseconds
        ts = ts / 1000.0
    return datetime.fromtimestamp(ts, tz=timezone.utc)

def read_timeseries_file(path: Path, assume_no_header_for_ibi=True, max_rows_for_preview=20):
    """
    Read a timeseries CSV with the variety of possible headers in WEEE.
    Returns dict: {'df': pandas.DataFrame, 'initial_time': datetime|None, 'sample_rate': float|None}
    """
    path = Path(path)
    result = {'df': None, 'initial_time': None, 'sample_rate': None, 'file_path': str(path)}
    if not path.exists():
        logger.error("File not found: %s", path)
        return result

    # Read entire file naively first (could be big)
    try:
        raw = pd.read_csv(path, header=None, comment="#", dtype=str, na_filter=False, nrows=20)
    except Exception as e:
        logger.warning("pandas.read_csv failed on %s: %s. Trying python engine.", path, e)
        try:
            raw = pd.read_csv(path, header=None, engine='python', dtype=str, na_filter=False, nrows=20)
        except Exception as e2:
            logger.error("Failed to read file %s: %s", path, e2)
            return result

    if raw.empty:
        logger.warning("Empty file: %s", path)
        return result

    # Normalize whitespace-only to empty strings -> NaN
    raw = raw.replace(r'^\s*$', np.nan, regex=True)

    # Try to detect initial_time and sample_rate headers
    initial_time = None
    sample_rate = None
    nrows = len(raw)

    # Try candidate: first cell looks like unix timestamp
    first_row = raw.iloc[0].dropna()
    second_row = raw.iloc[1].dropna() if nrows >= 2 else pd.Series(dtype=object)

    # Case A: first row single scalar unix timestamp AND second row single scalar plausible sample_rate
    if len(first_row) == 1 and _is_unix_timestamp(first_row.iloc[0]) and len(second_row) == 1 and _is_plausible_sample_rate(second_row.iloc[0]):
        initial_time = _to_datetime_from_unix(first_row.iloc[0])
        sample_rate = float(second_row.iloc[0])
        data_df = raw.iloc[2:].reset_index(drop=True)
    # Case B: first row single scalar unix timestamp, second row looks like data -> initial_time present but no sample rate (e.g., IBI)
    elif len(first_row) == 1 and _is_unix_timestamp(first_row.iloc[0]) and (len(second_row) > 1 or not _is_plausible_sample_rate(second_row.iloc[0]) if len(second_row)==1 else True):
        initial_time = _to_datetime_from_unix(first_row.iloc[0])
        sample_rate = None
        data_df = raw.iloc[1:].reset_index(drop=True)
    else:
        # No header timestamps detected; treat entire file as data (this handles IBI files that do not include initial time)
        initial_time = None
        sample_rate = None
        data_df = raw.reset_index(drop=True)

    # Convert numeric columns where possible
    # If some lines are strings (like excel artifacts), try coercion
    try:
        data_df = data_df.apply(pd.to_numeric, errors='coerce')
    except Exception:
        pass

    # Now assign meaningful column names if possible:
    ncols = data_df.shape[1]
    if ncols == 1:
        data_df.columns = ['value']
    elif ncols == 2:
        data_df.columns = ['col1', 'col2']
    elif ncols == 3:
        data_df.columns = ['x', 'y', 'z']
    else:
        data_df.columns = [f'c{i}' for i in range(ncols)]

    # Build timestamp index:
    if sample_rate is not None and initial_time is not None:
        # uniform sampling
        sr = float(sample_rate)
        length = data_df.shape[0]
        # build vector of datetimes
        ts_seconds = np.arange(length) / sr
        timestamps = [initial_time + timedelta(seconds=float(s)) for s in ts_seconds]
        data_df = data_df.copy()
        data_df.insert(0, 'timestamp_utc', pd.to_datetime(timestamps))
    else:
        # If first column looks like a time offset (like IBI format: first column is time since start),
        # detect and convert: if col1 has small positive numbers and initial_time given, treat as offsets.
        if 'col1' in data_df.columns and initial_time is not None and pd.api.types.is_numeric_dtype(data_df['col1']):
            # assume col1 is seconds since start
            data_df = data_df.copy()
            data_df.insert(0, 'timestamp_utc', pd.to_datetime([initial_time + timedelta(seconds=float(s)) for s in data_df['col1'].fillna(0).astype(float)]))
        elif initial_time is not None and data_df.shape[1] >= 1 and not pd.api.types.is_numeric_dtype(data_df.iloc[:,0]):
            # if data rows are strings, try a second parsing - but leave it for user intervention
            logger.debug("Data rows appear non-numeric for %s; initial_time present but couldn't coerce data automatically.", path)

    result['df'] = data_df
    result['initial_time'] = initial_time
    result['sample_rate'] = sample_rate
    return result

def load_participant_folder(participant_path: Path, verbose=False):
    """
    Walks the participant folder and reads all csv/excel files in subfolders E4, EARBUDS, MUSE, VO2, ZEPHYR.
    Returns a dict keyed by device name -> filename -> file-dict.
    """
    participant_path = Path(participant_path)
    if not participant_path.exists():
        raise FileNotFoundError(participant_path)
    '''
    devices = {}
    for device_dir in participant_path.iterdir():
        if not device_dir.is_dir():
            continue
        dev_name = device_dir.name
        devices[dev_name] = {}
        for file in device_dir.glob("*"):
            # read CSV and also try Excel if extension xls/xlsx
            try:
                if file.suffix.lower() in ['.csv', '.txt']:
                    file_result = read_timeseries_file(file)
                    devices[dev_name][file.name] = file_result
                elif file.suffix.lower() in ['.xls', '.xlsx']:
                    # often MUSE files might be excel-like. Try read_excel -> convert to frame
                    try:
                        df = pd.read_excel(file, header=None, nrows=20)
                        devices[dev_name][file.name] = {'df': df, 'initial_time': None, 'sample_rate': None, 'file_path': str(file)}
                    except Exception as e:
                        logger.warning("Failed to read Excel %s: %s", file, e)
                        devices[dev_name][file.name] = {'df': None, 'initial_time': None, 'sample_rate': None, 'file_path': str(file), 'error': str(e)}
                else:
                    # unknown file type: record path
                    devices[dev_name][file.name] = {'df': None, 'initial_time': None, 'sample_rate': None, 'file_path': str(file), 'error': 'unsupported extension'}
            except Exception as e:
                logger.exception("Exception while reading %s: %s", file, e)
                devices[dev_name][file.name] = {'df': None, 'initial_time': None, 'sample_rate': None, 'file_path': str(file), 'error': str(e)}
    return devices '''

    measures = {}
    for device_dir in participant_path.iterdir():
        if not device_dir.is_dir():
            continue
        device = device_dir.name
        if device == "E4":
            #for measure in ["ACC", "BVP", "EDA", "HR", "IBI", "TEMP"]
            file = open(device_dir / "ACC.csv")
            acc = pd.read_csv(file)
            acc = acc_features_from_xyz(acc)
            for measure in acc:
                measures["ACC_" + measure] = acc[measure]
            file.close()

            file = open(device_dir / "HR.csv")
            bvp = pd.read_csv(file)
            bvp_values = bvp.iloc[2:].astype(float)
            sampling_rate = float(bvp.iloc[1])
            bvp_features = compute_bvp_features(bvp_values, sampling_rate)
            for measure in bvp_features:
                measures["BVP_" + measure] = bvp_features[measure]
            file.close()

            file = open(device_dir / "EDA.csv")
            eda = pd.read_csv(file)
            sampling_rate = float(eda.iloc[1])
            eda_values = eda.iloc[2:].astype(float)
            eda_features = compute_eda_features(eda_values, sampling_rate)
            for measure in eda_features:
                measures["EDA_" + measure] = eda_features[measure]
            file.close()

            #TODO: TEMP

    return measures


def load_weee_root(root_path: Path):
    """
    Load the full WEEE directory. If participants is None, load all PXX folders found.
    Returns dict: participant -> devices dict (as load_participant_folder returns).
    """
    root = Path(root_path)
    if not root.exists():
        raise FileNotFoundError(root_path)
    data = {}

    # look for participant folders P01..P17 (or any folder that matches pattern 'P\d+')
    candidate_folders = [p for p in root.iterdir() if p.is_dir() and p.name.upper().startswith('P')]
    for p in sorted(candidate_folders):
        pid = p.name
        logger.info("Loading participant %s", pid)
        data[pid] = load_participant_folder(p)
        
    '''
    questionnaires_dir = root / "Questionnaires"
    if questionnaires_dir.exists():
        data['questionnaires'] = {}
        for f in questionnaires_dir.glob("*"):
            try:
                data['questionnaires'][f.name] = {'df': pd.read_csv(f)}
            except Exception as e:
                data['questionnaires'][f.name] = {'df': None}'''
    demographics = root / "Demographics.csv"
    if demographics.exists():
        try:
            data['demographics'] = {'df': pd.read_csv(demographics)}
        except Exception as e:
            data['demographics'] = {'df': None, 'error': str(e)}
    questionnaires_summary = root / "Questionnaires.csv"
    data['questionnaires'] = {'df': pd.read_csv(questionnaires_summary)}
    
    return data


# weee_features.py
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import timedelta
from scipy import signal
from scipy.stats import skew, kurtosis
# signal toolboxes
import neurokit2 as nk
import heartpy as hp
# import pyhrv or mne where needed (optional)
# import pyhrv  # optional
# import mne    # optional for EEG band powers

# -------------------------
# Helpers
# -------------------------
def safe_get_df(entry):
    """Return entry['df'] if present, else None."""
    if not entry:
        return None
    return entry.get('df', None)

def _to_1d_array(x):
    """Convert pandas Series / list / array to a clean 1D numpy float array (drops NaNs)."""
    if x is None:
        return np.asarray([])
    if isinstance(x, pd.Series):
        arr = x.to_numpy(dtype=float)
    else:
        arr = np.asarray(x, dtype=float)
    # flatten and drop NaNs
    arr = arr.reshape(-1)
    arr = arr[~np.isnan(arr)]
    return arr


def compute_hrv_from_ibi(ibi_df, sampling_rate=None):
    """
    ibis_df: expected columns: ['timestamp_utc', 'col2'] or two-column: [time, ibi_seconds]
    Returns a dict of HRV features using NeuroKit2.
    """
    features = {}
    if ibi_df is None or ibi_df.shape[0] == 0:
        return features
    # try to find the interval durations column (seconds)
    # common formats: columns ['timestamp_utc','duration'] or ['col1','col2'] per loader
    # we detect numeric column with plausible IBI durations (0.2-2.0 sec)
    col_candidates = []
    for c in ibi_df.columns:
        if pd.api.types.is_numeric_dtype(ibi_df[c]):
            col_candidates.append(c)
    if not col_candidates:
        return features
    # choose the column with median in expected HRV range
    durations = None
    for c in col_candidates:
        med = np.nanmedian(ibi_df[c].astype(float))
        if 0.2 <= med <= 2.0:
            durations = ibi_df[c].astype(float).to_numpy()
            break
    if durations is None:
        # fallback: take smallest-median numeric column
        c = sorted(col_candidates, key=lambda x: np.nanmedian(np.abs(ibi_df[x].astype(float))))[0]
        durations = ibi_df[c].astype(float).to_numpy()

    # NeuroKit2 expects either R-peak locations or NN intervals (ms). We'll use nk.hrv on NN intervals.
    # Convert to milliseconds for neurokit (nn_intervals in ms)
    nn_ms = durations * 1000.0
    try:
        hrv_indices = nk.hrv_time(nk.signal_interpolate(nn_ms, sampling_rate=1000), sampling_rate=1000, show=False)
        # above is a safe wrapper but may not be ideal; instead use nk.hrv() when we have peaks.
    except Exception:
        # fallback: compute classic simple features
        features['ibi_mean'] = float(np.nanmean(durations))
        features['ibi_median'] = float(np.nanmedian(durations))
        features['ibi_sd'] = float(np.nanstd(durations))
        features['hr_mean_bpm'] = 60.0 / features['ibi_mean'] if features.get('ibi_mean') else np.nan
        return features

    # reorganize the features (neurokit returns a dataframe)
    if isinstance(hrv_indices, pd.DataFrame):
        for col in hrv_indices.columns:
            features[f"hrv_{col}"] = float(hrv_indices[col].iloc[0])
    else:
        # if dict-like
        for k, v in hrv_indices.items():
            try:
                features[f"hrv_{k}"] = float(v)
            except Exception:
                features[f"hrv_{k}"] = v
    return features

def compute_hrv_from_bvp(bvp_series, sampling_rate):
    """
    Use HeartPy to compute HR and HRV features from BVP signal (raw photoplethysmogram).
    Input: bvp_series: 1d array-like (voltage-like), sampling_rate in Hz.
    Returns dict of features (heartpy outputs).
    """
    feats = {}
    try:
        # HeartPy expects a 1D list/array and sampling rate in Hz
        wd, m = hp.process(np.asarray(bvp_series).astype(float), sample_rate=sampling_rate)
        # m contains summary metrics
        for k, v in m.items():
            # convert numpy types to python floats for JSON/DF friendliness
            try:
                feats[f"hp_{k}"] = float(v)
            except Exception:
                feats[f"hp_{k}"] = v
    except Exception as e:
        # HeartPy may fail on noisy BVP; return empty dict but log or store error
        feats['hp_error'] = str(e)
    return feats

def compute_bvp_features(bvp_series, sampling_rate=1):
    """
    Compute features from a BVP (photoplethysmography) 1D signal.
    - bvp_series: pd.Series or 1D array
    - sampling_rate: Hz
    Returns: dict of features (hr_mean_bpm, hr_std_bpm, n_beats, sdnn, rmssd, pnn50, etc.)
    """
    feats = {}
    x = _to_1d_array(bvp_series)
    n = x.size
    if n < 10 or sampling_rate is None or sampling_rate <= 0:
        return feats

    # Bandpass filter to typical PPG band (0.5 - 8 Hz)
    nyq = 0.5 * sampling_rate
    low = 0.5 / nyq
    high = min(8.0 / nyq, 0.999)
    try:
        b, a = signal.butter(3, [low, high], btype="band")
        xf = signal.filtfilt(b, a, x)
    except Exception:
        xf = x.copy()

    # Find peaks (approximate beat locations)
    # min distance between peaks: ~0.4s (150 bpm) -> samples
    min_dist = max(1, int(round(0.4 * sampling_rate)))
    # Use prominence to avoid tiny bumps
    prom = np.std(x) * 0.3 if np.std(x) > 0 else None
    if prom and prom > 0:
        peaks, _ = signal.find_peaks(xf, distance=min_dist, prominence=prom)
    else:
        peaks, _ = signal.find_peaks(xf, distance=min_dist)

    n_beats = peaks.size
    feats["bvp_len"] = int(n)
    feats["bvp_n_beats"] = int(n_beats)
    if n_beats >= 2:
        # Compute RR-like intervals in seconds from peaks indices
        intervals_s = np.diff(peaks) / float(sampling_rate)
        # Basic heart rate series (instantaneous hr)
        inst_hr = 60.0 / intervals_s
        feats["hr_mean_bpm"] = float(np.mean(inst_hr))
        feats["hr_median_bpm"] = float(np.median(inst_hr))
        feats["hr_std_bpm"] = float(np.std(inst_hr, ddof=1)) if inst_hr.size > 1 else 0.0

        # HRV time-domain metrics from intervals
        feats["ibi_mean_s"] = float(np.mean(intervals_s))
        feats["ibi_median_s"] = float(np.median(intervals_s))
        feats["ibi_sdnn_s"] = float(np.std(intervals_s, ddof=1)) if intervals_s.size > 1 else 0.0

        # RMSSD
        diff_intervals = np.diff(intervals_s)
        feats["ibi_rmssd_s"] = float(np.sqrt(np.mean(diff_intervals**2))) if diff_intervals.size > 0 else np.nan
        # pNN50 (percentage of successive diffs > 50ms)
        feats["ibi_pnn50"] = float(np.mean(np.abs(diff_intervals) > 0.05)) if diff_intervals.size > 0 else np.nan

    else:
        feats.update({
            "hr_mean_bpm": np.nan,
            "hr_median_bpm": np.nan,
            "hr_std_bpm": np.nan,
            "ibi_mean_s": np.nan,
            "ibi_median_s": np.nan,
            "ibi_sdnn_s": np.nan,
            "ibi_rmssd_s": np.nan,
            "ibi_pnn50": np.nan,
        })

    return feats

def compute_eda_features_(eda_series, sampling_rate):
    """
    Compute EDA features using NeuroKit2 (clean + phasic/tonic + peaks).
    eda_series: 1d numeric series
    sampling_rate: Hz (float)
    """
    feats = {}
    if eda_series is None or len(eda_series) < 3:
        return feats
    # cleaning
    try:
        eda_cleaned = nk.eda_clean(eda_series, sampling_rate=sampling_rate)
        # decompose phasic and tonic (cvxEDA is an option via method='cvx')
        eda_decomp = nk.eda_phasic(eda_cleaned, sampling_rate=sampling_rate, method='cvx')  # method can be 'cvx' or 'neurokit'
        # find peaks
        peaks = nk.eda_findpeaks(eda_cleaned, sampling_rate=sampling_rate)
        scrs = nk.eda_peaks(eda_cleaned, sampling_rate=sampling_rate)
        # summary features from neurokit convenience function
        eda_features = nk.eda_process(eda_series, sampling_rate=sampling_rate)
        # Many outputs; pick useful ones:
        # total number of SCR peaks, mean SCR amplitude, mean tonic level
        try:
            feats['eda_n_scr_peaks'] = int(peaks['SCR_Peaks'].sum()) if 'SCR_Peaks' in peaks else int(np.nansum(scrs['SCR_Peaks']))
        except Exception:
            # try neurokit eda_process output
            try:
                feats['eda_n_scr_peaks'] = int(eda_features['SCR'].shape[0])
            except Exception:
                feats['eda_n_scr_peaks'] = np.nan
        # simple stats
        feats['eda_mean'] = float(np.nanmean(eda_cleaned))
        feats['eda_std'] = float(np.nanstd(eda_cleaned))
        # tonic/phasic statistics if available
        if 'EDA_Phasic' in eda_decomp.columns:
            feats['eda_phasic_mean'] = float(np.nanmean(eda_decomp['EDA_Phasic']))
            feats['eda_tonic_mean'] = float(np.nanmean(eda_decomp['EDA_Tonic']))
    except Exception as e:
        feats['eda_error'] = str(e)
    return feats

def compute_eda_features(eda_series, sampling_rate=4.0):
    """
    Extract EDA features from a 1D EDA series (microsiemens or similar).
    - eda_series: pd.Series or 1D array
    - sampling_rate: Hz (float) used for peak distance estimation
    Returns: dict of features
    """
    feats = {}
    x = _to_1d_array(eda_series)
    n = x.size
    if n < 3:
        return feats

    # Basic stats
    feats["eda_len"] = int(n)
    feats["eda_mean"] = float(np.mean(x))
    feats["eda_median"] = float(np.median(x))
    feats["eda_std"] = float(np.std(x, ddof=1)) if n > 1 else 0.0
    feats["eda_min"] = float(np.min(x))
    feats["eda_max"] = float(np.max(x))
    feats["eda_skew"] = float(skew(x)) if n > 2 else 0.0
    feats["eda_kurtosis"] = float(kurtosis(x)) if n > 3 else 0.0

    # Smooth signal to reduce high-frequency noise (Savitzky-Golay)
    win = min(51, n // 2 * 2 + 1)  # odd window, <= length
    try:
        if win >= 5:
            smooth = signal.savgol_filter(x, window_length=win, polyorder=3, mode="interp")
        else:
            smooth = x.copy()
    except Exception:
        smooth = x.copy()

    # Estimate tonic (baseline) by lowpass smoothing using convolution
    kernel_len = int(max(1, round(sampling_rate * 5)))  # ~5 second window for tonic estimate
    if kernel_len % 2 == 0:
        kernel_len += 1
    if kernel_len > 1:
        kernel = np.ones(kernel_len) / kernel_len
        tonic = np.convolve(smooth, kernel, mode="same")
    else:
        tonic = smooth.copy()
    
    phasic = smooth - tonic

    feats["eda_tonic_mean"] = float(np.mean(tonic))
    feats["eda_tonic_std"] = float(np.std(tonic, ddof=1)) if n > 1 else 0.0
    feats["eda_phasic_mean"] = float(np.mean(phasic))
    feats["eda_phasic_std"] = float(np.std(phasic, ddof=1)) if n > 1 else 0.0

    # Detect SCR peaks in phasic signal (require peaks to be reasonably spaced)
    # min distance ~ 0.5s (typical SCR refractory); adapt with sampling_rate
    min_dist = max(1, int(round(0.5 * sampling_rate)))
    peaks, props = signal.find_peaks(phasic, distance=min_dist, height=np.std(phasic) * 0.2)
    troughs, _ = signal.find_peaks(-phasic, distance=min_dist)

    feats["eda_n_peaks"] = int(peaks.size)
    feats["eda_peak_mean_amp"] = float(np.mean(phasic[peaks])) if peaks.size > 0 else np.nan
    feats["eda_peak_median_amp"] = float(np.median(phasic[peaks])) if peaks.size > 0 else np.nan
    feats["eda_peak_max_amp"] = float(np.max(phasic[peaks])) if peaks.size > 0 else np.nan
    feats["eda_n_troughs"] = int(troughs.size)
    feats["eda_pct_time_above_mean"] = float(np.mean(x > feats["eda_mean"]))

    # Basic energy / entropy-ish metric (histogram-based)
    hist, _ = np.histogram(x, bins=min(64, max(8, n // 10)), density=True)
    probs = hist[hist > 0]
    feats["eda_shannon_entropy"] = float(-np.sum(probs * np.log2(probs))) if probs.size > 0 else 0.0

    return feats

def acc_features_from_xyz(acc_df):
    """
    acc_df expected to have columns ['x','y','z'] or numeric columns.
    Returns simple movement features.
    """
    feats = {}
    if acc_df is None or acc_df.shape[0] == 0:
        return feats
    # choose numeric cols
    numeric = acc_df.select_dtypes(include=[np.number])
    if numeric.shape[1] >= 3:
        # try to interpret as x,y,z in first three numeric cols
        x = numeric.iloc[:, 0].astype(float).to_numpy()
        y = numeric.iloc[:, 1].astype(float).to_numpy()
        z = numeric.iloc[:, 2].astype(float).to_numpy()
        magnitude = np.sqrt(x**2 + y**2 + z**2)
        feats['acc_mean_mag'] = float(np.nanmean(magnitude))
        feats['acc_std_mag'] = float(np.nanstd(magnitude))
        feats['acc_mean_x'] = float(np.nanmean(x))
        feats['acc_mean_y'] = float(np.nanmean(y))
        feats['acc_mean_z'] = float(np.nanmean(z))
        # simple activity counts: percentage of samples above a threshold
        thresh = np.nanmean(magnitude) + 0.5 * np.nanstd(magnitude)
        feats['acc_activity_frac'] = float(np.mean(magnitude > thresh))
    else:
        # fallback: stats on single-column magnitude
        col = numeric.columns[0]
        arr = numeric[col].astype(float).to_numpy()
        feats['acc_mean'] = float(np.nanmean(arr))
        feats['acc_std'] = float(np.nanstd(arr))
    return feats

# -------------------------
# Main aggregator
# -------------------------
def extract_features_from_weee(weee_data, default_sampling_rate=64.0):
    """
    weee_data is the dict returned by load_weee_root
    Returns a pandas DataFrame with features. One row per device-file session.
    Columns include participant, device, filename, start_time, duration_sec, and feature columns.
    """
    rows = []
    for pid, content in weee_data.items():
        # skip non-participant keys
        if pid in ('questionnaires', 'demographics'):
            continue
        for device_name, files in content.items():
            for fname, entry in files.items():
                df = safe_get_df(entry)
                if df is None:
                    # store row with error
                    rows.append({
                        'participant': pid,
                        'device': device_name,
                        'file': fname,
                        'start_time': entry.get('initial_time') if entry else None,
                        'duration_sec': None,
                        'error': entry.get('error') if entry else 'no df',
                    })
                    continue

                # compute start_time and duration
                start_time = entry.get('initial_time', None)
                # compute duration if timestamp_utc present
                if 'timestamp_utc' in df.columns:
                    try:
                        duration_sec = (pd.to_datetime(df['timestamp_utc'].iloc[-1]) - pd.to_datetime(df['timestamp_utc'].iloc[0])).total_seconds()
                    except Exception:
                        duration_sec = None
                else:
                    duration_sec = None

                base_row = {
                    'participant': pid,
                    'device': device_name,
                    'file': fname,
                    'start_time': start_time,
                    'duration_sec': duration_sec,
                }

                features = {}
                # Branch by device/file type heuristics
                fname_lower = fname.lower()
                # E4 outputs
                if device_name.upper() == 'E4' or 'bvp' in fname_lower or 'hr' in fname_lower or 'ibi' in fname_lower:
                    # IBI
                    if 'ibi' in fname_lower:
                        # pass df to compute_hrv_from_ibi
                        hrv = compute_hrv_from_ibi(df)
                        features.update(hrv)
                    elif 'bvp' in fname_lower:
                        # get raw signal column(s) -> usually a single column 'value' after loader
                        # also get sample_rate from entry if present else default
                        sr = entry.get('sample_rate') or default_sampling_rate
                        vector = None
                        if 'value' in df.columns:
                            vector = df['value'].astype(float).to_numpy()
                        else:
                            # pick first numeric column
                            num = df.select_dtypes(include=[np.number])
                            if num.shape[1] >= 1:
                                vector = num.iloc[:, 0].to_numpy()
                        if vector is not None:
                            feats = compute_hrv_from_bvp(vector, sampling_rate=sr)
                            features.update(feats)
                    elif 'hr' in fname_lower:
                        # HR.csv often has one sample per second
                        # take basic stats
                        numeric = df.select_dtypes(include=[np.number])
                        if numeric.shape[1] >= 1:
                            hrcol = numeric.iloc[:, 0].astype(float)
                            features['hr_mean'] = float(hrcol.mean())
                            features['hr_median'] = float(hrcol.median())
                            features['hr_std'] = float(hrcol.std())
                    elif 'eda' in fname_lower:
                        sr = entry.get('sample_rate') or default_sampling_rate
                        # pick first numeric col
                        numeric = df.select_dtypes(include=[np.number])
                        if numeric.shape[1] >= 1:
                            eda_series = numeric.iloc[:, 0].astype(float).to_numpy()
                            eda_feats = compute_eda_features(eda_series, sampling_rate=sr)
                            features.update(eda_feats)
                    elif 'acc' in fname_lower or device_name.upper() == 'E4' and 'acc' in fname_lower:
                        # accelerometer (x,y,z)
                        acc_feats = acc_features_from_xyz(df)
                        features.update(acc_feats)
                    elif 'temp' in fname_lower or 'temp' in fname_lower:
                        numeric = df.select_dtypes(include=[np.number])
                        if numeric.shape[1] >= 1:
                            tcol = numeric.iloc[:, 0].astype(float)
                            features['temp_mean'] = float(tcol.mean())
                            features['temp_std'] = float(tcol.std())

                # MUSE device (EEG) - simple band power approximations using NeuroKit if EEG channel columns exist
                if device_name.upper() == 'MUSE' or 'eeg' in fname_lower:
                    # if df contains 'alpha_absolute', 'beta_absolute' etc. as you described, take their means
                    for band in ('alpha_absolute','beta_absolute','delta_absolute','gamma_absolute','theta_absolute'):
                        if band in df.columns:
                            try:
                                features[f"muse_{band}_mean"] = float(pd.to_numeric(df[band], errors='coerce').mean())
                                features[f"muse_{band}_std"]  = float(pd.to_numeric(df[band], errors='coerce').std())
                            except Exception:
                                pass
                    # If raw eeg channels exist, optionally compute band power via MNE/NeuroKit (not implemented here)

                # ZEPHYR or VO2: pick summary columns if present
                if device_name.upper() in ['ZEPHYR', 'VO2'] or 'summary' in fname_lower:
                    numeric = df.select_dtypes(include=[np.number])
                    for col in numeric.columns:
                        try:
                            features[f"{device_name.lower()}_{col}_mean"] = float(numeric[col].mean())
                        except Exception:
                            pass

                # Pack result row
                row = {**base_row, **features}
                rows.append(row)

    features_df = pd.DataFrame(rows)
    # optional: convert start_time to datetime
    if 'start_time' in features_df.columns:
        features_df['start_time'] = pd.to_datetime(features_df['start_time'], utc=True, errors='coerce')
    return features_df


# Example usage:
# from weee_loader import load_weee_root
# weee = load_weee_root("/path/to/WEEE")
# feats = extract_features_from_weee(weee, default_sampling_rate=64.0)
# feats.to_csv("weee_features_per_session.csv", index=False)

def df_from_data(data):
    device_data = {}
    for entry in data:
        if entry[0] == 'P':
            device_data[entry] = data[entry]

    features = list(device_data["P01"].keys())
    rows = []
    index = []

    for person, feats in device_data.items():
        row = [feats.get(f, None) for f in features]
        rows.append(row)
        index.append(person)
    
    df_device = pd.DataFrame(rows, columns=features, index=index)
    df_demographics = data['demographics']['df']
    df_questionnaires = data['questionnaires']['df']


    df_demographics = df_demographics.set_index('Participant')
    df_questionnaires = df_questionnaires.set_index('Participant')
    
    df = df_device.join(df_demographics, how='left') \
                  .join(df_questionnaires, how='left')
    df.index.name = "Participant"
    
    return df

if __name__ == "__main__":
    # Example usage:
    #base = Path("/datasets/WEEE")
    #weee = load_weee_root(base)
    # Access P01 -> E4 -> 'ACC.csv' -> weee['P01']['E4']['ACC.csv']['df']
    
    root = r"datasets\WEEE\dataset"
    weee = load_weee_root(root)
    X = df_from_data(weee)
    print(X)
    logger.info("Loaded participants: %s", list(weee.keys()))

    



