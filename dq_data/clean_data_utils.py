import os
import tempfile
from urllib.parse import urlparse
from gwdatafind import find_urls
from gwtrigfind import find_trigger_files
from gwpy.timeseries import TimeSeries
from igwn_auth_utils.requests import get as authorised_get
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colormaps
import pandas as pd
from scipy.optimize import curve_fit
import re
from dq_utils import get_DQ_segments
import argparse
import h5py
import time
import glob

# Virgo's Omicron triggers at Cascina (ROOT files, [IFO]/[CHANNEL]_OMICRON/[GPS / 1e5]/*.root, Omicron wiki): O3's
# are archived apart from the later ones
V1_OMICRON_ARCHIVES = {'O3': '/data/archive/detchar/O3/omicron', 'O4': '/data/archive/omicron'}
O4_START = 1300000000  # any GPS time between O3's end and O4's start
# Virgo's online strain, the channel of its Omicron triggers, in CIT's copies of the online frames: V1Online (O3)
# and HoftOnline (O4)
V1_ONLINE_CHANNEL = 'V1:Hrec_hoft_16384Hz'
V1_ONLINE_FRAMETYPES = ['V1Online', 'HoftOnline']

# Version of the clean-gap products: v2 = p-values on the strain frames on disk (O3: 60 Hz-subtracted C01; O4: the
# analysis-ready C00 frames), instead of NDS2, and O4b and O4c added. v3 = every detector's p-values on the strain its
# Omicron triggers were made on (O3: the online GDS-CALIB_STRAIN of the C00 frames, not C01; V1 added), run at CIT.
# Files carry this tag so they never mix with the earlier ones.
TAG = 'v3'


def read_tables(start, end, hoft_channel):
    """
    Reads only the GPS start and end times from multiple HDF5 trigger files.
    Returns a single sorted numpy array of starts and ends.
    Virgo's triggers are ROOT files at Cascina, which gwtrigfind does not know: read_root_tables reads them.
    """
    if hoft_channel.startswith('V1:'):
        return read_root_tables(start, end, hoft_channel)
    file_list = find_trigger_files(hoft_channel, 'omicron', start, end)
    starts_list, ends_list = [], []

    for file in file_list:
        with h5py.File(file[7:], "r") as f:
            triggers = f["triggers"]
            starts_list.append(triggers["tstart"][:])
            ends_list.append(triggers["tend"][:])

    # Concatenate all files
    starts, ends = np.concatenate(starts_list), np.concatenate(ends_list)

    # Sort by start times
    sort_idx = np.argsort(starts)
    starts, ends = starts[sort_idx], ends[sort_idx]

    return starts, ends

def read_root_tables(start, end, hoft_channel):
    """
    Read the GPS start and end times of Virgo's Omicron triggers between start and end, from the ROOT files at
    Cascina, sorted by start time.

    The files are found by name: <archive>/V1/<channel>_OMICRON/<first 5 digits of the GPS time>/
    V1-<channel>_OMICRON-<gps start>-<duration>.root. uproot (in the igwn environment) reads their 'triggers' tree;
    it is imported here so that the L1 jobs do not need it.
    """
    import uproot

    archive = V1_OMICRON_ARCHIVES['O3' if start < O4_START else 'O4']
    channel_name = hoft_channel.split(':')[1]
    folder = os.path.join(archive, 'V1', f'{channel_name}_OMICRON')
    starts_list, ends_list = [], []
    for prefix in range(int(start) // 100000, int(end) // 100000 + 1):
        for path in sorted(glob.glob(os.path.join(folder, str(prefix), '*.root'))):
            # the name ends in -<gps start>-<duration>.root
            file_start, file_duration = os.path.basename(path)[:-5].split('-')[-2:]
            file_start, file_end = int(file_start), int(file_start) + int(file_duration)
            if file_end <= start or file_start >= end:
                continue
            with uproot.open(path) as root_file:
                triggers = root_file['triggers']
                starts_list.append(triggers['tstart'].array(library='np'))
                ends_list.append(triggers['tend'].array(library='np'))
    if not starts_list:
        raise FileNotFoundError(f'no Omicron trigger files in {folder} for {start}-{end}')
    starts, ends = np.concatenate(starts_list), np.concatenate(ends_list)
    sort_idx = np.argsort(starts)
    return starts[sort_idx], ends[sort_idx]


def find_gaps_by_day(start, end, hoft_channel, lower_bound, upper_bound):
    """
    Return the gaps between consecutive Omicron triggers of a run, as find_gaps on all of them, reading one day at a
    time.

    For V1, whose ~35 triggers per second take ~0.5 GB a day: the whole run at once does not fit in memory. A day
    keeps the triggers that start in it (a file can overlap two days), sorted by start time, and the last trigger of
    the day before is put first, so that a gap across midnight is found: the result is that of find_gaps on the whole
    run.
    """
    day = 86400
    all_gaps = []
    previous = None  # (start, end) of the previous day's last trigger
    for day_start in range(int(start), int(end), day):
        day_end = min(day_start + day, end)
        try:
            starts, ends = read_tables(day_start, day_end, hoft_channel)
        except FileNotFoundError:
            continue  # no trigger file that day: no data, no gap
        inside = (starts >= day_start) & (starts < day_end)
        starts, ends = starts[inside], ends[inside]
        if len(starts) == 0:
            continue
        if previous is not None:
            starts = np.concatenate([[previous[0]], starts])
            ends = np.concatenate([[previous[1]], ends])
        all_gaps.append(find_gaps(starts, ends, lower_bound, upper_bound))
        previous = (starts[-1], ends[-1])
        print(f'{day_start}: {len(all_gaps[-1])} gaps', flush=True)
    if not all_gaps:
        return np.empty((0, 2))
    return np.concatenate(all_gaps)


def find_gaps(starts, ends, lower_bound, upper_bound):
    """
    Vectorized gap calculation between consecutive triggers.
    
    Parameters:
        starts (np.ndarray): start times of triggers
        ends (np.ndarray): end times of triggers
        lower_bound (float): min gap in seconds
        upper_bound (float): max gap in seconds

    Returns:
        np.ndarray: shape (N,2) of valid gaps [gap_start, gap_end]
    """
    # Compute gaps vectorized
    gap_starts = ends[:-1]
    gap_ends   = starts[1:]
    gaps       = gap_ends - gap_starts

    # Apply bounds
    valid_mask = (gaps > lower_bound) & (gaps < upper_bound)

    # Return array of (gap_start, gap_end)
    return np.column_stack((gap_starts[valid_mask], gap_ends[valid_mask]))


def omicron_channel(run, ifo):
    """
    Return the strain channel of the production Omicron triggers for a run.
    """
    if ifo == 'V1':
        return 'V1:Hrec_hoft_16384Hz'
    if run.startswith('O4'):
        return f'{ifo}:GDS-CALIB_STRAIN_CLEAN'
    return f'{ifo}:GDS-CALIB_STRAIN'


# Frames this job downloaded over HTTPS: datafind URL -> path in the job's scratch directory
_downloaded_frames = {}


def frames_on_disk(ifo, frametype, start, end):
    """
    Return the paths of the frames covering start-end if this machine sees all of them (/ceph), else None.
    """
    urls = find_urls(ifo[0], frametype, int(np.floor(start)), int(np.ceil(end)), urltype='file')
    paths = [urlparse(url).path for url in urls]
    if paths and all(os.path.exists(path) for path in paths):
        return paths
    return None


def download_frames(ifo, frametype, start, end):
    """
    Download the frames covering start-end over HTTPS with the job's SciToken (found by igwn_auth_utils through
    BEARER_TOKEN_FILE) into the job's scratch directory, and return their paths.

    A job's gaps come in time order, so a frame no later gap needs is deleted: the scratch disk holds one or two
    frames at a time.
    """
    urls = find_urls(ifo[0], frametype, int(np.floor(start)), int(np.ceil(end)), urltype='https')
    if not urls:
        raise ValueError(f'no {frametype} frames for {start}-{end}')
    for url in list(_downloaded_frames):
        if url not in urls:
            os.remove(_downloaded_frames.pop(url))
    scratch = os.environ.get('_CONDOR_SCRATCH_DIR', tempfile.gettempdir())
    for url in urls:
        if url in _downloaded_frames:
            continue
        path = os.path.join(scratch, os.path.basename(urlparse(url).path))
        response = authorised_get(url, stream=True)
        response.raise_for_status()
        with open(path, 'wb') as frame_file:
            for chunk in response.iter_content(chunk_size=1 << 20):
                frame_file.write(chunk)
        _downloaded_frames[url] = path
    return [_downloaded_frames[url] for url in urls]


def read_strain(run, ifo, start, end):
    """
    Read the calibrated strain between start and end from the frames, found with datafind (no NDS2).

    First from disk (/ceph at the sites); if this machine does not see the frames (LLO's execute nodes do not see
    O3's), they are downloaded over HTTPS with the job's SciToken.
    Each detector's p-values are on the strain its Omicron triggers were made on (omicron_channel). O3: the online
    GDS-CALIB_STRAIN of the C00 frames (v2 read the 60 Hz-subtracted C01, a later recalibration). O4: the
    analysis-ready (_AR) frames, whose channels end in _AR; the same cleaned strain as GDS-CALIB_STRAIN_CLEAN. LLO's datafind has no _AR frames for parts of O4a (GPS 1370-1375e6,
    June to August 2023), so there the plain C00 frames, which carry GDS-CALIB_STRAIN_CLEAN, are read instead.
    """
    if ifo == 'V1':
        return read_virgo_strain(start, end)
    if run in ('O3a', 'O3b'):
        sources = [(f'{ifo}:GDS-CALIB_STRAIN', f'{ifo}_HOFT_C00')]
    else:
        sources = [
            (f'{ifo}:GDS-CALIB_STRAIN_CLEAN_AR', f'{ifo}_HOFT_C00_AR'),
            (f'{ifo}:GDS-CALIB_STRAIN_CLEAN', f'{ifo}_HOFT_C00'),
        ]
    for channel, frametype in sources:
        paths = frames_on_disk(ifo, frametype, start, end)
        if paths is not None:
            return TimeSeries.read(paths, channel, start=start, end=end)
    channel, frametype = sources[0]
    print(f'{frametype} frames for {start}-{end} not on this machine: downloading them')
    paths = download_frames(ifo, frametype, start, end)
    return TimeSeries.read(paths, channel, start=start, end=end)


def read_virgo_strain(start, end):
    """
    Read Virgo's strain between start and end from the frames on this machine's disk.

    Only the online frames CIT holds (V1Online for O3, HoftOnline for O4), whose V1:Hrec_hoft_16384Hz is the channel
    the Omicron triggers were made on, as for L1 and H1 the p-values are on the strain of their triggers. Not the
    reprocessed O3 frames (V1O3Repro1A): recalibrated, they can differ from what Omicron saw. No download: a gap
    without frames raises, and its p-value is NaN.
    """
    for frametype in V1_ONLINE_FRAMETYPES:
        paths = frames_on_disk('V1', frametype, start, end)
        if paths is not None:
            return TimeSeries.read(paths, V1_ONLINE_CHANNEL, start=start, end=end)
    raise ValueError(f'no V1 frames for {start}-{end} on this machine')


def get_segment(run):
    """
    Return (start, end) GPS times for O3a or O3b.
    """

    if run == "O3a":
        start = 1238166018
        end   = 1253977218
    elif run == "O3b":
        start = 1256655618
        end   = 1269363618
    elif run == "O4a":
        start = 1368195220
        end   = 1389456018
    elif run == "O4b":
        start = 1396796418
        end   = 1422118818
    elif run == "O4c":
        start = 1422118818
        end   = 1447516818
    else:
        raise ValueError("run must be 'O3a', 'O3b', 'O4a', 'O4b' or 'O4c'")

    return start, end


def _monoLog(x, m, t):
    """
    Monotonic logarithmic model.
    """
    return np.log(m) - (t * x)

def num_exp(x, L, m, t):
    """
    Exponential function used to compute a rate.
    """
    return L * m / t * np.exp(-t * x)

def p_val(x, L, params):
    """
    Calculate the p-value based on the exponential rate.
    """
    rate = num_exp(x, L, *params)
    return 1 - np.exp(-rate)

def fit_qgram_data(qgram, fit_bins=15, min_bin=2, max_bin=42, p0=(3, 0.5)):
    """
    Fit the data from qgram and calculate the p-value.

    Parameters:
    qgram (dict): Data containing the energy values.
    fit_bins (int): Number of bins for the fit.
    min_bin (int): Minimum bin value.
    max_bin (int): Maximum bin value.
    p0 (tuple): Initial guess for the parameters m and t.

    Returns:
    float: p-value for the fitted parameters.
    """
    # Prepare the histogram data (without plotting)
    n, _ = np.histogram(qgram["energy"], bins=100, density=True)
    
    # Create bins and bin midpoints
    bin_num = int(max_bin - min_bin) * 2 + 1
    bins = np.linspace(min_bin, max_bin, bin_num)
    bin_mids = (bins[:-1] + bins[1:]) / 2.0

    # Prepare the y-values for fitting
    fit_yvals = np.ma.log(n[: int(fit_bins)])
    fit_yvals = fit_yvals.filled(fit_yvals.min() - 1)

    # Fit the curve
    params, _ = curve_fit(_monoLog, bin_mids[: int(fit_bins)], fit_yvals, p0=p0)
    m, t = params

    # Calculate the p-value
    max_energy = np.max(qgram["energy"])
    p_value = p_val(max_energy, len(qgram), (m, t))

    # Return the p-value in string format
    if p_value < 0.000001:
        return "< 0.000001"
    else:
        return "%.6f" % p_value
    
def process_gaps(ifo, run, gaps, scratch=2, plot=True):
    """
    Process gaps by fetching and whitening time series data, computing q-grams, 
    calculating p-values, and optionally plotting results.

    Parameters:
    gaps (list of tuples): List of (start, end) GPS time gaps.
    scratch (int, optional): Extra time buffer before and after each gap. Default is 2 seconds.
    plot (bool, optional): Whether to plot the results. Default is True.

    Returns:
    list: List of calculated p-values as strings.
    """
    cmap = colormaps['viridis']
    p_values = []

    for i in range(gaps.shape[1]):
        start = gaps[0, i] - scratch
        end = gaps[1, i] + scratch
        print(f"Processing gap {i+1}/{gaps.shape[1]}: Duration = {end - start} seconds")

        # A gap whose strain cannot be read gets NaN (not p = 0, which means glitchy), and the job goes on
        try:
            data = read_strain(run, ifo, start, end)
        except Exception as error:
            print(f"Could not read the strain: {type(error).__name__}: {error}")
            p_values.append(np.nan)
            continue
        # Virgo stores h(t) as float32: its spectrum (~1e-42 /Hz) underflows to 0 in single precision, and whitening
        # divides by it (NaN everywhere). In float64 it does not underflow.
        if data.dtype == np.float32:
            data = data.astype('float64')

        # Whiten data
        try:
            data = data.whiten(4, 2)

            # Define parameters
            q_low, q_high = 4, 64
            f_low, f_high = 10, 2048

            # Compute q-gram
            qgram = data.q_gram(qrange=(q_low, q_high),
                                snrthresh=2,
                                frange=(f_low, f_high),
                                mismatch=0.5)

            # Fit qgram data and compute p-value
            p_value_str = fit_qgram_data(qgram)
            p_value_str = float(re.search(r"\d+\.\d+", p_value_str).group())
            print(p_value_str, 'p_value')
        except (ValueError, RuntimeError) as e:
            # a failed whitening, Q-transform or fit says nothing about the data: NaN, as a failed read (p = 0 would
            # mark the gap glitchy, which hid V1's float32 problem as "every gap glitchy")
            print(f"Error encountered: {e}")
            p_value_str = np.nan
            
        p_values.append(p_value_str)

        if plot:
            # Generate the q-gram plot
            plot = qgram.tile('time', 'frequency', 'duration', 'bandwidth',
                              color='energy', label=f"Calculated p-value: {p_value_str}")
            ax = plot.gca()

            # Format axes
            ax.set_xscale('seconds')
            ax.set_yscale('log')
            ax.set_ylim(16, 1024)
            ax.set_ylabel('Frequency [Hz]')
            ax.grid(True, axis='y', which='both')
            ax.set_facecolor(cmap(0))  # Color background to the bottom of the colormap

            # Colorbar
            ax.colorbar()

            # Mark gap start/end
            plt.axvline(gaps[i][0], color='crimson', label="Gap Start")
            plt.axvline(gaps[i][1], color='crimson', label="Gap End")

            # Finalize plot
            plt.legend()
            plot.show()

    return p_values  # Returns the list of p-values


# Main function
def main(run, ifo):
    """
    Main execution function that orchestrates gap processing.
    """
    start, end = get_segment(run)
    hoft_channel = omicron_channel(run, ifo)
    lower_bound, upper_bound = 7, 30

    stime = time.time()
    starts, ends = read_tables(start, end, hoft_channel)
    etime = time.time()
    print("Execution time of read tables:", np.round(etime - stime, 2))
    
    gaps = find_gaps(starts, ends, lower_bound, upper_bound)
    p_values = process_gaps(ifo, run, gaps, scratch=2, plot=False)
    print(len(df), len(gaps))
    # data = pd.DataFrame(gaps, columns=['start_time', 'end_time'])
    # data['p_values'] = p_values
    # data.to_csv(f'pre_clean_segments_O3a_{ifo}.csv')

    # Create a pandas data frame
    gaps = pd.DataFrame(gaps, columns=['start_time', 'end_time'])
    gaps['p_values'] = p_values

    # Data quality (DQ) segments are also returned in pandas
    segments = get_DQ_segments(ifo, start, end)

    # Check if each row in df2 falls within any interval in df1
    mask = gaps.apply(lambda row: ((segments['start_time'] <= row['start_time']) & (segments['end_time'] >= row['end_time'])).any(), axis=1)

    # Filter df2 to get only matching rows
    DQ_gaps = gaps[mask]

    DQ_gaps.to_csv(f'pre_clean_segments_{run}_{ifo}_{TAG}.csv')

# Run the script if executed directly
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process gaps for O3a / O3b runs")

    parser.add_argument("--run", choices=["O3a", "O3b", "O4a", "O4b", "O4c"], required=True, help="Observing run (O3a, O3b, O4a, O4b or O4c)")
    parser.add_argument("--ifo", choices=["L1", "H1", "V1"], default="L1", help="Interferometer (default: L1)")
    args = parser.parse_args()

    main(run=args.run, ifo=args.ifo)
