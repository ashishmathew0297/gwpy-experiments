import argparse
import pandas as pd
import time
import numpy as np
import os
import sys
import clean_data_utils as utils
import condor_utils as cut

parser = argparse.ArgumentParser(description="Process gaps for O3a / O3b runs")

parser.add_argument("--run", choices=["O3a", "O3b", "O4a", "O4b", "O4c"], required=True, help="Observing run (O3a, O3b, O4a, O4b or O4c)")
parser.add_argument("--ifo", choices=["L1", "H1", "V1"], default="L1", help="Interferometer (default: L1)")
parser.add_argument("--job", required=True, help="Job ID")
parser.add_argument("--num_jobs", required=True, help="Number of statistics jobs the run's gaps are split into")
parser.add_argument("--work_dir", default="/home/melissa.lopez/gwpy-experiments/condor_clean/")
parser.add_argument("--sample", type=int, default=0, help="test a random sample of this many of the run's gaps "
                    "(0: all of them)")

args = parser.parse_args()
SAMPLE_SEED = 0  # changing it changes which gaps a sampled run tests

cut.directory_exists(os.path.join(args.work_dir, f'{str(args.run)}_{str(args.ifo)}'))

job, num_jobs = int(args.job), int(args.num_jobs)
out_file = os.path.join(args.work_dir, f'{args.run}_{args.ifo}', f'pre_clean_segments_{args.run}_{args.ifo}_{args.job}_{utils.TAG}.csv')
gaps = np.load(os.path.join(args.work_dir, f'{str(args.run)}_{str(args.ifo)}',f'cleangaps_{args.run}_{args.ifo}.npy'))
if 0 < args.sample < len(gaps):
    # V1 has ~2 million gaps: a random sample is enough. The fixed seed draws the same sample in every job, so the
    # jobs split one sample between them; sorted, a job's gaps stay in time order (download_frames relies on it)
    rng = np.random.default_rng(SAMPLE_SEED)
    chosen = np.sort(rng.choice(len(gaps), size=args.sample, replace=False))
    gaps = gaps[chosen]
# The run's gaps are split into num_jobs nearly equal parts, and this job takes part number job: the DAG is written
# before get_gaps.py runs, so it fixes the number of jobs, not the number of gaps per job
gaps_ = np.array_split(gaps, num_jobs)[job]
gaps_ = pd.DataFrame(gaps_, columns=['start_time', 'end_time'])
if gaps_.empty:  # more jobs than gaps: nothing to do, but an (empty) file so that the job counts as done
    gaps_.assign(p_values=[]).to_csv(out_file)
    sys.exit(0)

# Data quality (DQ) segments, fetched once from GWOSC by get_dq_segments.py: hundreds of jobs querying GWOSC at once
# are refused
segments = pd.read_csv(os.path.join(args.work_dir, f'{args.run}_{args.ifo}', f'dq_segments_{args.run}_{args.ifo}.csv'))

# Check if each row in df2 falls within any interval in df1
mask = gaps_.apply(lambda row: ((segments['start_time'] <= row['start_time']) & (segments['end_time'] >= row['end_time'])).any(), axis=1)

# Filter df2 to get only matching rows
gaps_dq = gaps_[mask]
gaps_np = np.array([gaps_dq['start_time'], gaps_dq['end_time']])
print(gaps_np.shape, f"gaps inside the DQ segments, job {job} of {num_jobs}")
p_values = utils.process_gaps(args.ifo, args.run, gaps_np,
                              scratch=2, plot=False)
#print(gaps_dq['start_time'].values, gaps_dq['end_time'].values)
print(p_values)
gaps_dq['p_values'] = p_values

gaps_dq.to_csv(out_file)
