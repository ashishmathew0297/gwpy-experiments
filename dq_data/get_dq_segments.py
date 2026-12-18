import argparse
import os
import clean_data_utils as utils
import condor_utils as cut
from dq_utils import get_DQ_segments

# Fetch the run's data-quality segments from GWOSC once, on the submit node, and save them: the statistics jobs read
# this file. Hundreds of jobs querying GWOSC at once are refused ("Too much trials"), so they must not fetch them.
parser = argparse.ArgumentParser(description="Save the GWOSC data-quality segments of a run")
parser.add_argument("--run", choices=["O3a", "O3b", "O4a", "O4b", "O4c"], required=True, help="Observing run (O3a, O3b, O4a, O4b or O4c)")
parser.add_argument("--ifo", choices=["L1", "H1", "V1"], default="L1", help="Interferometer (default: L1)")
parser.add_argument("--work_dir", default="/home/melissa.lopez/gwpy-experiments/condor_clean/")
args = parser.parse_args()

run_dir = os.path.join(args.work_dir, f'{args.run}_{args.ifo}')
cut.directory_exists(run_dir)
start, end = utils.get_segment(args.run)
segments = get_DQ_segments(args.ifo, start, end, args.run)
out_file = os.path.join(run_dir, f'dq_segments_{args.run}_{args.ifo}.csv')
segments.to_csv(out_file, index=False)
print(f'{out_file}: {len(segments)} segments')
