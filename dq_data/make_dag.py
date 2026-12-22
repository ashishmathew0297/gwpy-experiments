"""Write one DAG for the clean-data statistics of one or more runs.

    python make_dag.py O3a O3b O4a O4b    # condor_clean/main_O3a-O3b-O4a-O4b_L1.dag
    python make_dag.py O4a                # condor_clean/main_O4a_L1.dag
    python make_dag.py                    # the run of workflow.ini
    python make_dag.py O3a O3b --ifo V1 --skip-gaps   # V1: the gaps were made at Cascina (README)
    python make_dag.py O3a O3b O4b --ifo V1 --skip-gaps --sample 100000 --config workflow_cit.ini   # at CIT
    python make_dag.py O3a O3b O4a O4b --ifo H1 --gaps-only --config workflow_lho.ini   # LHO: only the gaps

The full workflow, per run:

    <run>_GAPS --+
                 +--> <run>_STAT0 ... <run>_STAT<num_jobs - 1> --> <run>_MERGE
    <run>_GET  --+

    <run>_GAPS: get_gaps.py, the gaps between the run's Omicron triggers
    <run>_GET: get_dq_segments.py, the DQ segments from GWOSC
    <run>_STAT<k>: statistic_computation.py, the p-values of part k of the gaps
    <run>_MERGE: merge_gaps.py

The gaps and the DQ segments do not depend on each other, so they run in parallel; each statistics job starts only
once both are saved, and takes one of num_jobs parts of the run's gaps. All the statistics jobs, of every run, share
one category capped at max_jobs (workflow.ini): DAGMan keeps at most that many in the queue at once.
<run>_MERGE gathers the run's job files into dq_data/pre_clean_segments_<run>_<ifo>_<TAG>.csv, once all its
statistics jobs succeeded.

With --skip-gaps there is no <run>_GAPS: the gaps file, <work_dir>/<run>_<ifo>/cleangaps_<run>_<ifo>.npy, must
already be there. For V1, whose Omicron triggers are only at Cascina, it is made there and brought over OSDF.
With --gaps-only there are only the <run>_GAPS jobs: the gaps are made where the triggers are (LHO for H1) and the
statistics run at CIT, which has every detector's frames on disk.
--config chooses the site's settings (workflow.ini: LLO; workflow_cit.ini: CIT; workflow_lho.ini: LHO).
"""
import argparse
import configparser
import os
import sys

import condor_utils as cut

parser = argparse.ArgumentParser(description="Write the DAG of the clean-data statistics")
parser.add_argument("runs", nargs="*", help="runs, e.g. O3a O3b (default: the config's)")
parser.add_argument("--ifo", help="detector (default: the config's)")
parser.add_argument("--skip-gaps", action="store_true", help="use the gaps files already in place: no GAPS node")
parser.add_argument("--gaps-only", action="store_true", help="only the GAPS nodes (no DQ, statistics or merge)")
parser.add_argument("--sample", type=int, default=0, help="test a random sample of this many gaps per run (0: all)")
parser.add_argument("--config", default="workflow.ini", help="the site's settings (default: workflow.ini, LLO)")
args = parser.parse_args()
if args.skip_gaps and args.gaps_only:
    sys.exit('--skip-gaps and --gaps-only together leave nothing to do')

cfg = configparser.ConfigParser()
if not cfg.read(args.config):
    sys.exit(f'{args.config} not found')

# -----------------------
# GLOBALS
# -----------------------
work_dir = cfg["GLOBAL"]["work_dir"]
repo_dir = cfg["GLOBAL"]["repo_dir"]
runs = args.runs or [cfg["GLOBAL"]["run"].replace("'", "")]
ifo = args.ifo or cfg["GLOBAL"]["ifo"].replace("'", "")

accounting_group = cfg["CONDOR"]["accounting_group"]
mem = cfg.getint("CONDOR", "request_memory")
disk = cfg.getint("CONDOR", "request_disk")
num_jobs = cfg.getint("STATS", "num_jobs")
max_jobs = cfg.getint("STATS", "max_jobs")
# the IGWN pool site the jobs must run at (CIT, whose nodes see the frames); none on a local pool (LLO, LHO)
desired_sites = cfg["CONDOR"].get("desired_sites", "")

cut.directory_exists(work_dir)

cut.directory_exists(cfg["CONDOR"]["condor_dir"])
cut.directory_exists(cfg["CONDOR"]["log_dir"])

for run in runs:
    cut.directory_exists(os.path.join(cfg["CONDOR"]["log_dir"], f'{run}_{ifo}'))  # one log folder per run
    gaps_file = os.path.join(work_dir, f'{run}_{ifo}', f'cleangaps_{run}_{ifo}.npy')
    if args.skip_gaps and not os.path.exists(gaps_file):
        sys.exit(f'--skip-gaps: {gaps_file} is missing')

# -----------------------
# SH AND SUB FILES, shared by every run: the run, the job and the log folder come from each node's VARS
# -----------------------
sub_log_dir = os.path.join(cfg['CONDOR']['log_dir'], '$(run)_$(ifo)') + '/'
# the jobs get no environment from the submitting shell (no getenv): gwdatafind needs its server named
job_environment = f"GWDATAFIND_SERVER={cfg['GLOBAL']['datafind_server']};"

# get_gaps.py, get_dq_segments.py and merge_gaps.py take the same arguments
gaps_script = cfg['GAPS']['script']
gaps_kwargs = {"work_dir": "work_dir", "run": "run", "ifo": "ifo"}
gaps_name = cut.create_sh(gaps_script, repo_dir=repo_dir, arguments=cut.python_args(gaps_kwargs), work_dir=work_dir)
cut.create_sub(gaps_script, cut.sub_args(gaps_kwargs) + job_environment, sub_log_dir, accounting_group, mem, disk, work_dir, repo_dir,
               gaps_name, desired_sites)

dq_script = cfg['DQ']['script']
dq_kwargs = {"work_dir": "work_dir", "run": "run", "ifo": "ifo"}
dq_name = cut.create_sh(dq_script, repo_dir=repo_dir, arguments=cut.python_args(dq_kwargs), work_dir=work_dir)
cut.create_sub(dq_script, cut.sub_args(dq_kwargs) + job_environment, sub_log_dir, accounting_group, mem, disk, work_dir, repo_dir,
               dq_name, desired_sites)

merge_script = cfg['MERGE']['script']
merge_name = cut.create_sh(merge_script, repo_dir=repo_dir, arguments=cut.python_args(gaps_kwargs), work_dir=work_dir)
cut.create_sub(merge_script, cut.sub_args(gaps_kwargs) + job_environment, sub_log_dir, accounting_group, mem, disk, work_dir, repo_dir,
               merge_name, desired_sites)

stats_script = cfg['STATS']['script']
stats_kwargs = {"work_dir": "work_dir", "run": "run", "ifo": "ifo", "job": "job", "num_jobs": "num_jobs",
                "sample": "sample"}
stats_name = cut.create_sh(stats_script, repo_dir=repo_dir, arguments=cut.python_args(stats_kwargs),
                           work_dir=work_dir)
cut.create_sub(stats_script, cut.sub_args(stats_kwargs) + job_environment, sub_log_dir, accounting_group, mem, disk, work_dir,
               repo_dir, stats_name, desired_sites)

# -----------------------
# THE DAG
# -----------------------
dag_lines = [f"# clean-data statistics of {' '.join(runs)} ({ifo}); made by dq_data/make_dag.py"]
all_stats_nodes = []
for run in runs:
    # one job finds the gaps between the run's Omicron triggers, unless they are already there
    parents = []
    if not args.skip_gaps:
        gaps_node = f"{run}_GAPS"
        dag_lines = cut.job(gaps_node, dag_lines, f"{work_dir}{gaps_name}.sub")
        dag_lines = cut.vars_(gaps_node, dag_lines, {"PID": "gaps", "work_dir": work_dir, "run": run, "ifo": ifo})
        parents.append(gaps_node)
    if args.gaps_only:
        print(f"{run}: 1 gaps job")
        continue

    # one job fetches the run's DQ segments from GWOSC and saves them; the statistics jobs read the file, as
    # hundreds of jobs querying GWOSC at once are refused
    dq_node = f"{run}_GET"
    dag_lines = cut.job(dq_node, dag_lines, f"{work_dir}{dq_name}.sub")
    dag_lines = cut.vars_(dq_node, dag_lines, {"PID": "dq", "work_dir": work_dir, "run": run, "ifo": ifo})
    parents.append(dq_node)

    stats_nodes = []
    for job in range(num_jobs):
        node = f"{run}_STAT{job}"
        dag_lines = cut.job(node, dag_lines, f"{work_dir}{stats_name}.sub")
        # PID names the job's .out and .err files in the run's log folder
        node_vars = {"PID": job, "job": job, "work_dir": work_dir, "run": run, "ifo": ifo, "num_jobs": num_jobs,
                     "sample": args.sample}
        dag_lines = cut.vars_(node, dag_lines, node_vars)
        dag_lines.append(f"CATEGORY {node} stats")
        stats_nodes.append(node)
    # every statistics job of the run waits for its gaps and its DQ segments: it starts only if both jobs succeeded
    dag_lines.append(f"PARENT {' '.join(parents)} CHILD {' '.join(stats_nodes)}")

    # one job merges the run's statistics once all of them succeeded
    merge_node = f"{run}_MERGE"
    dag_lines = cut.job(merge_node, dag_lines, f"{work_dir}{merge_name}.sub")
    dag_lines = cut.vars_(merge_node, dag_lines, {"PID": "merge", "work_dir": work_dir, "run": run, "ifo": ifo})
    dag_lines.append(f"PARENT {' '.join(stats_nodes)} CHILD {merge_node}")
    print(f"{run}: {len(parents) - 1} gaps job, 1 DQ job, {num_jobs} statistics jobs and 1 merge job")
    all_stats_nodes += stats_nodes

# a rolling limit over all runs, so that the DAG does not flood the cluster nor read the frames all at once: DAGMan
# keeps at most max_jobs statistics jobs in the queue and submits the next when one ends
if all_stats_nodes:
    dag_lines.append(f"MAXJOBS stats {max_jobs}")

dag_file = os.path.join(work_dir, f"main_{'-'.join(runs)}_{ifo}.dag")
with open(dag_file, 'w') as f:
    f.write('\n'.join(dag_lines) + '\n')
print(f'{dag_file}: {len(all_stats_nodes)} statistics jobs, at most {max_jobs} at once')
print('condor_submit_dag', dag_file)
