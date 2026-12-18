"""Write one DAG for the clean-data statistics of one or more runs.

    python make_dag.py O3a O3b O4a O4b    # condor_clean/main_O3a-O3b-O4a-O4b_L1.dag
    python make_dag.py O4a                # condor_clean/main_O4a_L1.dag
    python make_dag.py                    # the run of workflow.ini

Per run, one job (<run>_GET) fetches the DQ segments from GWOSC and is the parent of the run's statistics jobs
(<run>_STAT0, <run>_STAT1, ...): they start only once the segments are saved. All the statistics jobs, of every run,
share one category capped at max_jobs (workflow.ini): DAGMan keeps at most that many in the queue at once.
"""
import configparser
import math
import os
import sys

import numpy as np

import condor_utils as cut

cfg = configparser.ConfigParser()
cfg.read("workflow.ini")

# -----------------------
# GLOBALS
# -----------------------
work_dir = cfg["GLOBAL"]["work_dir"]
repo_dir = cfg["GLOBAL"]["repo_dir"]
# the runs can be given on the command line, else workflow.ini's
runs = sys.argv[1:] if len(sys.argv) > 1 else [cfg["GLOBAL"]["run"].replace("'", "")]
ifo = cfg["GLOBAL"]["ifo"].replace("'", "")

accounting_group = cfg["CONDOR"]["accounting_group"]
mem = cfg.getint("CONDOR", "request_memory")
disk = cfg.getint("CONDOR", "request_disk")
num_gaps = cfg.getint("STATS", "num_gaps")
max_jobs = cfg.getint("STATS", "max_jobs")

cut.directory_exists(cfg["CONDOR"]["condor_dir"])
cut.directory_exists(cfg["CONDOR"]["log_dir"])

# The number of statistics jobs depends on the gaps, so they must exist before the DAG is written: run get_gaps.py
# first (it reads the run's production Omicron triggers). They do not depend on the strain channel, so v2 reuses them.
gap_files = {}
for run in runs:
    gap_files[run] = os.path.join(work_dir, f'{run}_{ifo}', f'cleangaps_{run}_{ifo}.npy')
    if not os.path.exists(gap_files[run]):
        sys.exit(f'No gaps for {run} {ifo} ({gap_files[run]}): run first\n'
                 f'  python {repo_dir}{cfg["GAPS"]["script"]} --run {run} --ifo {ifo} --work_dir {work_dir}')
    cut.directory_exists(os.path.join(cfg["CONDOR"]["log_dir"], f'{run}_{ifo}'))  # one log folder per run

# -----------------------
# SH AND SUB FILES, shared by every run: the run, the job and the log folder come from each node's VARS
# -----------------------
sub_log_dir = os.path.join(cfg['CONDOR']['log_dir'], '$(run)_$(ifo)') + '/'

dq_script = cfg['DQ']['script']
dq_kwargs = {"work_dir": "work_dir", "run": "run", "ifo": "ifo"}
dq_name = cut.create_sh(dq_script, repo_dir=repo_dir, arguments=cut.python_args(dq_kwargs), work_dir=work_dir)
cut.create_sub(dq_script, cut.sub_args(dq_kwargs), sub_log_dir, accounting_group, mem, disk, work_dir, repo_dir,
               dq_name)

stats_script = cfg['STATS']['script']
stats_kwargs = {"work_dir": "work_dir", "run": "run", "ifo": "ifo", "job": "job", "num_gaps": "num_gaps"}
stats_name = cut.create_sh(stats_script, repo_dir=repo_dir, arguments=cut.python_args(stats_kwargs),
                           work_dir=work_dir)
cut.create_sub(stats_script, cut.sub_args(stats_kwargs), sub_log_dir, accounting_group, mem, disk, work_dir,
               repo_dir, stats_name)

# -----------------------
# THE DAG
# -----------------------
dag_lines = [f"# clean-data statistics of {' '.join(runs)} ({ifo}); made by dq_data/make_dag.py"]
all_stats_nodes = []
for run in runs:
    # one job fetches the run's DQ segments from GWOSC and saves them; the statistics jobs read the file, as
    # hundreds of jobs querying GWOSC at once are refused
    dq_node = f"{run}_GET"
    dag_lines = cut.job(dq_node, dag_lines, f"{work_dir}{dq_name}.sub")
    dag_lines = cut.vars_(dq_node, dag_lines, {"PID": "dq", "work_dir": work_dir, "run": run, "ifo": ifo})

    jobs = math.ceil(len(np.load(gap_files[run])) / num_gaps)
    stats_nodes = []
    for job in range(jobs):
        node = f"{run}_STAT{job}"
        dag_lines = cut.job(node, dag_lines, f"{work_dir}{stats_name}.sub")
        # PID names the job's .out and .err files in the run's log folder
        node_vars = {"PID": job, "job": job, "work_dir": work_dir, "run": run, "ifo": ifo, "num_gaps": num_gaps}
        dag_lines = cut.vars_(node, dag_lines, node_vars)
        dag_lines.append(f"CATEGORY {node} stats")
        stats_nodes.append(node)
    # every statistics job of the run waits for its DQ segments: it starts only if the DQ job succeeded
    dag_lines.append(f"PARENT {dq_node} CHILD {' '.join(stats_nodes)}")
    print(f"{run}: 1 DQ job and {jobs} statistics jobs")
    all_stats_nodes += stats_nodes

# a rolling limit over all runs, so that the DAG does not flood the cluster nor read the frames all at once: DAGMan
# keeps at most max_jobs statistics jobs in the queue and submits the next when one ends
dag_lines.append(f"MAXJOBS stats {max_jobs}")

dag_file = os.path.join(work_dir, f"main_{'-'.join(runs)}_{ifo}.dag")
with open(dag_file, 'w') as f:
    f.write('\n'.join(dag_lines) + '\n')
print(f'{dag_file}: {len(all_stats_nodes)} statistics jobs, at most {max_jobs} at once')
print('condor_submit_dag', dag_file)
