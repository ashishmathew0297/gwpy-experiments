import configparser
import os
from pathlib import Path
import condor_utils as cut
import sys
import math
import numpy as np

cfg = configparser.ConfigParser()
cfg.read("workflow.ini")

# -----------------------
# GLOBALS
# -----------------------
python = cfg["GLOBAL"]["python"]
work_dir = cfg["GLOBAL"]["work_dir"]
repo_dir = cfg["GLOBAL"]["repo_dir"]
# the run can be given on the command line (python make_dag.py O3b), else workflow.ini's
run = sys.argv[1] if len(sys.argv) > 1 else cfg["GLOBAL"]["run"].replace("'","")
ifo = cfg["GLOBAL"]["ifo"].replace("'","")

condor_dir = cfg["CONDOR"]["condor_dir"]
log_dir = os.path.join(cfg["CONDOR"]["log_dir"], f'{run}_{ifo}') + '/'  # one folder per run: the jobs' names repeat

cut.directory_exists(condor_dir)
cut.directory_exists(cfg["CONDOR"]["log_dir"])
cut.directory_exists(log_dir)
    
accounting_group = cfg["CONDOR"]["accounting_group"]
mem = cfg.getint("CONDOR", "request_memory")
disk = cfg.getint("CONDOR", "request_disk")

dag_lines, vars_lines = [], []
dag_file = f"{work_dir}/main_{run}_{ifo}.dag"  # one DAG per run, so several can run at once

# # -----------------------
# # TRAINING SUBDAG
# # -----------------------
gaps = cfg['GAPS']
kwargs = {"work_dir": "work_dir", "run": "run", "ifo": "ifo"} # to generate sh and sub files
kwargs_dag = {"work_dir": work_dir, "run": run, "ifo":ifo} # to generate dag
args_sh, args_sub = cut.python_args(kwargs), cut.sub_args(kwargs)

# The number of statistics jobs depends on the gaps, so they must exist before the DAG is written: run get_gaps.py
# first (it reads the run's production Omicron triggers). They do not depend on the strain channel, so v2 reuses them.
np_file_name = os.path.join(work_dir, f'{run}_{ifo}', f'cleangaps_{run}_{ifo}.npy')
if not os.path.exists(np_file_name):
    sys.exit(f'No gaps for {run} {ifo} ({np_file_name}): run first\n'
             f'  python {repo_dir}{gaps["script"]} --run {run} --ifo {ifo} --work_dir {work_dir}')
open(dag_file, 'w').close()  # a new DAG file, written below

# the .subs are shared by every run's DAG: their log folder comes from each node's VARS, not from this run
sub_log_dir = os.path.join(cfg['CONDOR']['log_dir'], '$(run)_$(ifo)') + '/'

# # -----------------------
# # DQ SEGMENTS: one job, the parent of every statistics job
# # -----------------------
# The run's DQ segments are fetched from GWOSC once and saved; the statistics jobs read the file. Hundreds of jobs
# querying GWOSC at once are refused, so they must not fetch the segments themselves.
dq = cfg['DQ']
kwargs = {"work_dir": "work_dir", "run": "run", "ifo": "ifo"} # to generate sh and sub files
kwargs_dag = {"PID": 0, "work_dir": work_dir, "run": run, "ifo": ifo} # PID names its .out and .err
args_sh, args_sub = cut.python_args(kwargs), cut.sub_args(kwargs)
dq_name = cut.create_sh(dq['script'], repo_dir=repo_dir, arguments=args_sh, work_dir=work_dir)
cut.create_sub(dq['script'], args_sub, sub_log_dir, accounting_group, mem, disk, work_dir, repo_dir, dq_name)
cut.create_dag_file(dq['script'], dag_file, [0], kwargs_dag, work_dir, j=1, name=dq_name, mode='a')
dq_node = cut.node_name(dq['script'])

# # -----------------------
# # STATS SUBDAG
# # -----------------------

np_file = np.load(np_file_name)

stats = cfg['STATS']
num_gaps = int(stats['num_gaps'])
jobs = math.ceil(len(np_file)/num_gaps)

kwargs = {"work_dir": "work_dir", "run": "run", "ifo": "ifo", "job":"job", "num_gaps": "num_gaps"} # to generate sh and sub files
kwargs_dag = {"PID":None, "job":None, "work_dir": work_dir, "run": run, "ifo": ifo, "num_gaps": num_gaps} # to generate dag
args_sh, args_sub = cut.python_args(kwargs), cut.sub_args(kwargs)

items_stats = np.arange(jobs)
print(items_stats)
name = cut.create_sh(stats['script'], repo_dir=repo_dir, arguments=args_sh, work_dir=work_dir)
cut.create_sub(stats['script'], args_sub, sub_log_dir, accounting_group, mem, disk, work_dir, repo_dir, name)
cut.create_dag_file(stats['script'], dag_file, items_stats, kwargs_dag, work_dir, j=1, name=name, mode='a') # appending lines
# every statistics job waits for the DQ segments: it starts only if the DQ job succeeded
stats_nodes = [cut.node_name(stats['script'], count) for count in range(len(items_stats))]
cut.dependencies([dq_node], stats_nodes, dag_file, mode='a')

# A rolling limit on the statistics jobs, so that a run does not flood the cluster nor read the frames all at once:
# DAGMan keeps at most max_jobs of them in the queue and submits the next when one ends
max_jobs = cfg.getint('STATS', 'max_jobs')
with open(dag_file, 'a') as f:
    for node in stats_nodes:
        f.write(f'CATEGORY {node} stats\n')
    f.write(f'MAXJOBS stats {max_jobs}\n')


# All done
print('condor_submit_dag', dag_file)

