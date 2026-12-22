import numpy as np
import os


def directory_exists(dir_path: str) -> None:
    """Creates directory if it doesn't exist."""
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)  # parents too: /scratch/<user>/dq_work/ at CIT

def create_sh(script_name: str, arguments: str, work_dir: str) -> str:
    """
    Create the shell (.sh) script HTCondor runs for a python script, and return its base name.

    The jobs see no shared file system (CIT's execute nodes see neither /home nor /scratch): the code and the inputs
    come with the job (transfer_input_files) into its scratch folder, and HTCondor sends back the outputs the submit
    file names, from the top of that folder. The python scripts read and write <work_dir>/<run>_<ifo>/, so the job
    uses its own folder as work_dir (arguments carry --work_dir=.), links the inputs into <run>_<ifo>/ and moves the
    outputs up. run and ifo come from the job's environment (the node's VARS).

    Parameters
    ----------
    script_name : str
        Path to the python script (relative to repo_dir), e.g. dq_data/get_gaps.py.
    arguments : str
        Command-line arguments passed to the python script.
    work_dir : str
        Directory where the generated .sh file is written.

    Returns
    -------
    name : str
        Base name of the script (used for the .sub file's name).
    """
    lines = [
        '#!/bin/bash',
        # the job brings no environment (no getenv): it activates the IGWN conda environment itself
        'source /cvmfs/software.igwn.org/conda/etc/profile.d/conda.sh',
        'conda activate igwn',
        'mkdir -p "${run}_${ifo}"',
        # a pattern that matches nothing stays as the literal text "*.npy": hence the -e test
        'for input in *.npy *.csv; do',
        '    if [ -e "$input" ]; then',
        '        ln -sf "../$input" "${run}_${ifo}/$input"',
        '    fi',
        'done',
        f'python3 {os.path.basename(script_name)} {arguments} || exit $?',
        # the outputs are the files the script wrote (not the links to the inputs)
        'for output in "${run}_${ifo}"/*; do',
        '    if [ ! -L "$output" ]; then',
        '        mv "$output" .',
        '    fi',
        'done',
    ]
    name = os.path.splitext(os.path.basename(script_name))[0]
    with open(f"{work_dir}/{name}.sh", 'w') as f:
        f.write('\n'.join(lines) + '\n')
    os.chmod(f"{work_dir}/{name}.sh", 0o755)  # Make the script executable
    return name


def create_sub(name: str, environment: str, log_directory: str, accounting_grp: str, mem: int, disk: int,
               work_dir: str, initialdir: str, inputs: list, outputs: list, remaps: str = '',
               desired_sites: str = '') -> None:
    """
    Create the HTCondor submission (.sub) file of a job, with HTCondor's file transfer (no shared file system).

    Parameters
    ----------
    name : str
        Base name of the job: <work_dir>/<name>.sh is its executable, <work_dir>/<name>.sub is written.
    environment : str
        The job's environment variables, "a=1;b=2;".
    log_directory : str
        Directory of the .out and .err files.
    accounting_grp : str
        Condor accounting group.
    mem, disk : int
        Requested memory and disk (MB).
    work_dir : str
        Directory of the .sh and .sub files and of the shared CreateJobs.log.
    initialdir : str
        The job's folder on the submit machine (macros allowed, e.g. <work_dir>/$(run)_$(ifo)): relative inputs are
        read from it and the outputs come back to it.
    inputs : list of str
        Files sent to the job: absolute paths (the code) or relative to initialdir.
    outputs : list of str
        Files the job writes at the top of its scratch folder; a missing one puts the job on hold.
    remaps : str
        transfer_output_remaps, "name = /path/name", for an output that goes elsewhere than initialdir.
    desired_sites : str
        IGWN pool site the jobs must run at (e.g. LIGO-CIT, whose execute nodes see the frames on /ceph); empty for a
        local pool.
    """
    lines = [
        'universe              = vanilla',
        f'request_memory        = {mem}',
        f'request_disk          = {disk}',
        f'executable            = {work_dir}{name}.sh',
        f'initialdir            = {initialdir}',
        'should_transfer_files = YES',
        'when_to_transfer_output = ON_EXIT',
        f'transfer_input_files  = {", ".join(inputs)}',
        f'transfer_output_files = {", ".join(outputs)}',
        # HTCondor writes the token of service <name> to .condor_creds/<name>.use: scitokens.use here; read_strain
        # downloads with it when the frames are not on disk
        'use_oauth_services    = scitokens',
        # HTCondor's old environment syntax (no quotes, ";" between variables), as it worked at LLO
        f'environment           = {environment} BEARER_TOKEN_FILE=$$(CondorScratchDir)/.condor_creds/scitokens.use',
        f'output                = {log_directory}{name[:4]}_$(PID).out',  # unique per node, as named in the DAG
        f'error                 = {log_directory}{name[:4]}_$(PID).err',
        f'log                   = {work_dir}CreateJobs.log',
        'notification          = never',
        f'accounting_group      = {accounting_grp}',
    ]
    if remaps:
        lines.append(f'transfer_output_remaps = "{remaps}"')
    if desired_sites:
        lines.append(f'MY.DESIRED_Sites      = "{desired_sites}"')
    lines += ['', 'queue 1']
    with open(f"{work_dir}{name}.sub", 'w') as f:
        f.write('\n'.join(lines) + '\n')


def vars_(node_name, dag_lines, kwargs):
    """
    Add variable definitions and retry policy for a DAG node.

    Parameters
    ----------
    node_name : str
        Name of the DAG node.
    dag_lines : list
        Existing DAG file lines.
    kwargs : dict
        Variables passed into the node.

    Returns
    -------
    Updated dag_lines list.
    """
    line = "VARS {} ".format(node_name)
    line += " ".join(f'{k}="{v}"' for k, v in kwargs.items())
    dag_lines.append(line)
    dag_lines.append(f"RETRY {node_name} 3")  # Allow up to 3 retries on failure
    dag_lines.append(" ")
    return dag_lines

def python_args(kwargs):
    """
    Convert keyword dictionary into Python CLI arguments
    for Condor macro substitution.

    Example:
        {'chunk': 'chunk'} → '--chunk=${chunk}'
    """

    arguments = " ".join(f'--{k}=${v}' for k, v in kwargs.items())
    return arguments

def sub_args(kwargs):
    """
    Convert keyword dictionary into Condor environment assignments.

    Example:
        {'chunk': 'chunk'} → 'chunk=$(chunk);'
    """
    arguments = "".join(f'{k}=$({v});' for k, v in kwargs.items())
    return arguments

def job(node_name, dag_lines, script):
    """
    Add a JOB entry to the DAG file.

    Parameters
    ----------
    node_name : str
        Name of the DAG node.
    script : str
        Path to the .sub file.
    """
    dag_lines.append(f"JOB {node_name} {script}")
    return dag_lines

def node_name(script_name, count=None):
    """
    Return the DAG node name of a script's job: the first 4 letters of the script, uppercase, and the job's count
    when the script has several jobs (e.g. STAT12), as create_dag_file names them.
    """
    base = script_name.split('/')[1][:4].upper()
    if count is None:
        return base
    return f"{base}{count}"

def create_dag_file(script_name, dag_file, items, kwargs, work_dir, j, name, mode) -> None:
    """
    Create (or append to) a DAG file.

    If multiple items are provided, create one DAG node per item.
    Supports tuple expansion for multiple parameter updates.

    Parameters
    ----------
    script_name : str
        Python script name.
    dag_file : str
        Path to DAG file.
    items : list
        List of job parameter values.
    kwargs : dict
        Parameter dictionary for variable substitution.
    work_dir : str
        Directory where .sub file lives.
    j : int
        Offset index used when unpacking tuple items.
    name : str
        Base job name.
    mode : str
        File mode ('w' for write, 'a' for append).
    """
    dag_lines = []
    if len(items) > 1:
        for count, item in enumerate(items):
            # First kwarg key gets loop index
            kwargs[list(kwargs.keys())[0]] = count
            
            # If item is a tuple, unpack into multiple kwargs
            if isinstance(item, tuple) is True:
                print(isinstance(item, tuple), 'item')
                for i  in range(len(item)):
                    kwargs[list(kwargs.keys())[j+i]] = item[i]
            else:
                # Otherwise assign second key
                kwargs[list(kwargs.keys())[1]] = item
            # Unique node name (first 4 letters of script, uppercase)
            node = node_name(script_name, count)  # Make each node name unique
            dag_lines = job(node, dag_lines, f"{os.path.join(work_dir, name)}.sub")
            dag_lines = vars_(node, dag_lines, kwargs)
    else:
        # Unique node name (first 4 letters of script, uppercase)
        node = node_name(script_name)
        dag_lines = job(node, dag_lines, f"{os.path.join(work_dir, name)}.sub")
        dag_lines = vars_(node, dag_lines, kwargs)
    
    with open(dag_file, mode) as f:
        f.write('\n'.join(dag_lines)+ '\n')

def dependencies(parent_nodes, child_nodes, dag_file, mode):
    """
    Define DAG dependencies.

    Creates:
        PARENT parent1 parent2 CHILD child1 child2

    Meaning:
        Children run only after parents finish successfully.
    """
    dag_lines = f"PARENT {' '.join(parent_nodes)} CHILD {' '.join(child_nodes)}"
    with open(dag_file, mode) as f:
        f.write(dag_lines + '\n') # this is already a string, not a list of strings