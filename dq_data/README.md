### Instructions

In this folder we acquire clean and glitch data following CAT2 data quality (see [my thesis](https://research-portal.uu.nl/ws/portalfiles/portal/245781352/phddissertationmelissalopez%20-%206739e41d4dc0a.pdf) p. 33 and references therein.).

#### Clean data

To get the clean data first we need to get the segments where there is no Omicron triggers. Afterwards, we compute the p-value for each segment using `glitchfind` code. The workflow to get clean data is `get_gaps.py --> get_dq_segments.py --> statistic_computation.py --> merge_gaps.py`; in the DAG, one `get_dq_segments.py` job fetches the run's DQ segments from GWOSC and is the parent of every `statistic_computation.py` job (GWOSC refuses hundreds of jobs querying it at once). The final product is a `csv` file containing all clean segments with their respetive p-values. Note that if a p-value <= 0.05 the data is not considered clean and cannot be used.

- How to run: With `workflow.uni` and `make_dag.py` we create a DAG to process `get_gaps.py --> statistic_computation.py`. Relevant arguments are `run` and `ifo`. `python make_dag.py O3a O3b O4a O4b` writes one DAG with the full workflow of all four runs: per run, `get_gaps.py` and `get_dq_segments.py` in parallel, then `num_jobs` (200) `statistic_computation.py` jobs, each on one part of the gaps, then `merge_gaps.py`; at most `max_jobs` (50) statistics jobs in the queue at once. `merge_gaps.py` reads every `_v2` job file of the run, so remove the old ones before a new submission. Note that you can only get Omicron information from the actual `ifo` and not CIT. Once your DAG is created, before submission we need to run `htgettoken -a vault.ligo.org -i igwn` to get an scitoken. This token only works for 3h, so otherwise we need computing help if the job is too long.

- Misc: Info about calibration in O4 is [here](https://wiki.ligo.org/LSC/JRPComm/ObsRun4#A_42Calibrated_strain_channels_42)

## V1

Virgo's Omicron triggers are ROOT files at Cascina, which has no HTCondor, so the gaps are made there and the rest
runs at CIT. At Cascina (igwn env, which has uproot): `python dq_data/get_gaps.py --run O3a --ifo V1 --work_dir <dir>`,
then `pelican object put` the `cleangaps_O3a_V1.npy` to OSDF staging. At CIT: `pelican object get` it into
`/scratch/melissa.lopez/dq_work/O3a_V1/`, then `python make_dag.py O3a --ifo V1 --skip-gaps --sample 100000 --config
workflow_cit.ini`. The strain is the triggers' own channel, `V1:Hrec_hoft_16384Hz`, from CIT's online frames
(`V1Online` for O3, `HoftOnline` for O4), as L1's and H1's p-values use their triggers' strain.
Note: Virgo stores this h(t) as float32, whose spectrum underflows to 0 and makes the whitening NaN; `process_gaps`
converts it to float64 (before `a17252b`, every V1 gap failed this way).

## CIT and LHO

The statistics of every detector can run at CIT, whose execute nodes see all the frames on `/ceph/mirror` (L1's
O4a included, and Virgo's online frames): `make_dag.py ... --config workflow_cit.ini` keeps the jobs at CIT
(`MY.DESIRED_Sites = "LIGO-CIT"`) and writes to `/scratch/melissa.lopez/dq_work/` (purged after 30 days). The gaps
are made where the triggers are (`--gaps-only --config workflow_lho.ini` at LHO, LLO's DAG, Cascina for V1) and
brought to CIT over OSDF. `--sample N` tests a fixed random sample of N gaps per run (V1 has ~2 million).

Since v3 (`TAG` in `clean_data_utils.py`) every detector's p-values are on the strain its Omicron triggers were made
on: O3 L1/H1 from the online `GDS-CALIB_STRAIN` (`*_HOFT_C00`), O4 from `GDS-CALIB_STRAIN_CLEAN`, V1 from
`V1:Hrec_hoft_16384Hz`. v2 read O3 from the 60 Hz-subtracted C01.
