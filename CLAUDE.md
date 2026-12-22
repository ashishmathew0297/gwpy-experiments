# Coding preferences

I want to understand and maintain every line of code you write. Readability beats cleverness.

## Style
- Follow PEP 8. Run `ruff check --line-length 120` after editing Python files (this repo has no ruff config).
- Use descriptive names (`snr_threshold`, not `thr`). No single-letter names except loop indices.
- Add type hints to function signatures.
- Write NumPy-style docstrings for public functions and classes.

## Simplicity
- Prefer the simplest solution that works. No premature abstraction, no extra classes or
  design patterns unless they solve a real problem now.
- Keep functions short and doing one thing (aim for under ~40 lines).
- Avoid deep nesting; use early returns.
- No clever one-liners, nested comprehensions or chained lambdas when a plain loop is clearer.
- Don't add dependencies without asking me first.
- Reuse existing code in the repo before writing new helpers.

## Comments
- Comment the *why*, not the *what*.
- Explain non-obvious physics/maths choices (units, conventions, normalisations).

## Explanations
- Explain as to a physics student, with mathematical rigour: define every symbol, state the assumptions, derive the
  result, and say what is exact, approximate or untested.
- Put the full mathematical description (definitions, assumptions, derivation) before the results, in notes and
  in replies, with the detail suitable for a physics bachelor.
- Use the notation of the paper a method comes from (e.g. Omicron: Robinet et al. 2020), and say where ours differs.

## Workflow
- Before a big change, briefly outline the plan and wait for my OK.
- After making changes, give me a short summary: what changed, where, and why.
- Make small, focused changes rather than rewriting whole files.
- Flag every removal before making it: a deleted file, or code taken out of a file (a function, a block, a fallback). Say what goes and why, and show it; never hide a removal inside a larger edit.
- If something is ambiguous, ask instead of guessing.
- When something that used to work breaks, first diff the current code against the last version written by me or my
  collaborators, not by Claude (an earlier commit, the original repo or a file I point to; `git log` shows the
  authors), and read what changed; only then run tests or experiments. Claude's own intermediate versions are not the
  reference: they may carry the bug.

## This repo
- gwpy-experiments is shared with Ashish Mathew, who wrote most of it: `git log` shows whose code a file is. Commit
  directly on `main`, no feature branches; I push myself.
- Its style: 120 columns, mostly single quotes in `dq_data/`. Leave existing lint findings alone, and don't run
  `ruff format` on files you didn't write.
- The code runs in the IGWN conda environment (`/cvmfs/software.igwn.org/conda`, `conda activate igwn`) at LLO, LHO,
  CIT and Cascina: use only what it has, and nothing that needs a newer Python than it ships.
- `dq_data/` (clean-gap p-values) runs as HTCondor DAGs:
  - one flat DAG with explicit `PARENT`/`CHILD`, no nested DAGs; `MAXJOBS` caps the jobs that read frames or call
    a web service (GWOSC refuses hundreds of jobs at once);
  - no `getenv` in submit files: the job script activates the IGWN environment, and every variable a job needs
    (e.g. `GWDATAFIND_SERVER`) is set in `environment`, from the site's `workflow*.ini`;
  - the jobs must not rely on a shared file system: CIT's execute nodes see `/ceph` but not `/home` or `/scratch`,
    so code and inputs go in with `transfer_input_files` and outputs come back with `transfer_output_files`;
  - each detector's p-values are on the strain its Omicron triggers were made on; a change of method changes `TAG`
    in `clean_data_utils.py`, so files of two versions never mix;
  - Cascina has no HTCondor: commands there run with `nohup` and a log, and must not hold all of a run in memory.
- Shells: LLO is zsh, ldas-osg (CIT) is tcsh, Cascina is bash: give commands for the shell of the machine they run on.
