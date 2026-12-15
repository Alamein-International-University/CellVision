# Steps that need the real dataset (cannot be done from code alone)

1. `python -m pytest -q` must pass on your machine.
2. `python -m src.evaluate --mode dev --reset-log`   -> new log, `configs/final.yaml`.
3. Read `experiments/experiment_log.csv`. The final pipeline is whatever has the best dev mAP.
4. `python -m src.evaluate --mode test --force-test` -> the old test run (archived in
   `experiments/archive_before_fixes/`) used the old code, so say in the report that an
   earlier exploratory test run existed and that the final numbers come from a second run
   after the dev-only selection.
5. Execute both notebooks top to bottom and commit them with outputs.
6. Update the report (see report/REPORT_FIXES.md), rebuild the PDF, tag `v1.0`.

## Still needed from the team (cannot be done by code)
1. Download DSB2018 (`python data/download_data.py` or see data/README.md), then
   `python -m src.evaluate --mode dev --reset-log` and, once, `--mode test`.
2. Run both notebooks on the real data and commit them executed.
3. Report: add a block diagram with dtypes per pipeline, Deployment and Limitations
   sections, honest wording on the test gain, and disclose the earlier test run
   (archived in experiments/archive_before_fixes/). Keep it 8-10 pages.
4. Slides in report/, contribution table, each member at least 2 NumPy implementations
   and 1 experiment, commits from each member's own account via PRs, tag v1.0.
