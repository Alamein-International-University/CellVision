# Report edits needed after the rerun

* Abstract, Sec. V-A, Conclusion: replace "Pipeline C ... outperforming" by the pipeline
  chosen in `configs/final.yaml`; quote IoU, mAP and count error, and the paired 95 % CI from
  notebook 02. If the gain over Baseline 2 is smaller than its confidence interval, write
  "no clear gain".
* Remove the sentence "Pipeline C generalizes best on the unseen test split because ...":
  Pipeline A was never evaluated on the test split, so it cannot be supported.
* Sec. IV-D ABL-001: the ablation now truly disables CLAHE (`use_clahe=False`). Update the
  numbers. Add ABL-004 (no median) and ABL-005 (watershed) to Table I.
* Sec. VI-B: only claim "pytest suites" after `python -m pytest` passes in the repository
  (it now does); keep the file name `tests/test_modules.py`.
* Replace every metric table with the new `mean_map` and `mean_count_err` columns.
* Sec. V-B: update the failure categories from `experiments/test_results/failure_summary.json`.
* Add one sentence on AI-assistant use (the course rules require it) and the contribution
  table must list each member's real commits.
