# FD roundoff vs truncation (issue #46)

Diagnosis for whether dense-grid pointwise FD misses are float64 roundoff-limited.

- Rule and results: `../issue-46-boundary-derivatives-test-plan.md` §E
- Measure + plot: `python measure_fd_roundoff.py` (needs `matplotlib`, `numpy`, `jax`)
- Outputs: `standin_error_vs_N.csv`, `diagnosis_summary.txt`,
  `error_vs_N_{boundary,interior}.{pdf,svg,png}`

No certified-field arrays were available under the case-study `results/` tree
(JSON only); plots use the analytic stand-in from the test plan.
