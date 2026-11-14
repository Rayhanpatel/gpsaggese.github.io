# Milestone 4: Generalization, Curriculum and Real Data

- This report covers how the trained policies hold up on 22 suites of graphs
  unlike their training graphs, the shortcut and confounder checks, the
  curriculum, and two real datasets. It reports stored results: nothing was
  retrained or re-evaluated for it
- Sources: `results/m4/confirmatory_report.json` (22 sealed suites `T_m4_*`
  of 200 graphs, each evaluated once), `results/m4/real_final.json` (the
  final real-data evaluation) and the files named below; the example
  notebook's Part 4 shows them
- The plan `configs/m4_plan.json` fixed the suites, arms, methods and seven
  criteria, and was frozen with the code (`results/m4/FREEZE.json`) before any
  Milestone 4 result. Its note says "Pre-registered": here that means written
  into the plan and frozen in this repository before the results, not
  registered outside it
- Arms: the Milestone 3 policy (5 seeds); a curriculum and a no-curriculum
  policy (3 seeds each, the same number of updates, with the Milestone 4 tool
  set, which adds `mutual_info`; the no-curriculum arm trains only on the
  curriculum's last stage); a policy trained on raw equal-variance data (3
  seeds). Methods: the prototype's rule, `scripted_plus`, PC, GES,
  DirectLiNGAM, sort-by-relatives, and FCI on the confounder suites
- A score is 0 for the identifiable target and -1 for the empty graph
  ([`D1`](03-decisions.md#d1-score-against-the-graph-the-data-can-identify));
  intervals are 95% bootstrap intervals over graphs with the trained seeds held
  fixed, not adjusted for the number of suites

## The Seven Criteria of the Frozen Plan

- The outcome of each criterion fixed in `configs/m4_plan.json`, in either
  direction: what generalizes and the failure modes first, then the
  confounders and the curriculum

## Real Data and the Two Reference Graphs

- Sachs against two published reconstructions, the gap to simulated graphs
  of the same size, and diabetes, which has no reference graph

## What These Results Do Not Show

- **No decoder-only curriculum arm.** No arm trains only the decoder under the
  curriculum, so the curriculum's gain cannot be credited to better test
  choice; in Milestone 3 a decoder-only control recovered almost all of the
  policy's gain (finding 7 of [`07-progress.md`](07-progress.md))
- **Development-only observations** (validation suites): the trained policies
  (Milestone 3, curriculum, no curriculum) make 80-82% independence tests and
  18-20% regressions, and under 0.02% each of direction and mutual-information
  calls (`results/m4/tool_shares_dev.json`); on Gaussian edges the data cannot
  orient, their orientations match the true graph 0.58 of the time against
  the rule's 0.52, a difference not tested (the edge sets differ;
  `results/m4/reversible_orientation_dev.json`)
- **Budget deviation.** The frozen plan says every arm and method is
  evaluated at the matched budget; only the learned policies were. The rule
  and `scripted_plus` ran uncapped, and the classical methods have no tool
  budget. Main-suite mean calls: Milestone 3 policy 66.7, rule 72.5,
  `scripted_plus` 145.9, PC 150.0 tests (147.0 corrected). No criterion
  depends on these budgets: the curriculum test compares two capped policies
  (`results/post_audit/m4_budget_deviation.json`)
- **Withdrawn after the audit.** PC's and GES's diagnostics on the sealed
  suites were computed from one arbitrary DAG extension of their PDAG.
  Orientation accuracy is withdrawn for both on every sealed suite, and PC's
  skeleton F1 on the 15 suites where some output had no extension; GES's
  skeleton F1 stands. Scores and structural distances are unaffected
  (`results/post_audit/m4_conf_pdag_withdrawn.json`), and no notebook cell
  shows a withdrawn value. The diabetes counts above are the corrected ones,
  and PC's test counts are 3 lower than stored
  (`results/post_audit/pc_ci_counts.json`)
- **Scope.** The intervals leave out retraining variation and are not adjusted
  for the 19 suites; Sachs is one condition of one dataset; missing values,
  drift and mixed types (spec Question 2) are not tested
- **Not delivered.** The noise-level study and the messy-data extra `PR_X2`
  (see [`04-plan.md`](04-plan.md))

## How to Re-check

- Tests: `test_tukey_m4.py` (24), `test_tukey_eval_m4.py` (6) and
  `test_tukey_real_data.py` (9) run with the others (`./run_tests.sh`)
- Notebooks: the example notebook's Part 4 reads the stored files; the API
  notebook's Part 5 runs live (Cell 5.3 plays the Milestone 3 checkpoint)
- Commands: the README lists which `tukey_eval_m4.py` commands run from a
  clean clone and which need the training runs, and how to start a short
  curriculum training
