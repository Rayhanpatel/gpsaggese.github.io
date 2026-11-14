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

### What Generalizes (Criterion 2: Transfer)

- Measure: each suite's mean score minus the main suite's, per arm and method
  (`transfer` in the report)
- Size: 10, 12 and 15 variables cost the policies at most 0.03 (Milestone 3
  policy -0.019, +0.001, -0.026); GES gains slightly (+0.025 to +0.048)
- Generators: iSCM, per-node noise and scale-free graphs move the policies by
  at most 0.02, pgmpy costs 0.035-0.051, and the nonlinear family costs the
  most (-0.10 to -0.14); the toolbox is mostly linear
- Shapes: stars and `make_regression` graphs are easier for the policies
  (+0.24 to +0.28); chains cost them little (-0.01 to -0.05), but the
  prototype's rule gains +0.20 there and is above every policy (-0.193
  against -0.27 to -0.34)
- Against the others: the policies score above the rule on 17 of the 19
  scored suites (the no-curriculum arm on 18) and below GES on 15-16; the
  Milestone 3 policy is above GES only on nonlinear, chain and star graphs

### Failure Modes (Criteria 3, 4, 5 and 7)

- **Variance shortcut (3): not found.** The policy trained on raw
  equal-variance data, where the variance order is a valid signal, called
  `variance` in none of its raw-scale episodes; its DAG-SHD does not change
  from raw to rescaled data, and masking the tool changes nothing
- **Sort-by-relatives shortcut (4): not found.** On Gaussian edges the data
  cannot orient, the policies agree with sort-by-relatives 0.53 [0.49, 0.57],
  0.52 [0.48, 0.57] and 0.54 [0.49, 0.58] (Milestone 3, curriculum, no
  curriculum); every interval includes 0.5
- **Fixed tool order (5): not found.** A predictor that knows only the step
  index guesses 77-78% of the calls (the line is 90%), and 86-91% of the call
  sequences are distinct
- **Right answer from the wrong graph (7):** 24-26% of the policies'
  main-suite graphs predict held-out data almost as well as the true graph
  (`pred_frac` >= 0.95) with a DAG-SHD of 3 or more, against 9.5% for the rule
  and 64% for GES (whose undirected edges count as DAG mismatches); held-out
  prediction alone would not reveal these structural errors

### Confounders (Criterion 6)

- Observed confounder U: every policy and scripted rule tests T1 and T2 given
  U in every graph, and the policies rarely keep a T1-T2 edge (Milestone 3
  0.09, curriculum 0.01, no curriculum 0.00 of graphs)
- Hidden U (three variants), scored against the PAG with FCI as the
  reference; a DAG agent is never credited with a PAG it cannot express:
  - Every DAG agent keeps the confounded pair adjacent (0.95-1.00 of graphs)
    and, being a DAG, has to direct it, which the data do not support
  - FCI keeps the pair and never directs it, with adjacency precision
    0.79-0.94
  - PC and GES leave it undirected in most graphs of variants a and c
    (directed in 1-17%) and direct it in every graph of variant b

### Curriculum (Criterion 1)

- Test: per suite, the per-graph difference of seed-averaged scores
  (curriculum minus no curriculum) at equal training updates; a suite counts
  for an arm only when its interval excludes 0
- Ahead on 9 of the 19 scored suites: main +0.024 [0.015, 0.032]; 10 and 12
  variables, iSCM, per-node noise, `make_regression`, scale-free and layered
  graphs +0.010 to +0.018; chains +0.065 [0.054, 0.077]
- Not distinguishable from 0 on 8: the curriculum's last stage, 15
  variables, pgmpy, stars, the three equal-variance suites and Gaussian
  standardized data
- Behind on 2: nonlinear -0.011 [-0.021, -0.001], and the observed
  confounder -0.163 [-0.191, -0.135], where the no-curriculum policy scores
  -0.002 and the curriculum policy -0.165
- The curriculum's third stage is the main task itself, so part of its
  main-suite gain may come from training on that distribution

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
