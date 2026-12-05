# How Tukey Works

*Blog entry, part 1 of 2: how the agent works. [Part 2](10-blog-part2.md)
covers the results.*

Picture a spreadsheet with eight columns and one question: which columns
cause which? A correlation table can't tell you. If two columns move
together, the first might drive the second, the second might drive the first,
or a third might push both. Tukey is our attempt to teach an agent to answer
like an analyst: ask the data pointed questions, one at a time, then commit
to a [causal graph](01-overview.md#glossary), a set of arrows from causes to
effects.

## Why We Train on Graphs We Make Up

On real data nobody knows the true graph, so nobody can grade an answer. We
get around that by making our own data. Every training example starts as a
random graph with random weights and noise, and we sample a table from it.
Since we built the graph, every answer can be scored exactly. The score has
two halves: how far the proposed graph is from the one the data can
identify, and how well it predicts rows the agent never saw. The true graph
scores 0 and an empty graph -1 [1]. The tables come from 13 families of
generators [2]; whether anything learned on them carries over is the
question this project keeps coming back to.

## What the Agent Sees

The agent never sees the hidden graph or the held-out rows. Its whole world
is its [evidence](01-overview.md#glossary): the training rows plus the
answers to the questions it has asked. A question is a call to a statistical
tool: an independence test ("are A and B still related once we know C?"), a
regression, a direction test or, since Milestone 4, mutual information [2].

Questions aren't free. The agent may ask about as many as the hand-written
baseline rule usually needs on graphs of the same size [3], so it has to
choose. The agent, which we call the policy, has two parts: a tool chooser
that picks the next call or stops, and a graph decoder that turns the
evidence into a graph without loops. It learns in two steps: first it copies
the baseline rule (behaviour cloning), then it improves by trial and error
with the score as its reward (REINFORCE) [2]. Our
[overview](01-overview.md) has a diagram of one episode.

## The Shortcut Hiding in Simulated Data

Simulated data have a quirk that's easy to miss. Each variable carries its
own noise on top of what it inherits from its causes, so variance tends to
pile up along the causal order. Sorting the columns by variance then gets
many arrows the right way round, without any causal reasoning. Reisach et al.
(2021) raised this problem for causal-discovery benchmarks [4].

We measured the leak in our generators. Variance-sortability is the share of
edges along which variance rises from cause to effect (a tie counts half), so
a coin flip gives 0.5. On raw data it is 0.73 to 1.00 depending on the family
(one family rescales every variable by design and sits at 0.49) [5].
The fix is simple: standardize every column with training-row statistics so
all variances are equal, and variance-sortability drops to exactly 0.50 for
every family [5]. That became a fixed design decision [6]. In Milestone 4 we
also checked whether a policy grabs the shortcut when it's available: one
trained on raw equal-variance data, where the variance order really is a
valid signal, never called the variance tool in its sealed raw-scale
episodes [7].

## Does a Curriculum Help, and What Transfers?

People learn the easy cases first, so we tried that with Tukey. The
curriculum has four stages: small graphs with one noise type, then slightly
larger and denser ones with two, then the main task with a noise type drawn
per graph, and finally graphs of up to 10 variables, 30% of them nonlinear.
Each training phase spends 10%, 15%, 25% and 50% of its updates on the
stages [7][8]. The comparison policy gets the same number of updates, all on
the last stage.

Both were tested on 22 sealed suites of 200 graphs, test sets evaluated
exactly once. The curriculum came out ahead on 9 of the 19 suites with a
score, indistinguishable on 8 and behind on 2 [7][9]. Most gains are small:
+0.024 on the main suite, and +0.065 on chains, the largest. The clearest
loss is with an observed confounder (a third variable driving two others):
-0.165 for the curriculum policy against -0.002 without it [9]. Two caveats:
the third stage is the main task itself, so part of the main-suite gain may
come from training on that distribution; and no version trains only the
decoder under the curriculum, so we can't credit the gain to smarter
questions [7].

Transfer was uneven. Graphs with 10, 12 or 15 variables cost the Milestone 3
policy at most 0.03 against the main suite, and stars and scikit-learn
`make_regression` graphs were easier (+0.24 to +0.28). Nonlinear data cost
the most, 0.10 to 0.14, which fits a mostly linear toolbox. Chains surprised
us: they cost the policies little, yet the simple scripted rule gains +0.20
there and beats every policy [7][9]. Part 2 goes through the results in
full.

## Sources

1. [`03-decisions.md`](03-decisions.md), decision D3, and `tukey.API.ipynb`,
   Cell 2.3: the score, 0 for the true graph and -1 for the empty one
2. [`README.md`](../README.md): the 13 generator families, the tools and the
   training recipe
3. [`03-decisions.md`](03-decisions.md), decision D6: the call budget
4. Reisach et al. 2021, "Beware of the Simulated DAG!",
   [arXiv:2102.13647](https://arxiv.org/abs/2102.13647)
5. `results/m1/sortability.json`, shown in `tukey.example.ipynb`, Cell 1.3:
   variance-sortability on raw and standardized data
6. [`03-decisions.md`](03-decisions.md), decision D4: standardize with
   training statistics
7. [`05-sim-to-real.md`](05-sim-to-real.md): the curriculum stages, the
   curriculum test and its limits, the transfer numbers and the variance
   check
8. `tukey_sets.py` (`curriculum_config()`) and `tukey_train.py`
   (`_CURRICULUM_ENDS`): the stage definitions and shares
9. `results/m4/confirmatory_report.json`, shown in `tukey.example.ipynb`,
   Cells 4.1 and 4.2
