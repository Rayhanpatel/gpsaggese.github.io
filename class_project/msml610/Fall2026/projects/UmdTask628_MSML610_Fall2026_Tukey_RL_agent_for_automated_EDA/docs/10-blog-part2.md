# What Tukey Learned, and What It Did Not

*Blog entry, part 2 of 2: the results. [Part 1](09-blog-part1.md) covers how
the agent works.*

In short, training helped the agent improve on the hand-written rule it was
based on. But two established methods still perform better, and the results
on real protein data offer no clear winner.

## The Test: 600 Graphs Nobody Looked At

Tukey is trained on graphs we generate ourselves, which means we know the
correct answer and can measure how close each prediction comes to it. The
score runs from -1 to 0. A score of 0 means the predicted graph matches what
the data can identify; -1 is the score for an empty graph. Two measures
contribute equally: the [structural distance](01-overview.md#glossary) (SHD),
scaled by the number of true edges, and the graph's ability to predict
[held-out rows](01-overview.md#glossary) that were not used during discovery
[1].

For the final evaluation, we set aside 600 [sealed](01-overview.md#glossary)
graphs. They were generated once, excluded from development, and evaluated
only once, in October, after the code had been frozen. Across five
independently trained seeds, the agent scored an average of -0.275. The
[scripted rule](01-overview.md#glossary) from the original prototype, which
the agent was initially trained to imitate, scored -0.413. That puts the
agent 0.138 ahead, with a 95% interval of [0.125, 0.151]. Every one of the
five seeds outperformed the rule. Structural distance also improved, dropping
from 5.86 edges to 4.25 [2]. We independently recalculated the results,
including the confidence interval, using the saved scores for each seed and
obtained the same figures [3]. There is an important qualification: the agent
had to work within a [call budget](01-overview.md#glossary), while the rule
had no such limit. Their results therefore do not reflect equal amounts of
effort [4].

## The Classical Methods Stay Ahead

Surpassing the rule was the project's stated milestone, but this does not
equate to outperforming established causal-discovery methods. On the same
test graphs, both GES (-0.211) and DirectLiNGAM (-0.184) score better than
the agent. GES searches across candidate graphs for a strong statistical fit,
while DirectLiNGAM uses non-Gaussian noise to infer causal ordering. PC,
which constructs graphs through independence tests, finishes 0.021 behind the
agent [2][5].

The total picture is less impressive on the prototype's original type of
data. Across 200 sealed graphs, the agent's improvement over the rule falls
to +0.031, while DirectLiNGAM leads it by 0.149 [5]. The agent has learned to
outperform the rule that taught it, but the more established methods remain
ahead. What gives them that advantage is still an unanswered question [11].

## What the Gain Is Made Of

As discussed in part 1, the [policy](01-overview.md#glossary) consists of two
components: a tool chooser, which decides which test to run next, and a
decoder, which uses the accumulated evidence to produce a graph.

The central claim behind the project is that reinforcement learning can teach
the agent to choose better tests. We tested that claim by running a control
in which the tool chooser stays exactly as it was copied from the original
rule, while only the decoder is trained. On the 600 development graphs, this
version improves on the rule by +0.137 [0.124, 0.150]. The full training
setup achieves +0.141 [0.128, 0.154] [6].

The difference is small. Almost all the improvement can be explained by the
decoder getting better at interpreting the results of the same tests. The
agent also makes very little use of the test designed to distinguish causal
directions: just 0.0007 calls per graph [7]. These results do not establish
that learned test selection contributes to the improvement.

## Real Data: Everyone Scores Low on Sachs

With simulated data, we can compare predictions against a known graph. The
actual datasets do not offer such certainty. For this part of the evaluation,
we use the protein-signalling measurements from Sachs et al. (2005), covering
853 cells and 11 proteins [8].

Two published graphs are available as references, but they do not agree. One
contains 17 edges and the other 20, representing 19 distinct pairs, with 15
pairs shared between them. Neither should be treated as definitive ground
truth. One was reconstructed using the same dataset, the source of the other
is not documented, and subsequent research has reported data inconsistent
with the accepted network [8]. We therefore measure how closely the methods
reproduce a published reference, rather than claiming to measure their actual
accuracy.

Skeleton F1 compares the connections an agent identifies with those in the
reference, without considering edge direction. A score of 1 means every
connection matches. Against the 17-edge reference, the agent's five seeds
average 0.53. GES and DirectLiNGAM both score 0.52, while PC reaches 0.58.
Most agents identify just 6 connections, all of which appear in the
reference, but the reference has 17. Their structural distances range from 15
to 17, and the empty graph scores 17, so Sachs cannot tell the agents apart
[9].

The same methods perform far better when tested on 200 simulated
graphs matching the Sachs dataset in size. Their skeleton F1 scores range
from 0.71 to 0.87. For each agent, no more than 2% of the simulated graphs
produce a score as low as its result on Sachs. This is the sim-to-real gap.
The methods with the strongest simulated results also suffer the largest
drops: GES falls from 0.86 to 0.52, and DirectLiNGAM from 0.87 to 0.52 [10].

## What Is Still Open

The results leave several important questions unresolved [11]. Can learned
test selection provide an advantage on a different task, even if it has not
demonstrated one here? What explains the continued lead of GES and
DirectLiNGAM? We also have not tested how the methods cope with the kinds of
complications found in less controlled data, including missing values,
distribution drift and mixed data types. Nor have we shown that the system
can discover causal structure at the level of a human data scientist without
relying on heuristics.

There are also outstanding questions about the evaluation itself. The
reviewers still need to agree on how Gaussian data should be scored against
the graphs they can identify, and how to evaluate hidden confounders when the
reference graph allows for them.

## Sources

1. [`03-decisions.md`](03-decisions.md), decision D3, and `tukey.API.ipynb`,
   Cell 2.3: the score
2. `results/m3/confirmatory.json` (`primary`, `secondary`), shown in
   `tukey.example.ipynb`, Cells 3.1 and 3.2: -0.275, -0.413, +0.138
   [0.125, 0.151], all 5 seeds, SHD 5.86 and 4.25, GES -0.211,
   DirectLiNGAM -0.184
3. `checks/check_m3.py`, from `results/m3/confirmatory.primary_per_seed.json`
4. [`03-decisions.md`](03-decisions.md), decision D6: the policy's calls are
   capped, the rule runs uncapped
5. [`README.md`](../README.md), "Preliminary Results": PC 0.021 behind; on the
   prototype's setting +0.031, DirectLiNGAM 0.149 ahead
6. `results/m3/dev_bd.json` and `results/m3/dev_main.json`, shown in
   `tukey.example.ipynb`, Cell 3.4: +0.137 [0.124, 0.150] and +0.141
   [0.128, 0.154]
7. `results/m3/confirmatory.json` (`calls_per_graph_by_tool`): 0.0007 calls
   per graph for the direction test
8. [`data/README.md`](../data/README.md) and `data/sachs/`: 853 cells, 11
   proteins, the two references (17 and 20 edges, 19 pairs, 15 shared), where
   each comes from and the data that contradict the consensus network;
   recomputed by `checks/check_sachs.py`
9. `results/m4/real_final.json` (`sachs`), shown in `tukey.example.ipynb`,
   Cell 4.6, and [`05-sim-to-real.md`](05-sim-to-real.md): skeleton F1 0.53,
   0.52 and 0.58, 6 of 17 pairs, distances 15 to 17
10. `results/m4/real_final.json` (`sim_to_real`), shown in
    `tukey.example.ipynb`, Cell 4.7, and
    [`05-sim-to-real.md`](05-sim-to-real.md): 0.71 to 0.87, at most 2%, 0.86
    and 0.87 to 0.52
11. [`README.md`](../README.md), "Open Questions"
