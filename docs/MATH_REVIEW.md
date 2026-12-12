# Mathematics and chapter connections

## What to check when two answers disagree

The course uses the same delivery for several calculations. The value of one chosen route, the mean return of a fleet, and a term in a training objective can all have different numerical answers. Before comparing two numbers, write down the decision rule, the population being averaged over, and what information was available at the decision. Work through the [delivery decision across the course](LEARNING_PATH.md#one-delivery-decision-across-the-course) with the local workbook beside you.

## Examples from the December 2026 review

| Where | The distinction | A check you can reproduce |
|---|---|---|
| [Week 2 · Bellman equations](../week-02-bellman-dp/teaching_guide.md) | Evaluating a policy averages over the actions it takes. Optimization selects the best feasible action. | At discount 0.9 the two delivery actions are worth 2 and 3.6. An even split is worth 2.8. Always choosing the better action is worth 3.6. |
| [Week 4 · Logged choices](../week-04-td-sarsa-q/teaching_guide.md) | A self-normalized estimator divides by total observed target weight. | Give every logged action zero probability under the target. The denominator is zero and there is no estimate. A genuinely observed reward of zero with positive weight is a different case. |
| [Week 8 · Advantage estimates](../week-08-a2c-gae-trpo/teaching_guide.md) | Changing the bias or variance alone does not determine squared error. | In the lecture’s two-outcome example, compare the squared errors of the two possible estimates at each choice of the trace parameter. Average over the two outcomes to recover the plotted curve. |
| [Week 11 · Logged-policy evaluation](../week-11-contextual-bandits-ope/teaching_guide.md) | Equal observed weights can coexist with a missing action. | Give the logger two equiprobable actions and inspect a small log in which only the first appears. Equal weights tell you how concentrated the observed weights are. Check the unobserved target action separately. |
| [Week 16 · Learned models](../week-16-model-based/teaching_guide.md) | Rewriting an integral as an expectation under a proposal depends on which outcomes the proposal can draw. | Give a joint distribution positive mass at two latent values, then put all proposal mass on one. Which contribution disappears from the proposed average? |
| [Week 19 · Preferences](../week-19-dpo-zoo/teaching_guide.md) | Doubling the odds of one response relative to another leaves room for other responses. | Change the two probabilities from 0.2 and 0.4 to 0.3 and 0.3. The first probability grows by a factor of 1.5. The ratio between the two grows by a factor of 2. |
| [Week 24 · Audit metrics](../week-24-capstone-safe-matching/teaching_guide.md) | A calibration bin needs observations to have an empirical positive rate. | Compare an empty bin with a bin containing five negative labels. Only the second bin has an observed positive rate of zero. |
| [Week 26 · Observational evidence](../week-26-causal-discovery-biological-data/teaching_guide.md) | A difference between stratum means and a difference between two potential outcomes for one person answer different questions. | The synthetic table records one outcome per person. Reweight its strata to recover a population contrast. Identify the assumptions you would need to interpret that contrast causally. |

## Scope of the checks

The review covered the 26 weekly guides, lecture and reading sources, companion workbooks and nine [statistics foundations](statistics/README.md). Checks included comparing worked values with independently calculated examples, finding cases where a ratio or conditional rate is undefined, and following claims through to the corresponding code. The textbook [section map](statistics/SOURCES.md) identifies the probability and statistics background. Algorithm-specific assumptions and references appear with their chapters.

Thirty-five numerical comparisons cover the central fixtures in the nine foundations and the connected delivery example. Examples include the paired four-instance interval of approximately 0.581 to 2.419, the expected reported mean of 0.625 under early stopping, and the permit-constrained delivery value of 2.4. In each weekly workbook, the execution receipt records which code cells ran. The supplied exercises also run from the weekly download in local Jupyter.

These checks concern the stated fixtures, assumptions, and programs. Formal verification of every theorem, reproduction of historical training curves, and observed human learning outcomes require different evidence.
