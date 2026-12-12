# Week 12 teaching guide — distinguish relevance, exposure, and selection

**Course navigation:** [Week 11](../week-11-contextual-bandits-ope/teaching_guide.md) ← **Week 12 / 26** → [Week 13](../week-13-multi-agent-alphazero/teaching_guide.md)

[Routes](../docs/LEARNING_MAP.md) · [All weeks](../docs/STUDY_GUIDE.md#week-by-week-teaching-guides) · [Notation](../docs/GLOSSARY.md) · [Progress](../docs/PROGRESS.md)

[Lecture PDF](notes.pdf) · [Workbook](workbook.ipynb) · [Extended reading PDF](extended_reading.pdf)

**You are here:** How do relevance, exposure, and observed clicks differ?

**Recall first:** [Week 11](../week-11-contextual-bandits-ope/teaching_guide.md). If unfamiliar, use the [repair tasks](../docs/LEARNING_MAP.md#if-a-prerequisite-is-missing).

**Visual anchor:** [See the connected diagram](../docs/CONCEPT_ATLAS.md#logged-data-and-support). Use it to explain the mechanism before the derivation.

Use this guide alongside exercises 4 and 6–9, then apply the distinctions in the recommendation memo.

**Statistics companion:** [Position correction trades bias for uneven variance](#statistics-bridge-position-correction-trades-bias-for-uneven-variance) · [Importance weighting](../docs/statistics/07-importance-weighting.md) · [Regression and validation](../docs/statistics/06-regression-validation.md) · [Textbook source map](../docs/statistics/SOURCES.md).

**Start here.** Separate relevance, examination and click probabilities; calculate a position correction before adding fairness or two-sided matching constraints.

## Learning bridge

Follow [the staged learning path](../docs/LEARNING_PATH.md) when a topic is new.

- **Carry forward:** Retrieve [week 11’s](../week-11-contextual-bandits-ope/teaching_guide.md) separation of selection probability and outcome.
- **Add one difficulty:** An item must be displayed and examined before its click can be observed. A ranking’s position changes this evidence; matching also introduces capacity on both sides.
- **Try after the worked example:** Use [the position-bias exercise](project/solutions.py). Under the simple model click probability = examination × relevance, predict relevance for click probability 0.08 at examination 0.2 versus 0.8. Use the browser OPE experiment only to recall selection weighting.

<details><summary>Check your prediction</summary>

The relevance probabilities are 0.4 and 0.1. Identical observed click rates need not mean identical relevance when exposure differs. The calculation relies on the stated examination model.

</details>

**Carry it onward:** [Week 13](../week-13-multi-agent-alphazero/teaching_guide.md) replaces the visitor's fixed response model with another decision-maker. When an opponent can choose what happens next, whose return should a search node store?


## Mechanism at a glance

```mermaid
flowchart LR
    R["Ranking assigns position"] --> E["Position affects examination"]
    E --> C["Observed click"]
    V["Relevance"] --> C
```

**Read the diagram:** A click depends on both relevance and examination. Position exposure, selection rates and relevance predictions have different denominators and meanings.

## Connect to what you know

Week 11 evaluated a chosen action using its logging propensity.
Ranking adds a second selection mechanism: an item must be displayed and examined before it can be clicked.
Supervised retrieval estimates similarity; bandit reranking adapts decisions using feedback.
Neither a large similarity score nor a high rank automatically represents a calibrated probability.

## Analogy: books on a library display

A librarian retrieves a shortlist from the catalog, then chooses a shelf for each book. Suppose half of visitors look at the low shelf, everyone looks at the eye-level shelf, and a particular book appeals to 40% of visitors who see it. Among 100 similar visits you expect 20 checkouts on the low shelf. Moving the same book to eye level predicts 40. Its appeal stayed at 40%. The difference comes entirely from how often visitors looked.

This gives two uses for the same checkout. Dividing a low-shelf checkout by $0.5$ estimates appeal. Multiplying that result by the proposed shelf's examination probability estimates checkouts there. The large weight means the observer missed many opportunities. It also makes the estimate noisier. If visitors stop looking as soon as they take a book, moving a popular book changes which other books get examined. The independent, position-only calculation then needs a different examination model.

## Derivation: change examination position, not item identity

For one fixed query, let item $i$ have relevance probability $q_i$.
Let $e_k>0$ be examination probability at position $k$.
Assume examination and relevance produce click $C_{i,k}$ with
$\mathbb E[C_{i,k}]=e_kq_i$.
Also assume the target uses only items covered by the logged display.

1. The target expected click sum is $V=\sum_i e_{k'(i)}q_i$.
2. A logged click at position $k(i)$ estimates relevance by $C_{i,k(i)}/e_{k(i)}$.
3. Place that relevance estimate at its target position:

   $$\widehat V=\sum_i C_{i,k(i)}\frac{e_{k'(i)}}{e_{k(i)}}.$$

4. Take expectation term by term:

   $$\mathbb E\left[C_{i,k(i)}\frac{e_{k'(i)}}{e_{k(i)}}\right]
   =e_{k(i)}q_i\frac{e_{k'(i)}}{e_{k(i)}}=e_{k'(i)}q_i.$$

5. Sum to recover $V$ under this click model.

This is a model-specific estimator for a covered set of items.
If the logging policy sometimes omits a target item, item inclusion requires its own coverage/propensity reasoning.
Correcting examination alone does not evaluate arbitrary unseen slates.
See [Joachims, Swaminathan, and Schnabel](https://arxiv.org/abs/1608.04468) for counterfactual learning to rank.

## Worked example 1 — swapping two items

**Predict:** should promoting a relevant but poorly exposed item increase expected clicks?
Let relevance probabilities be $q_A=0.2$, $q_B=0.8$ and examination $(1,0.5)$.
The logger displays (A,B); the target displays (B,A).

**Calculate:** logger expected clicks are $1(0.2)+0.5(0.8)=0.6$.
Target expected clicks are $1(0.8)+0.5(0.2)=0.9$.
Suppose one logged display produces clicks $(0,1)$.
A's weight is $0.5/1=0.5$, B's weight is $1/0.5=2$.
The estimate is $0(0.5)+1(2)=2$.
Averaging in expectation gives $0.2(0.5)+0.4(2)=0.9$.

**Interpret:** a single estimate can be much larger than its expectation.
Reweighting corrects a sampling mechanism in expectation, not every noisy display.
If examination at B's logged position were zero, this calculation could not identify its relevance.

## Worked example 2 — equal representation is not equal selection rates

**Predict:** does selecting one person from each group guarantee demographic parity?
A candidate pool has two F candidates and eight M candidates.
A top-two list contains one F and one M.

**Calculate:** representation shares are $1/2$ and $1/2$, so their gap is zero.
Selection rates conditional on group are $1/2=0.5$ and $1/8=0.125$.
The selection-rate demographic-parity gap is $|0.5-0.125|=0.375$.

Now suppose the qualified pool contains one F and four M candidates,
and both selected candidates are qualified.
Equal-opportunity rates are $1/1=1$ and $1/4=0.25$, a gap of $0.75$.

**Interpret:** these metrics use different denominators and answer different questions.
The project's legacy `demographic_parity_gap` name actually computes representation-share disparity.
That implementation is not the conditional selection-rate definition used in much of the literature.
State the formula before comparing a value against any target.
None of these scalar summaries alone establishes that a system is fair.

## Worked example 3 — a ranking can improve while calibration is unchanged

**Predict:** are rank ordering and calibrated probabilities the same property?
Take relevance labels $(3,1,0)$ and predicted order $(1,3,0)$.
Use gains $2^{rel}-1$ and discounts $1/\log_2(k+1)$.

**Calculate:** DCG $=1+7/\log_2(3)+0=5.416508$.
Ideal DCG $=7+1/\log_2(3)=7.630930$.
NDCG $=5.416508/7.630930=0.709810$.
Swapping the first two items makes NDCG exactly 1.
A strictly increasing transformation of all scores preserves either ranking and its NDCG.

For probabilities $(0.9,0.9)$ and binary outcomes $(1,0)$,
Brier score is $[(0.9-1)^2+(0.9-0)^2]/2=0.41$.
Replacing both probabilities by $0.5$ gives Brier score $0.25$.
Neither choice distinguishes the two items for ranking.

**Interpret:** probability accuracy and ordering quality need separate evaluation.
A two-example Brier calculation is illustrative; estimating calibration needs more held-out outcomes.

## Code bridge

- [cltr.py](project/cltr.py): `ips_ltr_value` uses target examination divided by logged examination.
  `expected_relevance` is the synthetic expected-click reference despite its shorter name.
- [train.py](project/train.py): `dcg` and `ndcg_at_k` use linear gains because
  synthetic relevance is a continuous match probability. Example 3 uses
  exponential gains for graded labels: with the project's linear convention,
  its DCG is $1+3/\log_2(3)=2.892789$, ideal DCG is
  $3+1/\log_2(3)=3.630930$, and NDCG is $0.796708$.
- `simulate_hire_logs` records the full epsilon-greedy mixture probability,
  including both routes to the greedy candidate. If only three candidates are
  available and epsilon is 0.6, the greedy propensity is $0.4+0.6/3=0.6$;
  each other candidate has probability $0.6/3=0.2$.
- [fairness.py](project/fairness.py): `demographic_parity_gap` is the representation metric above.
  `equalised_opportunity_gap` conditions on synthetic qualification; inspect empty-group handling.
- `exposure_by_group` averages exposure per candidate and across jobs over the entire ranking.
  It is different from total group exposure or exposure limited to the displayed top-k.
- [calibration.py](project/calibration.py): fit calibrators on a calibration split and evaluate on held-out data.
  Neither a particular calibrator nor a fixed training-set size guarantees lower held-out ECE.
  The local Beta variant uses unconstrained logistic coefficients, so its
  mapping is not guaranteed monotone. The training pipeline calibrates the
  two-tower score; its reranker score is a separate ranking diagnostic.
- [two_tower.py](project/two_tower.py): `TwoTower.score` produces a similarity score.
  Training with in-batch negatives is not by itself probability calibration.

For the memo, report one concrete metric with its numerator, denominator, cutoff, and data split.
Replace “the model is fair” with the actual audited property and which groups/jobs the evidence covers.
This is an interpretation exercise; the synthetic examples do not settle real deployment policy.

## Choose your explanation depth: Calibration changes probabilities, not the definition of relevance

Open the first layer for the idea, the second to calculate, and the third to check the assumptions. The worked examples above and investigation below provide the longer route.

<details class="learning-layer">
<summary>1 · Intuition</summary>

A ranking score orders candidates. A calibrated probability tries to match an observed outcome frequency. A monotone calibrator can change all probability values while preserving ranking order, so NDCG and calibration error measure different properties.

</details>

<details class="learning-layer">
<summary>2 · Work a numerical case</summary>

For the Beta calibrator use s=0.6, a=2, b=1 and c=−0.5. Its logit is 2 log(0.6)−log(0.4)−0.5 ≈ −0.60537; sigmoid gives about 0.35312. At a=b=1,c=0, the output is exactly s. Equal a and b means scaling the logit of s, not fitting a sigmoid to raw s.

</details>

<details class="learning-layer">
<summary>3 · Derive it and state the limits</summary>

Let $h(s)=a\log s-b\log(1-s)+c$ on $0<s<1$. Since $h\prime(s)=a/s+b/(1-s)$, nonnegative $a,b$ make $\sigma(h(s))$ nondecreasing. The identity follows from $\log s-\log(1-s)=\operatorname{logit}(s)$. A local unconstrained logistic fit can violate these coefficient conditions, so inspect fitted coefficients before asserting monotonicity. Fit calibration on held-out labelled data representing the outcome and population you want to predict; neither calibration nor position-bias weighting establishes fairness. For retrieval, the separate InfoNCE relation is $I(X;Y)\ge\log B-E[L]$ under its joint-positive and independent marginal-negative sampling assumptions, not the reversed inequality.

</details>

**Try it in Jupyter:** jump to [`exercise_8_calibration` in the workbook](workbook.ipynb#cell-28), then run the setup cells above it. Expect about 0.35312 for the explicit formula and exact identity for (1,1,0). Keep fitting, calibration and final evaluation partitions distinct; recomputing ECE on the fitting labels can hide overfitting.

## Notebook investigation: put the denominator in the figure

Open [the actual Jupyter workbook](workbook.ipynb) and find **Exercises 2, 4, 6 and 9**.
The [GitHub week folder](https://github.com/samuel-zhang01/STUDY-RL/tree/main/week-12-rl-ranking-matching)
contains this notebook, its `project/` imports and tests. Follow the
[download and Jupyter workflow](../docs/LEARNING_MAP.md#download-and-open-the-jupyter-materials)
so the shared `common/` package is available.

Use two items with relevance `(0.2,0.8)` and examination `(1,0.5)`. Draw separate bars for relevance,
examination and expected clicks before swapping their positions. Expected total clicks changes
from 0.6 to 0.9; the item's relevance stays fixed under this click model.
In exercise 4, trace each item's target-to-logged examination ratio instead of attaching a weight
only to a position number.

For exercise 6, annotate the group pool sizes directly on the chart. With pools 2 and 8 and one
selection from each, shares are `(0.5,0.5)` but selection rates are `(0.5,0.125)`.
The legacy helper computes selected-share disparity. Do not title its plot demographic-parity
selection-rate gap. For exposure, state whether the denominator is candidates, jobs or displayed
positions and whether the whole ranking or only top-k contributes.

<details>
<summary>Check your interpretation: Why can reordering improve clicks while leaving each relevance estimate unchanged?</summary>

The examination factor changed. In the position model, relevance belongs to the item/query and examination belongs to its position; their product predicts observed clicks.

</details>

## Statistics bridge: Position correction trades bias for uneven variance

**Model and unit.** Two positions have examination probabilities 0.8 and 0.2. Both displayed items have relevance probability 0.5, and a click requires examination and relevance under this toy model.

**Calculate before running.** The click probabilities are 0.4 and 0.1. Corrected means are $0.4/0.8=0.5$ and $0.1/0.2=0.5$. For a Bernoulli click C and examination probability e, $\operatorname{Var}(C/e)=0.5/e-0.25$: this is 0.375 at the first position and 2.25 at the second.

**Interpret the result.** Equal corrected means can have very different sampling noise. The calculation assumes known correct examination probabilities and this multiplicative click model; it does not establish a universal ranking correction or remove unmeasured selection.

**Change one assumption.** Set second-position examination to zero. Can inverse examination weighting identify its relevance? What should a user-level experiment keep together?

<details><summary>Check the changed assumption</summary>

No. Zero examination supplies no click evidence about relevance. Keep related impressions and outcomes from the same independent user/session together according to the evaluation design.

</details>

Work through the [foundation lesson](../docs/statistics/07-importance-weighting.md) and the statistics investigation near the end of the [workbook](workbook.ipynb). Textbook grounding: Siegrist §§4.3, 6.2, PDF pp.460, 817; [edition and page details](../docs/statistics/SOURCES.md). These are course-created numerical fixtures, not new benchmark measurements.

## Retrieval and transfer

<details>
<summary>1. Can an examination correction recover clicks for an item never displayed?</summary>

No. It only corrects observed exposure under its model. Evaluation of omitted items needs support from randomized inclusion or explicit extrapolation assumptions.
</details>

<details>
<summary>2. Why might an overall exposure gap hide a problem on individual jobs?</summary>

Positive and negative disparities can cancel when aggregated. Report the per-job distribution and empty/rare-group cases as well as the overall mean.
</details>

<details>
<summary>3. A monotone calibrator leaves NDCG unchanged. Has it failed?</summary>

No. Its job is to improve probability interpretation. A strictly increasing transformation preserves rank, so unchanged NDCG is expected.
</details>

Arithmetic checks: click weights, representation/selection denominators, NDCG, and Brier scores
were independently recomputed in Python. The guides distinguish synthetic ground truth from logged evidence.
