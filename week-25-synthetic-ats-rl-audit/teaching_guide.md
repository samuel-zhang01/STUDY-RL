# Week 25 teaching guide: make an audit claim that the evidence can support

**Course navigation:** [Week 24](../week-24-capstone-safe-matching/teaching_guide.md) ← **Week 25 / 26** → [Week 26](../week-26-causal-discovery-biological-data/teaching_guide.md)

[Routes](../docs/LEARNING_MAP.md) · [All weeks](../docs/STUDY_GUIDE.md#week-by-week-teaching-guides) · [Notation](../docs/GLOSSARY.md) · [Progress](../docs/PROGRESS.md)

[Lecture PDF](notes.pdf) · [Workbook](workbook.ipynb) · [Extended reading PDF](extended_reading.pdf)

**You are here:** Which conclusions transfer beyond the synthetic demonstration?

**Recall first:** [Week 11](../week-11-contextual-bandits-ope/teaching_guide.md), [Week 12](../week-12-rl-ranking-matching/teaching_guide.md), [Week 22](../week-22-cmdp-cpo-lagrangian/teaching_guide.md). If unfamiliar, use the [repair tasks](../docs/LEARNING_MAP.md#if-a-prerequisite-is-missing).

**Visual anchor:** [See the connected diagram](../docs/CONCEPT_ATLAS.md#logged-data-and-support). Use it to explain the mechanism before the derivation.

Use with [the notes](notes.tex) and [the workbook](workbook.ipynb).
This directory contains a synthetic ATS demonstration and a hypothetical architecture.
All data and calculations are constructed examples. They do not validate an external system.

**Statistics companion:** [Cross-fitting cannot repair two misspecified nuisance models](#statistics-bridge-cross-fitting-cannot-repair-two-misspecified-nuisance-models) · [Importance weighting](../docs/statistics/07-importance-weighting.md) · [Statistical claims](../docs/statistics/09-statistical-claims.md) · [Textbook source map](../docs/statistics/SOURCES.md).

**Start here.** For a logged decision, check which actions were available and the probability of choosing the recorded action. Fit the reward model on separate data. Use the held-out decisions to write what the audit can establish.

## Learning bridge

Follow [the staged learning path](../docs/LEARNING_PATH.md) when a topic is new.

- **Carry forward:** Retrieve [week 24’s](../week-24-capstone-safe-matching/teaching_guide.md) separate learning/evaluation/constraint claims and week 12’s action-definition discipline.
- **Add one difficulty:** Audit the actual logged action: choosing one candidate from a fixed shortlist is different from ranking every candidate. Synthetic evidence supports the stated simulator first.
- **Try after the worked example:** Read [the audit implementation](project/audit.py), then write a one-paragraph claim with action, population, data-generating mechanism, support, evaluation split and limits. If your simulator’s new policy scores higher, does that establish a real hiring improvement?

<details><summary>Check your prediction</summary>

No. It supports a result under this synthetic reward function and shortlist process; real-world outcomes, consent, causal validity and transport were not measured by that run.

</details>

**Carry it onward:** Week 25 knows who was eligible and how the selector randomised. [Week 26](../week-26-causal-discovery-biological-data/teaching_guide.md) removes that design information. When two groups differ before a choice is made, which measurements would justify comparing their outcomes?


## Choose your explanation depth

Why five percent exploration can create weights of two hundred. Open the layer you need, then continue to the complete derivation and examples below.

<details class="explanation-layer">
<summary>1 · Intuition</summary>

An exploration probability is spread across eligible actions. The probability of one particular action can be much smaller than the overall exploration fraction. Off-policy evaluation needs the probability of the action actually taken.

</details>

<details class="explanation-layer">
<summary>2 · A numerical case</summary>

With **k = 10** and ε = **0.05**, each non-greedy action has probability **0.005**. A deterministic target that selects that action gives importance weight **1 / 0.005 = 200**. The greedy action has probability **0.955**. An action outside the eligible ten still has probability **0**, regardless of how many logs you collect.

</details>

<details class="explanation-layer">
<summary>3 · Derivation and assumptions</summary>

The mixture is $p_B(a\mid x)=(1-\varepsilon)\mathbf1\{a=a_0(x)\}+\varepsilon/k$. Under correct logging and support, $E_B[(\pi/p_B)R\mid x]=\sum_a\pi(a\mid x)E[R\mid x,a]$. A zero behaviour probability where the target has mass breaks this identity's observable-data calculation. SNIPS divides weighted reward by total weight; it cannot manufacture support and is generally biased in finite samples.

</details>

**Investigate in Jupyter.** Open [Exercise 4: SNIPS interval](workbook.ipynb#cell-16), backed by `exercise_4_snips_ci`. First print the realised weight range and ESS, then interpret the interval for the **deterministic LinTS-argmax policy actually evaluated**. In [Exercise 10](workbook.ipynb#cell-34), follow the audited action array rather than assuming a result key names a different policy. Also run [Exercise 8](workbook.ipynb#cell-28) and expect **log(2)** for ordinary DPO at equal policy/reference. A common failure is treating the later human override probability as the known display propensity.

## Mechanism at a glance

```mermaid
flowchart LR
    Q["Write a claim"] --> D["Name dataset and source revision"]
    D --> E["Run an appropriate evaluation"]
    E --> L["Limit conclusion to that evidence"]
```

**Read the diagram:** A synthetic ATS result supports a claim about the synthetic fixture. It does not validate an external production architecture or population.

## What this capstone brings together

The key prerequisites are contextual bandits, off-policy evaluation, and constrained optimisation.
Start by stating the action: this project chooses **one candidate from a fixed shortlist**.
It does not evaluate every possible ranking over the entire candidate population.
Then state the outcome: simulated hire/reward is generated from a known synthetic function.
A higher estimate in this simulator is evidence about that setup, not a production deployment claim.

## Analogy: replaying an old tournament

You have records of which competitor an old selector entered and how they performed.
You want to assess a new selector without rerunning every event.

| Tournament object | OPE quantity |
|---|---|
| Competitors eligible for an event | Logged shortlist/slate |
| Old selector's actual choice | Logged action `a_i` |
| Probability of that choice | Behaviour propensity `mu_i` |
| New selector's probability for the same choice | Target probability `pi_i` |
| Performance of the entered competitor | Observed reward `r_i` |

At the same kind of event, with A and B both eligible, the old selector enters A with probability 0.1. The target enters A with probability 0.4. Each recorded A result therefore counts four times in the unnormalised target average. A recorded B result has weight $0.6/0.9=2/3$. Over many such events the old selector gives the A rows a tenth of the mass. Multiplying by four changes that mass to four tenths, exactly the target share.

At a different event A was absent from the eligible list. The calculation above says nothing about entering A there. Replaying a new choice rule on fixed lists and evaluating a new rule for constructing lists are different experiments.

The new selector can be evaluated through reweighting only where the old selection process
provided support. Competitors never eligible for any logged event cannot be restored by weights.
Eligibility and within-shortlist randomisation are separate stages of support.
The analogy also shows why a shortlist selection probability is not a full-ranking probability.

## Derivation: IPS and the doubly robust correction

Fix a context/shortlist `x` and let `q(x,a)=E[r|x,a]`.
Assume a stable reward mechanism, correctly recorded action probabilities,
and `mu(a|x)>0` wherever the target `pi(a|x)>0`.

1. Change measure over the action:

   $$\mathbb E_{a\sim\mu}\!\left[\frac{\pi(a|x)}{\mu(a|x)}r\right]
   =\sum_a\pi(a|x)q(x,a).$$

2. Averaging independent evaluation records gives IPS:
   `V_IPS=(1/N) sum_i w_i r_i`, with `w_i=pi_i/mu_i`.
3. SNIPS instead divides by `sum_i w_i`; its denominator is random,
   so it is generally biased in finite samples, with no fixed bias direction.
4. Given a separately fitted reward estimate `q_hat`, add a residual correction:

   $$\hat V_{DR}=\frac1N\sum_i\left[
   \sum_a\pi(a|x_i)\hat q(x_i,a)
   +w_i(r_i-\hat q(x_i,a_i))\right].$$

5. With correct propensities, the expected residual correction is
   `sum_a pi(a|x)[q(x,a)−q_hat(x,a)]`, cancelling reward-model error.

If the reward model is correct, the residual also has mean zero under suitable sampling
and fitting independence even when propensity estimates are imperfect.
Neither branch permits unsupported target actions or unrestricted adaptive reuse of evaluation data.
[Dudík et al.](https://arxiv.org/abs/1103.4601) derive doubly robust policy evaluation;
[Swaminathan and Joachims](https://proceedings.mlr.press/v37/swaminathan15.html) study learning from logged bandit feedback.

## Worked example 1: calculate three estimators and an ESS

There are two candidates A and B, repeated over three identical contexts.
Behaviour is `(0.5,0.5)`; target is `(0.75,0.25)`.
Logged actions are `(A,B,A)` and rewards `(1,0,0)`.
A separately supplied reward model predicts `q_hat(A)=0.6`, `q_hat(B)=0.2`.

**Predict.** The reward model's estimate can differ from the observed weighted reward;
DR should add corrections that reflect those residuals.

1. Weights: `(1.5,0.5,1.5)`; weighted reward sum `1.5`; weight sum `3.5`.
2. IPS: `1.5/3=0.5`.
3. SNIPS: `1.5/3.5=3/7≈0.428571`.
4. Direct model value: `0.75×0.6+0.25×0.2=0.5` for every record.
5. DR contributions are:
   first A: `0.5+1.5(1−0.6)=1.1`;
   B: `0.5+0.5(0−0.2)=0.4`;
   second A: `0.5+1.5(0−0.6)=−0.4`.
6. DR mean: `(1.1+0.4−0.4)/3=1.1/3≈0.366667`.
7. ESS: `3.5²/(1.5²+0.5²+1.5²)=49/19≈2.578947`.

**Interpret.** An individual DR contribution can lie outside the reward range.
Different point estimates do not establish which estimator is “right” for this finite sample.
If the target equals behaviour, all weights are one and IPS/SNIPS reduce to the reward mean.
If the shortlist excluded B entirely, a target choosing B would violate support regardless of sample size.

## Worked example 2: equal selection shares need not mean equal selection rates

Suppose group A has 80 eligible candidates and group B has 20.
The system selects 10 from each group.

**Predict.** Looking only at selected candidates will hide differences in selection probability.

1. Shares among the 20 selected candidates are `A_share=10/20=0.5` and `B_share=0.5`.
2. The selected-share ratio is `B_share/A_share=1`.
3. Group-conditional selection rates are `A_rate=10/80=0.125` and `B_rate=10/20=0.5`.
4. Their B/A ratio is `0.5/0.125=4`, and absolute gap is `0.375`.
5. Equal conditional rates of `0.25` would instead select 20 A candidates and 5 B candidates.
   Selected shares would be `0.8` and `0.2`, with share ratio `0.25`.

**Interpret.** The denominator defines the metric.
The project's `selection_rates` accepts only selected groups, so it computes shares.
It cannot compute eligible-group conditional rates without counts of eligible candidates.
A synthetic ratio threshold is a chosen teaching target, not a legal finding.
Repeated opportunities also require specifying whether the unit is a candidate,
a candidate-job pair, a shortlist exposure, or a decision.

## One posterior update: connect the audit to the bandit

Take ridge prior matrix `A=I_2`, vector `b=(0,0)`, feature `x=(1,2)`, and reward `r=1`.
The update is `A'=I+xx^T=[[2,2],[2,5]]`, `b'=(1,2)`.
Its determinant is `10−4=6`; inverse is `(1/6)[[5,−2],[−2,2]]`.
Thus posterior mean is `theta_hat=(1/6,1/3)`.
Candidate features `(1,0)` and `(0,1)` receive posterior-mean scores `1/6` and `1/3`.
Thompson sampling draws a parameter before scoring; it does not always choose the larger mean.
A sampled argmax is one random decision, not the marginal selection probability of that candidate.

## Bridge to the actual project: read these boundaries first

- [project/train.py](project/train.py): `collect_logs` randomises only within the
  heuristic shortlist. Its epsilon mass does not create support outside that shortlist.
- `train` fits `LinTSReranker` and a reward model on `training_log`, then evaluates
  a fixed posterior-mean exploitation policy on a fresh log stream. The stream
  shares the synthetic population and shortlist rule, but supplies no fitting labels.
- [project/bandit.py](project/bandit.py): `score` samples a fresh parameter on every call.
  The training driver freezes `theta_hat` for its OPE target; it does not evaluate
  the marginal Thompson-sampling distribution. The `LinTS` result key is retained
  for compatibility. Synthetic `ground_truth_values` give expected performance
  under the evaluation job distribution for comparison with estimator noise.
- [project/audit.py](project/audit.py): `run_audit` audits the supplied choices.
  The choices returned by `train` are **behaviour-policy** choices, not deployed LinTS choices.
- [project/constrained.py](project/constrained.py): `train_lagrangian` is a deterministic
  score-adjustment heuristic with a nondecreasing clipped-shortfall multiplier, not PPO.
- [project/ope.py](project/ope.py): `snips_ci` resamples records. Its percentile interval
  need not contain the original point estimate, and row bootstrap assumes appropriate independence.

The test asserting a particular LinTS-versus-uniform ordering is an empirical benchmark,
not an algorithmic guarantee. A failure deserves investigation rather than a changed theorem.
`equalised_odds_gap` checks both true-positive and false-positive gaps; missing
conditional outcomes yield NaN. `selection_rates` reports selected-group shares,
which cannot be interpreted as group-conditional applicant selection rates
without exposure denominators. Its toy ratio is not a four-fifths hiring audit.

## Notebook investigation: follow the evaluated policy, not the result-key name

Open [the actual Jupyter workbook](workbook.ipynb) and find **Exercises 4, 5 and 10**.
The [GitHub week folder](https://github.com/samuel-zhang01/STUDY-RL/tree/main/week-25-synthetic-ats-rl-audit)
contains this notebook, its `project/` imports and tests. Follow the
[download and Jupyter workflow](../docs/LEARNING_MAP.md#download-and-open-the-jupyter-materials)
so the shared `common/` package is available.

Draw three boxes for logger, fitted candidate scorer and evaluated target. Connect each estimate
to the policy that supplied its action probabilities. The training driver evaluates a fixed
posterior-mean exploitation target, while the audit's returned choices come from the behaviour
policy. A legacy “LinTS” key does not by itself mean marginal Thompson sampling was evaluated.

In exercise 4, print point estimate, lower endpoint and upper endpoint separately. A percentile
bootstrap requires ordered finite endpoints; it need not contain the original point estimate.
Name the resampling unit and remember that resampling cannot repair shortlist support.
For exercise 5, put eligible-group counts beside selected-group counts: its share ratio cannot
become a conditional selection-rate ratio without the former. In exercise 10, label simulated
hire rates and record the source revision before making any claim about an external ATS.

<details>
<summary>Check your interpretation: If a shadow scorer agrees with every active choice, has its causal impact been measured?</summary>

No. The active policy generated the outcomes. Agreement is a useful diagnostic, but impact requires a suitable evaluation design and supported counterfactual assumptions or an intervention.

</details>

## Statistics bridge: Cross-fitting cannot repair two misspecified nuisance models

**Model and unit.** For one context, target action A has true logger probability 0.5 and reward mean 0.6. A misspecified fitted logger uses 0.25 for A, while a fitted reward model predicts 0.8.

**Calculate before running.** The DR conditional bias contribution is $(1-b/\widehat b)(\widehat q-q)=(1-0.5/0.25)(0.8-0.6)=-0.2$. Thus the expected estimate is $0.6-0.2=0.4$ in this fixture. Correcting either nuisance makes the product zero under the remaining identification assumptions.

**Interpret the result.** Independent fitting or cross-fitting separates evaluation outcomes from fitting noise; it does not make either model correct. A frozen-model bootstrap describes conditional variation, and does not include the entire fitting and policy-selection pipeline unless those steps are repeated.

**Change one assumption.** Keep the reward-model error 0.2 but set the fitted propensity to 0.5. Then explain why an ESS threshold cannot detect all reward-model or propensity misspecification.

<details><summary>Check the changed assumption</summary>

The bias term becomes zero because the propensity ratio is correct. ESS only describes concentration of supplied observed weights; it cannot verify that those propensities are correct or that reward predictions generalize.

</details>

Work through the [foundation lesson](../docs/statistics/07-importance-weighting.md) and the statistics investigation near the end of the [workbook](workbook.ipynb). Textbook grounding: Siegrist §§4.7, 7.1, PDF pp.507, 896; Ross §15.3, PDF p.683; [edition and page details](../docs/statistics/SOURCES.md). These are course-created numerical fixtures, not new benchmark measurements.

## Retrieve and transfer

<details>
<summary>1. Can a misspecified reward model alone explain why DR is pessimistic?</summary>

No. With correct propensities the expected correction removes that model error under the
usual evaluation assumptions. Finite samples, fitting reuse, and target definition also matter.

</details>

<details>
<summary>2. What information must accompany a logged action probability?</summary>

The context at decision time, eligible action set/slate, actual selected action,
behaviour-policy version and randomisation rule, probability for that selected action,
and outcome definition plus observation time. Selection stages outside the slate need their own support analysis.

</details>

<details>
<summary>3. If a shadow ranker never changes displayed candidates, can it observe its own outcomes?</summary>

No. It observes outcomes generated by the active behaviour policy.
Shadow scores support debugging and supported counterfactual evaluation, not direct online causal validation.

</details>
