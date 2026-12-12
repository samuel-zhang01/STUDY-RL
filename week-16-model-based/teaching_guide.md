# Week 16 teaching guide — learn a simulator, then question its predictions

**Course navigation:** [Week 15](../week-15-decision-transformer-diffusion/teaching_guide.md) ← **Week 16 / 26** → [Week 17](../week-17-exploration-meta/teaching_guide.md)

[Routes](../docs/LEARNING_MAP.md) · [All weeks](../docs/STUDY_GUIDE.md#week-by-week-teaching-guides) · [Notation](../docs/GLOSSARY.md) · [Progress](../docs/PROGRESS.md)

[Lecture PDF](notes.pdf) · [Workbook](workbook.ipynb) · [Extended reading PDF](extended_reading.pdf)

**You are here:** How can small model errors compound under planning?

**Recall first:** [Week 05](../week-05-dqn/teaching_guide.md), [Week 08](../week-08-a2c-gae-trpo/teaching_guide.md). If unfamiliar, use the [repair tasks](../docs/LEARNING_MAP.md#if-a-prerequisite-is-missing).

**Visual anchor:** [See the connected diagram](../docs/CONCEPT_ATLAS.md#where-dqn-sends-the-gradient). Use it to explain the mechanism before the derivation.

Use this guide before Gaussian KL, lambda-return, and the world-model exercises.

**Statistics companion:** [Shared model bias can hide behind ensemble agreement](#statistics-bridge-shared-model-bias-can-hide-behind-ensemble-agreement) · [Expectation and variance](../docs/statistics/02-expectation-variance.md) · [Regression and validation](../docs/statistics/06-regression-validation.md) · [Textbook source map](../docs/statistics/SOURCES.md).

**Start here.** Compute a short imagined return with the correct continuation masks, then compare imagined rewards and state predictions with held-out real transitions.

## Learning bridge

Follow [the staged learning path](../docs/LEARNING_PATH.md) when a topic is new.

- **Carry forward:** Retrieve week 2’s known model and week 4’s finite-horizon bootstrap; week 14 reminds you where logs lack coverage.
- **Add one difficulty:** Replace the known map with a learned model and compare imagined returns with actual outcomes. Longer imagination can compound an incorrect reward or transition model.
- **Try after the worked example:** Use [the model-error experiment](../interactive/index.html#model). Predict the discounted optimism over three steps if the model invents reward 1 each step but reality gives 0, with gamma 0.9. The toy is finite planning, not Dreamer or MuZero training.

<details><summary>Check your prediction</summary>

The gap is 1+0.9+0.9²=2.71. Even this simple per-step reward error compounds; transition errors can also change which future states are imagined.

</details>

**Carry it onward:** [Week 17](../week-17-exploration-meta/teaching_guide.md) puts the agent back in the real environment. Compare a world model's error on a future observation with a curiosity predictor's error on the fixed features of an observation it has already reached.


## Choose your explanation depth

Where imagined credit must stop. Open the layer you need, then continue to the complete derivation and examples below.

<details class="explanation-layer">
<summary>1 · Intuition</summary>

A world model supplies guessed transitions, rewards and continuation probabilities. A lambda return blends a short bootstrap with longer imagined rewards. Once an imagined transition is terminal, no later reward or value should flow backward across it.

</details>

<details class="explanation-layer">
<summary>2 · A numerical case</summary>

Use rewards `[1, 2]`, values `[10, 20, 30]`, γ = 0.9 and λ = 0.5. With continuation `[1, 0]`, the last return is **2** and the first is **10.9**: 1 + 0.9 × (0.5 × 20 + 0.5 × 2). Changing the final value from 30 to 300 must leave both answers unchanged.

</details>

<details class="explanation-layer">
<summary>3 · Derivation and assumptions</summary>

In the helper, $r_t,c_t$ belong to the transition from $z_t$ to $z_{t+1}$ and $v_{t+1}=V(z_{t+1})$. Set $G_H=v_H$ and recurse $G_t=r_t+\gamma c_t[(1-\lambda)v_{t+1}+\lambda G_{t+1}]$. A zero $c_t$ removes both future terms. The identity defines a model-based target; its accuracy still depends on the learned reward, continuation and latent dynamics.

</details>

**Investigate in Jupyter.** Open [Exercise 2: `lam_ret`](workbook.ipynb#cell-9), then call `exercise_2_lambda_return` with lists of one-element tensors and the numbers above. Expect **[10.9, 2]**. Perturb the terminal bootstrap by a factor of ten. If the result changes, the mask or value index is wrong. [Exercise 7](workbook.ipynb#cell-24) reports separate model-loss components; it does not turn a falling reconstruction loss into evidence of accurate counterfactual planning.

## Mechanism at a glance

```mermaid
flowchart LR
    O["Real observations"] --> P["Posterior state estimate"]
    P --> I["Prior imagines future transitions"]
    I --> V["Predicted rewards and terminal bootstrap"]
```

**Read the diagram:** Real observations correct the latent estimate. Future imagination uses the learned prior, so model error can accumulate before the critic supplies the final bootstrap.

## Connect to what you know

Bellman targets bootstrap beyond observed rewards; a world model additionally predicts unobserved transitions.
An RSSM combines recurrent memory with a stochastic latent state.
Real observations update a posterior; imagined rollouts use only the learned prior.
The critic remains important because imagination stops at a finite horizon.

## Analogy: a flight simulator built from flight logs

A flight simulator built from logs remembers recent controls and keeps a belief about hidden wind. Suppose the prior probability of wind is $0.2$. An instrument flashes on $80\%$ of windy flights and $10\%$ of calm flights. Out of 100 comparable flights, expect 16 windy flashes and eight calm ones. After a flash the posterior wind probability is $16/24=2/3$. The real reading supplied information. A flash invented inside the simulator supplies no new observation about the actual flight.

In the project's recurrent state-space model the prior predicts a latent distribution from history, and the posterior also receives an observation. The binary wind calculation illustrates that distinction. Imagine three steps with a systematic reward overestimate of $0.2$ per step, discount $0.9$ and otherwise exact predictions. The imagined return is already high by $0.2(1+0.9+0.9^2)=0.542$. More simulated flights can measure that biased mean very precisely.

## Derivation: where the world-model objective comes from

Write $y_t=(o_t,r_t,c_t)$ for consistently indexed prediction targets.
Condition on the action history, and let $q(z_{1:T}|y,a)$ be a posterior approximation.
For these steps assume positive finite evidence, common latent support for the joint and the approximate posterior at the observed history, and finite expectations of the displayed log densities. Nondegenerate Gaussian latent factors have common support. If the approximate posterior assigns zero probability to a region with positive joint mass, Step 1 misses that region. If it puts mass where the joint density vanishes, the log bound can be negative infinity.
Use $z$ here to avoid confusing the latent with an environment state named s.

1. Insert the posterior density inside the evidence integral:

   $$\log p_\theta(y|a)=\log\mathbb E_q\left[\frac{p_\theta(y,z|a)}{q_\phi(z|y,a)}\right].$$

2. Apply Jensen's inequality to the concave logarithm:

   $$\log p_\theta(y|a)\ge\mathbb E_q[\log p_\theta(y,z|a)-\log q_\phi(z|y,a)].$$

3. Factor the sequence using deterministic recurrent state $h_t$ and stochastic $z_t$.
4. Collect observation, reward, and continuation log likelihoods, and prior/posterior terms:

   $$ELBO=\sum_t\mathbb E_q[\log p(o_t|h_t,z_t)+\log p(r_t|h_t,z_t)+\log p(c_t|h_t,z_t)]
   -\sum_t\mathbb E_q[KL(q(z_t|h_t,o_t)\|p(z_t|h_t))].$$

5. Negate to obtain a loss: prediction losses plus KL.
   Gaussian likelihoods with fixed variance yield scaled squared errors;
   a Bernoulli continuation likelihood yields binary cross-entropy.
6. A KL coefficient $\beta\ne1$, free-nats clipping, or KL-balancing stop-gradients changes training.
   Those modifications should not be presented as the unchanged exact ELBO derivation.

This is an ELBO derivation under the stated factorization, not a guarantee of an accurate simulator.
See [Dreamer](https://arxiv.org/abs/1912.01603) for learning behavior in latent imagination.

## Worked example 1 — Gaussian disagreement and KL direction

**Predict:** if posterior and prior disagree in mean and variance, should swapping their roles preserve KL?
Use posterior $q=\mathcal N(1,1)$ and prior $p=\mathcal N(0,4)$, where the second number is variance.

**Calculate:** for scalar Gaussians,

$$KL(q\|p)=\log\frac{\sigma_p}{\sigma_q}
+\frac{\sigma_q^2+(\mu_q-\mu_p)^2}{2\sigma_p^2}-\frac12.$$

With $\sigma_q=1$, $\sigma_p=2$,
$KL(q\|p)=\log2+(1+1)/8-0.5=0.443147$ nats.
In the reverse direction,
$KL(p\|q)=\log(1/2)+(4+1)/2-0.5=1.306853$ nats.
For $q=p$, every dimension contributes $\log1+(1+0)/2-0.5=0$.

**Interpret:** KL is asymmetric; a broad prior and narrow posterior are not interchangeable.
Diagonal multidimensional KL sums coordinate contributions; a batch reduction is a separate operation.
For equal unit variances and means 1 versus 0, KL would be $1/2$, not zero.

## Derivation bridge — lambda returns in imagination

For horizon H, supply rewards $r_0,\ldots,r_{H-1}$, values $V_0,\ldots,V_H$,
and continuation probabilities $c_t\in[0,1]$.
Set $G_H=V_H$ and work backward:

$$G_t=r_t+\gamma c_t[(1-\lambda)V_{t+1}+\lambda G_{t+1}].$$

The bracket mixes one-step bootstrapping and a longer return.
At $\lambda=0$ it is the one-step target; at $\lambda=1$ it uses all imagined rewards plus the final bootstrap.
At a true terminal transition $c_t=0$, the target is exactly $r_t$.

## Worked example 2 — a terminal boundary stops propagation

**Predict:** can a large terminal-state value contaminate an earlier target?
Take $r=(1,2)$, $V=(4,3,10)$, $c=(1,0)$, $\gamma=0.9$, $\lambda=0.5$.

**Calculate:** initialize $G_2=10$.
Then $G_1=2+0.9(0)[0.5(10)+0.5(10)]=2$.
Next $G_0=1+0.9[0.5(3)+0.5(2)]=3.25$.
Advantages are $G-V=(-0.75,-1)$.
At $\lambda=0$, $G_0=1+0.9(3)=3.7$.
At $\lambda=1$, $G_0=1+0.9(2)=2.8$.

**Interpret:** the terminal mask removes $V_2$, but at lambda below 1, $V_1$ still enters the earlier target.
For the sampled first action with probability 0.6, the REINFORCE loss contribution is
$-\log(0.6)(-0.75)=-0.383119$.
This scalar is a loss value; the gradient is $-A\nabla\log\pi$, with advantage detached.
A negative advantage makes gradient descent reduce the sampled action's probability.

## Worked example 3 — small one-step model errors can affect many rewards

**Predict:** does a 0.1 state error per step necessarily produce total return error $0.1H$?
Consider true deterministic dynamics $x_{t+1}=x_t$, $x_0=0$.
The model predicts $\hat x_{t+1}=\hat x_t+0.1$.
Let the reward function be exactly known: $r_t=x_t$, with no discount for this finite example.

**Calculate:** true states and rewards are all zero.
Model states at times 0–3 are $(0,0.1,0.2,0.3)$.
For four rewards, the model return is $0+0.1+0.2+0.3=0.6$.
In general, its H-step error is
$0.1\sum_{t=0}^{H-1}t=0.1H(H-1)/2$.
For H=10 this is 4.5, although the local transition error is only 0.1.

**Interpret:** transition error changes future states, which can change many later rewards.
This toy has quadratic growth, not a universal model-error bound.
Actual bounds require reward scale, transition-error metric, distributional assumptions, and policy shift.
Short rollouts branched from real states are motivated by this tradeoff; see [MBPO](https://arxiv.org/abs/1906.08253).

## Code bridge and what the toy does not yet demonstrate

- [world_model.py](project/world_model.py): `RSSM.observe_step` uses a real observation;
  `imagine_step` uses the prior without that correction. `kl_gaussian` implements the direction in example 1.
- [train.py](project/train.py): `_world_model_update` returns reconstruction, reward, continuation,
  KL, and total losses; `_lambda_return` expects H rewards and H+1 values.
- `_imagine_from_states` samples discrete actions and records log probabilities for the actor loss.
  The training loss uses detached returns/advantages for the REINFORCE update.
- [solutions.py](project/solutions.py): exercise 5 demonstrates KL balancing separately from the training loop.
  Exercise 6 reports first/last evaluation return, not matched imagined/real trajectories.
  Exercise 7 returns the final iteration's mean world-model loss components and evaluation return.
- `_posterior_policy` keeps a latent state and the previously executed action for
  each episode. Training encodes the chunk's initial observation, and padded transitions
  receive zero weight in the world-model loss. Time limits end collection but do not
  teach the continuation head that the physical system entered an absorbing terminal.
- Imagination keeps the world model frozen; actor gradients use sampled action log
  probabilities and detached advantages. This omits Dreamer's differentiable dynamics
  actor update and its full replay/burn-in implementation.

Exercise 6's first/last evaluation return is not a matched imagined/real diagnostic.
A proper imagined/real comparison needs the same initial history, matched actions, and a common observable representation.

## Notebook investigation: compare a model with the world it is supposed to predict

Open [the actual Jupyter workbook](workbook.ipynb) and find **Exercises 1, 2 and 7**.
The [GitHub week folder](https://github.com/samuel-zhang01/STUDY-RL/tree/main/week-16-model-based)
contains this notebook, its `project/` imports and tests. Follow the
[download and Jupyter workflow](../docs/LEARNING_MAP.md#download-and-open-the-jupyter-materials)
so the shared `common/` package is available.

Begin with the diagonal-Gaussian KL in exercise 1: swapping prior and posterior should generally
change its value. In exercise 2, use a continuation flag of zero and verify that arbitrarily large
future values cannot cross that terminal boundary.

Inspect the world-model loss components in exercise 7 separately, with their scales labelled.
A lower total loss could trade worse reward prediction for better reconstruction; it is not an
unqualified simulation-accuracy score. As a small notebook extension, plot the guide's analytic
model-error example over horizon H: `0.1 H(H-1)/2`, giving 0.6 at H=4 and 4.5 at H=10.
Explain each point from accumulated state drift. For a real imagined/observed comparison, match the
initial history and action sequence; exercise 6's first/last policy return does not perform that comparison.

<details>
<summary>Check your interpretation: Why is a visually accurate reconstruction insufficient for planning?</summary>

The representation can preserve pixels while missing action-dependent reward or transition details. Planning needs accurate consequences under the policy’s proposed actions, including their coverage.

</details>

## Statistics bridge: Shared model bias can hide behind ensemble agreement

**Model and unit.** A three-step model predicts reward 1 at every step while the true reward is 0.8. Gamma is 0.9, and the horizon and transitions are held fixed.

**Calculate before running.** The model predicts $1+0.9+0.9^2=2.71$. The true value is $0.8(2.71)=2.168$, so the return error is 0.542. Five identical models have ensemble disagreement zero while all share that same error.

**Interpret the result.** Agreement measures dispersion among models, not accuracy against the environment. The fixture isolates persistent reward bias; learned transitions and planner-driven distribution shift can create additional errors. Reconstruction loss alone does not bound this return discrepancy.

**Change one assumption.** Extend the constant reward bias 0.2 indefinitely at gamma=0.9. What return bias follows under this deliberately simple model? Which held-out observations would challenge it?

<details><summary>Check the changed assumption</summary>

The discounted bias is $0.2/(1-0.9)=2$. Compare predicted and observed rewards and transitions on a separate real-data evaluation protocol, including actions selected by the planner.

</details>

Work through the [foundation lesson](../docs/statistics/02-expectation-variance.md) and the statistics investigation near the end of the [workbook](workbook.ipynb). Textbook grounding: Siegrist §§4.1, 7.1, PDF pp.439, 896; Ross §§9.2–9.4, PDF pp.421–429; [edition and page details](../docs/statistics/SOURCES.md). These are course-created numerical fixtures, not new benchmark measurements.

## Retrieval and transfer

<details>
<summary>1. Which distribution supplies the latent during imagination: posterior or prior?</summary>

The prior, because future real observations are unavailable. A posterior state inferred from real history can initialize the imagined rollout.
</details>

<details>
<summary>2. Does more imagined data always make the real policy better?</summary>

No. It can reduce optimization noise while amplifying a systematic model error. Evaluate on real or independently held-out environment rollouts and compare horizons.
</details>

<details>
<summary>3. With lambda=1 and horizon H, is the return necessarily a full Monte Carlo return?</summary>

No. It still bootstraps from V_H when the horizon ends before true termination. It is Monte Carlo to the end only when the rollout reaches a terminal boundary with no remaining bootstrap.
</details>

Arithmetic checks: both KL directions, lambda endpoints/terminal masks, actor loss, and model-error sums were recomputed in Python.
