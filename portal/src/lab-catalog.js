// Menu labels and lesson links are available before an experiment is opened.
export const PLOTS = {
  bandits: {title:'The cost of learning', week:'01', folder:'week-01-mdps-bandits', description:'Compare exploration and greedy learning on the same seeded bandit. Follow reward estimates and cumulative expected opportunity cost.', question:'Can a good early guess become a bad habit?', kind:'Exploration'},
  gridworld: {title:'Watch the future travel', week:'02', folder:'week-02-bellman-dp', description:'A value-iteration heatmap. Step through synchronous backups and inspect every action behind a state’s next value.', question:'How many sweeps until a distant reward can affect this state?', kind:'Dynamic programming'},
  'ppo-geometry': {title:'Where PPO stops rewarding change', week:'09', folder:'week-09-ppo', description:'Move along the surrogate objective and its slope. Flip the advantage sign to see which side becomes flat.', question:'Does going outside the clip interval always remove the gradient?', kind:'Policy optimisation'},
  'importance-weights': {title:'When a few samples carry everything', week:'11', folder:'week-11-contextual-bandits-ope', description:'See importance weights, effective sample size and target-policy estimates change together on a reproducible log.', question:'Does having 200 logged decisions mean 200 useful observations?', kind:'Off-policy evaluation'}
};

export const STATISTICS_LABS={
 'sampling-distribution':{title:'How uncertain is an average?',short:'SD, SE & confidence intervals',description:'Repeat an entire experiment. Watch noisy observations become a sampling distribution of means.',question:'If the sample size becomes four times larger, what happens to the spread of individual returns and to the uncertainty of their average?',kind:'Sampling & estimation',week:1,firstStep:'Vary the sample size',cell:38},
 'paired-comparisons':{title:'Compare the change, seed by seed',short:'Paired algorithm comparisons',description:'Separate an algorithm’s improvement from the difficulty shared by a matched evaluation setting.',question:'If two algorithms share the same difficult evaluation conditions, why can their difference be much more stable than either return?',kind:'Experimental comparisons',week:24,firstStep:'Compare matched pairs',cell:30},
 'clustered-bootstrap':{title:'What counts as one observation?',short:'Dependence & the bootstrap',description:'Resample independent groups, and see what happens when repeated rows are treated as independent evidence.',question:'Does recording eight episodes from one trained policy give eight independent training runs?',kind:'Dependence & resampling',week:25,firstStep:'Vary within-group correlation',cell:36}
};

export const animations={
 timeline:{title:'Follow one episode',week:'01',description:'Step through the delivery task. Watch when each reward arrives and which power of the discount applies.'},
 bellman:{title:'Watch values travel backward',week:'02',description:'One synchronous Bellman sweep at a time. Each new value uses the previous sweep’s values.'},
 gae:{title:'Build an advantage backward',week:'08',description:'Turn three fixed TD residuals into GAE. See exactly where the trace parameter changes the contribution.'},
 groups:{title:'Compare the group baselines',week:'20',description:'Change the reward of one completion. Compare inclusive centring, leave-one-out and group standardisation.'}
};
