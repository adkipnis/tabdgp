"""skill.py defines how well two models predict a table's y from its covariates (#112).

The summary axes hold only y's largest relation with a single covariate.
These skills read the covariates together, so flat.py checks with them what the axes miss.
"""

from __future__ import annotations

import numpy as np
from bayesvet import prediction
from scipy import stats
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tabdgp.covariates import Covariates
from tabdgp.outcome import Outcome

SKILLS = ['linear_skill', 'forest_skill']
MOST_ROWS = 2000  # a larger table enters by this many random rows
FOLDS = 5
FEWEST_PER_CLASS = 10  # two rows of the rarer class per fold
FOREST = {'n_estimators': 200, 'min_samples_leaf': 5}


def measure_skills(covariates: Covariates, outcome: Outcome, seed: int) -> np.ndarray:
    """The linear model's skill and the random forest's, on out-of-fold predictions: R² on the
    normal scores of a continuous or count y, the AUC of a binary one.
    Both are NaN if a binary y has too few rows in a class.
    """
    # the intercept is the models' own
    x = covariates.to_design().matrix[:, 1:]  # (n, d)
    y = outcome.columns['y']  # (n,)
    if len(y) > MOST_ROWS:
        rows = np.random.default_rng(seed).choice(len(y), MOST_ROWS, replace=False)
        x, y = x[rows], y[rows]

    if outcome.metadata['y'].type == 'binary':
        if np.bincount(y, minlength=2).min() < FEWEST_PER_CLASS:
            return np.full(len(SKILLS), np.nan)
        folds = StratifiedKFold(FOLDS, shuffle=True, random_state=seed)
        linear = LogisticRegression(max_iter=1000)
        forest = RandomForestClassifier(**FOREST, random_state=seed)
        method, score = 'predict_proba', prediction.auc
    else:
        # a heavy tail of y would otherwise decide R² alone
        y = stats.norm.ppf((stats.rankdata(y) - 0.5) / len(y))
        folds = KFold(FOLDS, shuffle=True, random_state=seed)
        linear = Ridge()
        forest = RandomForestRegressor(**FOREST, random_state=seed)
        method, score = 'predict', prediction.r2

    skills = []
    for model in (make_pipeline(StandardScaler(), linear), forest):
        predicted = cross_val_predict(model, x, y, cv=folds, method=method)
        # a classifier predicts a probability per class
        if predicted.ndim == 2:
            predicted = predicted[:, 1]
        # BayesVet reads draws of a batch of datasets, here one draw of one dataset
        skills.append(score(predicted[None, None], y[None]).item())
    return np.array(skills)
