# Cluster-based Sequential Feature Selection

The domain language of a research toolkit for CSFS: a sequential feature selector that removes
clusters of redundant features per iteration, gated by a non-inferiority test. This glossary covers
the terms whose meaning has been argued out and settled. It is not a spec.

## Configuring a selection run

**Feature Selection Spec**:
The declarative configuration of one feature-selection run — everything a person can write in a
YAML file or type as a command-line flag.
_Avoid_: fs_config, config dict, params, settings

**Run Context**:
The objects a feature selector needs that no one can write in a config file, because they are
derived from the loaded dataset and the AutoML setup for that particular run.
_Avoid_: runtime config, context dict, run params

**n_features_to_select**:
The number of features a selector is asked to keep. Config surfaces spell it `n_features`
(`--n-features`, `feature_selection.n_features`); everywhere else the full name is canonical, and
the two must never appear as separate values of the same thing.
_Avoid_: n_features (outside a config surface), feature budget, k
