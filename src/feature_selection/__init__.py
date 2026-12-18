__all__ = ['ClusterSequentialFeatureSelector']


def __getattr__(name):
    # Lazy, so importing a light submodule (e.g. feature_selection.spec) does not
    # pay for the heavy selector module.
    if name == 'ClusterSequentialFeatureSelector':
        from .feature_selection import ClusterSequentialFeatureSelector
        return ClusterSequentialFeatureSelector
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
