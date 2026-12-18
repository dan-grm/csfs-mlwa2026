import pickle

import numpy as np

from analyze_renewables import accepted_removals


def _run_dir(tmp_path, selected, clusters, ni_dirs, collapse=None):
    run = tmp_path / "run"
    run.mkdir()
    np.save(run / "selected_cluster_id.npy", np.array(selected))
    with open(run / "final_clusters.pkl", "wb") as f:
        pickle.dump(clusters, f)
    for d in ni_dirs:
        (run / "non_inferiority" / d).mkdir(parents=True)
    if collapse:
        np.save(run / "collapse_origin_cluster_id.npy", np.array([o for o, _ in collapse]))
        np.save(run / "collapse_remainder_cluster_id.npy", np.array([r for _, r in collapse]))
    return run


def test_cluster_feature_and_collapse_removals_resolve(tmp_path):
    clusters = {0: ["a", "b"], 1: ["c"], 5: ["e", "f"]}  # 5 = remainder split off cluster 2
    run = _run_dir(
        tmp_path,
        selected=[0, 1, 5],
        clusters=clusters,
        ni_dirs=["0/0", "1/feature_c", "2/feature_collapse_2"],
        collapse=[(2, 5)],
    )
    out = accepted_removals(run)
    assert [(o, c, f) for o, c, f, _ in out] == [(0, 0, ["a", "b"]), (1, 1, ["c"]), (2, 5, ["e", "f"])]
    assert [d.relative_to(run / "non_inferiority").as_posix() for *_, d in out] == [
        "0/0", "1/feature_c", "2/feature_collapse_2"]


def test_missing_artifacts_give_none(tmp_path):
    run = _run_dir(tmp_path, selected=[3], clusters={3: ["x", "y"]}, ni_dirs=["0/9"])
    assert accepted_removals(run)[0][3] is None
