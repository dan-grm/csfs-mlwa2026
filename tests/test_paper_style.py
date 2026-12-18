"""Paper-figure colour rules (see the colour-semantics block in src/paper_style.py).

1. Every function that draws a paper figure takes its colours from paper_style: no hex literals,
   matplotlib named / tab: colours or built-in colormaps in its body.
2. Methods are told apart: no two methods share colour *and* marker, and distinct method colours
   stay distinguishable under simulated protan-, deutan- and tritanopia.
"""

import ast
import itertools
import re
from pathlib import Path

import numpy as np
import pytest

import paper_style as ps

SRC = Path(__file__).resolve().parents[1] / "src"

# file -> functions that draw a figure included in the paper or its supplement
PAPER_FIGURE_FUNCS = {
    "analyze_x1.py": ["plots"],
    "analyze_dev_figures.py": ["plot_anchor", "plot_drift"],
    "analyze_budget_sweep.py": ["per_dataset_curves", "plot_rank_vs_budget"],
    "analyze_fs_benchmark.py": ["_draw_cd", "_draw_pareto", "plot_pareto_regression", "plot_pareto_per_dataset"],
    "report_renewables.py": ["plot_fleet_runtime", "plot_adaptive_counts"],
    "analyze_x8.py": ["heatmaps"],
}

# "white" (backgrounds, gaps, hollow markers) and plain grey levels such as "0.9" (structural
# shading) are allowed; anything else that names a colour must come from paper_style.
FORBIDDEN = [
    (re.compile(r"#[0-9a-fA-F]{6}\b"), "hex colour"),
    (re.compile(r"[\"']tab:\w+[\"']"), "tab: colour"),
    (re.compile(r"get_cmap\(|cmap=[\"']"), "built-in colormap"),
    (re.compile(r"[\"'](black|red|green|blue|orange|purple|grey|gray|yellow|brown|pink|cyan|magenta)[\"']"),
     "named colour"),
]


def _function_sources(path: Path, names: list[str]) -> dict[str, str]:
    text = path.read_text()
    tree = ast.parse(text)
    found = {n.name: ast.get_source_segment(text, n) for n in ast.walk(tree)
             if isinstance(n, ast.FunctionDef) and n.name in names}
    missing = set(names) - set(found)
    assert not missing, f"{path.name}: paper-figure functions not found: {missing}"
    return found


@pytest.mark.parametrize("fname", sorted(PAPER_FIGURE_FUNCS))
def test_paper_figures_use_paper_style_colours(fname):
    for func, src in _function_sources(SRC / fname, PAPER_FIGURE_FUNCS[fname]).items():
        for pat, what in FORBIDDEN:
            hits = pat.findall(src)
            assert not hits, f"{fname}:{func} uses a {what} ({hits}); take it from paper_style"


def test_methods_differ_in_colour_or_marker():
    seen = {}
    for name, (colour, marker, _) in ps._STYLE.items():
        assert (colour, marker) not in seen, f"{name} and {seen[(colour, marker)]} share colour and marker"
        seen[(colour, marker)] = name


# Machado, Oliveira & Fernandes (2009), severity 1.0, applied in linear RGB.
CVD = {
    "protan": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
    "deutan": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
    "tritan": [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]],
}
MIN_DELTA_E = 12  # CIE76; the current palette's worst pair (SFS vs Boruta, protan) is ~14


def _linear(hex_colour: str) -> np.ndarray:
    c = np.array([int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _lab(rgb_linear: np.ndarray) -> np.ndarray:
    xyz = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]) \
        @ np.clip(rgb_linear, 0, 1) / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def test_method_colours_survive_colour_vision_deficiencies():
    # ablation arms are deliberately one grey (told apart by marker); compare the method hues
    colours = sorted({c for c, _, _ in ps._STYLE.values() if c != ps.ABLATION})
    for a, b in itertools.combinations(colours, 2):
        for kind, m in CVD.items():
            m = np.array(m)
            d = np.linalg.norm(_lab(m @ _linear(a)) - _lab(m @ _linear(b)))
            assert d >= MIN_DELTA_E, f"{a} vs {b} under {kind}: ΔE = {d:.1f} < {MIN_DELTA_E}"


def test_ramps_are_monotone_in_lightness():
    for name, ramp, sign in [("CSFS_RAMP", ps.CSFS_RAMP, -1), ("NEUTRAL_RAMP", ps.NEUTRAL_RAMP, -1)]:
        lightness = [_lab(_linear(c))[0] for c in ramp]
        assert all(sign * (b - a) > 3 for a, b in zip(lightness, lightness[1:])), (name, lightness)
