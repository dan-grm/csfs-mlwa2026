## Configuration

All three share the same clustering and test backbone — **hierarchical clustering** · **pearson distance** · **average linkage** · **group-size 3** · **bootstrap_quantile NI test**. They differ only on the three knobs that govern how aggressively features are removed:

| config | NI margin | margin mode | NI anchor | collapse-redundant |
|--------|-----------|-------------|-----------|-------------------|
| csfs_quality | 0 | absolute | moving | off |
| csfs_balanced | 0.02 | relative | best | off |
| csfs_fast | 0.05 | relative | moving | on |

**quality** = zero margin → only near-lossless removals pass; the strictest, slowest.

**balanced** = 2% margin made safe by the high-water-mark best anchor (bounds cumulative drift).

**fast** = 5% margin + cluster-collapse tier, on the drift-prone moving anchor → most aggressive.