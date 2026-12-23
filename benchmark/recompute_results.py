"""Recompute the main numbers of comparisons 1-6 and 8-11 from the saved scores.
usage: python benchmark/recompute_results.py
The upper bound of comparison 8 needs resampling of embryos and is not recomputed here."""
from pathlib import Path
import pandas as pd
O = Path(__file__).parent
if __name__ == '__main__':
    print('comparison, result')
    S = O / 'scores'; g = pd.read_csv(S / 'comparison_01_learned_model.csv'); u = g.groupby(['split', 'embryo', 'model']).local_score.mean().unstack(); print('1', (u.learned_model - u.lookup_known_times).mean(), len(u))
    t = pd.read_csv(S / 'comparisons_02_to_06_lookups_by_stage.csv', dtype=dict(split=str))
    for n, (a, b) in {2: ('correlated', 'causal'), 3: ('correlated_linear', 'correlated'), 4: ('correlated', 'causal'), 5: ('correlated', 'causal'), 6: ('correlated', 'causal')}.items():
        m = t[t.comparison == n].groupby(['embryo', 'block', 'model']).local_score.mean().unstack(); d = (m['lookup_' + a] - m['lookup_' + b]).groupby('embryo').mean(); print(n, round(d.mean(), 5), f'{(d < 0).sum()} of {len(d)}')
    d = pd.read_csv(S / 'comparison_06_cmap_differences_um.csv').groupby('embryo').local_difference_um.mean(); print('6 um', d.mean(), (d < 0).sum())
    for n, f, a, b in ((8, 'comparison_08_force_model', 'force_model', 'projection'), (11, 'comparison_11_shape_feedback', 'feedback', 'free_motion')):
        x = pd.read_csv(S / f'{f}.csv'); x['s'] = x.local_score_um / x.scale_um; x['A'] = x.distance_between_samples_um / x.scale_um; x['E'] = x.distance_to_observation_um / x.scale_um
        s = x.groupby('model').s.mean(); r = x.groupby('model')[['A', 'E']].mean(); r = r.A / r.E; print(n, s[a] - s[b], 'ratios', round(r[a], 3), round(r[b], 3))
    x = pd.read_csv(S / 'comparison_09_partition.csv'); x = x[(x.condition == 'main') & x.nuclei_stage.isin(['4-11', '12-23', '24-49'])]; print('9', x.groupby('nuclei_stage').dice_median.median().round(3).to_dict(), len(x))
    x = pd.read_csv(S / 'comparison_10_occupied_space.csv'); print('10', x.groupby('nuclei_stage').dice.median().round(3).to_dict(), len(x))
