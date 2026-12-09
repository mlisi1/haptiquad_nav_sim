"""
tuning_plotting.py — generates plots from a completed (or in-progress)
tuning_sweep_orchestrator.py results directory
(<results_dir>/<tag>/csv/summary.csv).

Independent from plotting.py (mass/mu sweep) and timing_plotting.py
(lateral-length sweep) -- different summary.csv schema, different question
(how contact-probe TIMING parameters affect classification time and
correctness, not classification accuracy vs. mass/friction or task time vs.
obstacle length). No ROS import here either, so it runs standalone against
any past tuning-sweep results.

Config-driven, one YAML file per plot, same mechanism as plotting.py (see
that module's docstring): generate_all() writes (or, on a re-run, reads
back and reuses) <tag_dir>/plots/config/<plot_name>.yaml for every plot via
the shared plot_config.load_or_init_config() -- edit any of those files and
re-run to change just that plot's titles/axis labels/legend text/colors/
figure size, no simulation, no ROS, no rebuild required. See
default_config() below for every tunable and its default. generate_all()
also bundles this module + plot_config.py + a tiny standalone runner into
<tag_dir>/plot_scripts/, so the results folder is self-contained -- see
plotting.py's module docstring for the full rationale, identical here.

Design note -- tuning_sweep_orchestrator.py runs a FULL FACTORIAL design,
so each "vs param" curve groups on that parameter's column across every row,
i.e. averages over all combinations of the other parameters: the main effect
of that parameter in a balanced design. (Older one-at-a-time sweeps, e.g.
tuning_sweep_01, also plot correctly this way, since every row logged every
parameter's actual value.) Interactions are what combo_ranking is for.

The swept parameters are read from <tag_dir>/tuning_sweep_config.yaml
(sweep_params, written by the orchestrator); older runs without it fall back
to the six window-rule parameters of tuning_sweep_02.

For each swept contact-probe parameter, two files:
  time_vs_<param>.png         — the metric this sweep chiefly exists to
                                 characterize: time to DECISION
                                 (classify_time window itself), time
                                 PROBE-entry to DECISION (the actual
                                 "classification time", including
                                 approach-to-contact + contact_hold_time),
                                 and classification CORRECTNESS (fraction
                                 matching the expected label for that arm) --
                                 movable/solid overlaid, vs. that parameter's
                                 value.
  diagnostics_vs_<param>.png  — peak roll/pitch (stability) and mean wrench
                                 latency (directly relevant to
                                 wrench_filter_window, but shown for every
                                 parameter in case of cross-effects) vs. that
                                 parameter's value.
Plus:
  combo_ranking.png / .csv    — every parameter combination's accuracy (over
                                 both arms and all repeats) vs. its mean
                                 probe-to-decision time; the CSV ranks them
                                 (most accurate first, then fastest). This is
                                 the table to pick the final parameters from.
  <arm>_accuracy_interactions.png (movable and solid)
                              — per-arm accuracy heatmaps: probe_speed x
                                 contact_hold_time, then one panel per
                                 probe_speed (default classify_time x
                                 contact_hold_time; configurable) -- the
                                 interactions the main-effect curves hide.
                                 With the 'window' rule the unsafe errors are
                                 on the solid arm; with 'event' a movable
                                 object that never advances in time is called
                                 SOLID on timeout, so both arms matter.
  accuracy_vs_contact_latency.png / .csv
                              — accuracy (configurable: both arms, solid or
                                 movable) vs. contact-onset -> decision
                                 latency per parameter cell, highlighted
                                 cells marked.
And one whole-sweep sanity check:
  diagnostics_over_sweep.png  — loop rate / wrench latency vs. trial_id, to
                                 confirm contact_probe_manager stayed healthy
                                 across the whole run.
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # headless
import matplotlib.pyplot as plt

try:
    # Normal case: imported as haptiquad_nav_eval.tuning_plotting.
    from haptiquad_nav_eval.plot_config import (load_or_init_config, bundle_scripts,
                                                exclude_duration_outliers)
except ImportError:
    # Self-contained plot_scripts/ bundle case (see bundle_scripts() below):
    # plot_config.py sits flat next to this file with no package wrapper,
    # and regenerate.py has already put that directory on sys.path.
    from plot_config import load_or_init_config, bundle_scripts, exclude_duration_outliers

ARM_COLORS = {'movable': 'tab:green', 'solid': 'tab:red'}
ARM_ORDER = ('movable', 'solid')

# tuning_sweep_02 ('window' rule); newer runs list theirs in
# tuning_sweep_config.yaml (see sweep_params_for()).
SWEEP_PARAMS = [
    'probe_speed', 'probe_distance', 'contact_hold_time',
    'classify_time', 'classification_force_settle_time', 'wrench_filter_window',
]
# Parameters pooled when grouping into cells (barely move timing/accuracy).
POOLED_PARAMS = ('probe_distance', 'wrench_filter_window')

PARAM_LABELS = {
    'probe_speed': 'probe_speed (m/s)',
    'probe_distance': 'probe_distance (m)',
    'contact_hold_time': 'contact_hold_time (s)',
    'classify_time': 'classify_time (s)',
    'classification_force_settle_time': 'classification_force_settle_time (s)',
    'wrench_filter_window': 'wrench_filter_window (samples)',
    'classification_force_avg_time': 'classification_force_avg_time (s)',
    'classification_max_force_rate': 'classification_max_force_rate (N/s)',
    'classification_advance_fraction': 'classification_advance_fraction',
    'classification_timeout': 'classification_timeout (s)',
}


def _sweep_config(tag_dir):
    path = os.path.join(tag_dir, 'tuning_sweep_config.yaml')
    if not os.path.exists(path):
        return {}
    import yaml
    with open(path) as f:
        return yaml.safe_load(f) or {}


def sweep_params_for(tag_dir):
    return list(_sweep_config(tag_dir).get('sweep_params') or SWEEP_PARAMS)


# ── Default configuration ────────────────────────────────────────────────────
# One key per plot (matching its output filename stem): time_vs_<param> and
# diagnostics_vs_<param> for each of the six SWEEP_PARAMS, plus
# diagnostics_over_sweep. Nothing here is read directly by the plot
# functions at call time except via the `cfg` argument they're passed -- see
# plot_config.load_or_init_config()'s docstring.

def default_config(sweep_params=None, decision='window'):
    sweep_params = list(sweep_params or SWEEP_PARAMS)
    cfg = {
        'outlier_filter': {
            'enabled': True,
            # t_probe_to_classify_exit_s is this sweep's own core metric
            # (the "classification time" it exists to characterize) and the
            # one that would blow up if a trial hit an undetected sim
            # glitch -- see plot_config.exclude_duration_outliers()'s
            # docstring for why this filter exists alongside sim_anomaly.
            'value_col': 't_probe_to_classify_exit_s',
            'group_by': ['trial_mode'],   # median computed per arm
            'multiplier': 3.0,
            'min_group_size': 3,
        },
    }
    for param in sweep_params:
        xlabel = PARAM_LABELS.get(param, param)
        cfg['time_vs_%s' % param] = {
            'figsize': [8, 11],
            'dpi': 150,
            'xlabel': xlabel,
            'decision_ylabel': 'time (s)',
            'decision_title': 'Time to classification DECISION (classify_time window itself)',
            'full_ylabel': 'time (s)',
            'full_title': 'Time PROBE-entry to DECISION\n'
                         '(the "classification time" this sweep tunes)',
            'full_title_fontsize': 10,
            'accuracy_ylabel': 'fraction correctly classified',
            'accuracy_title': 'Classification correctness vs. expected label',
            'legend_fontsize': 8,
            # Per-arm color override, merged over the built-in ARM_COLORS
            # (movable/solid).
            'colors': {},
        }
        cfg['diagnostics_vs_%s' % param] = {
            'figsize': [7, 8],
            'dpi': 150,
            'xlabel': xlabel,
            'stability_ylabel': 'peak |roll or pitch| (deg)',
            'stability_title': 'Base stability during the trial',
            'latency_ylabel': 'mean wrench latency (ms)',
            'latency_title': 'contact_probe_manager wrench latency',
            'legend_fontsize': 8,
            'colors': {},
        }
    cfg['combo_ranking'] = {
        'figsize': [8, 6],
        'dpi': 150,
        'top_n': 10,                 # highlighted in the plot
        'point_color': 'tab:gray',
        'top_color': 'tab:blue',
        'xlabel': 'mean time PROBE-entry to DECISION (s)',
        'ylabel': 'fraction correctly classified (both arms)',
        'title': 'Parameter combinations: accuracy vs. classification time',
    }
    # Heatmap layout: panel 0 = row x col over everything; then one panel per
    # value of panel_by showing panel_row x panel_col.
    panel_row = ('classification_max_force_rate' if 'classification_max_force_rate' in sweep_params
                 else 'classify_time')
    for arm in ARM_ORDER:
        cfg['%s_accuracy_interactions' % arm] = {
            'figsize': [15, 4.5],
            'dpi': 150,
            'cmap': 'RdYlGn',
            'vmin': 0.5,
            'row': 'probe_speed', 'col': 'contact_hold_time',
            'panel_by': 'probe_speed', 'panel_row': panel_row, 'panel_col': 'contact_hold_time',
            'title': '%s-arm accuracy (fraction classified %s); cell text = accuracy / n trials'
                     % (arm.upper(), _expected_label(arm)),
        }
    group = [p for p in sweep_params if p not in POOLED_PARAMS]
    if decision == 'event':
        highlight = {
            'hardware (0.12/0.4/0.6)': {'probe_speed': 0.12, 'contact_hold_time': 0.4,
                                        'classify_time': 0.6,
                                        'classification_force_avg_time': 0.4,
                                        'classification_max_force_rate': 20.0},
        }
        metric = 'accuracy'
    else:
        highlight = {
            'baseline (0.3/1.0/0.6/0.2)': {'probe_speed': 0.3, 'contact_hold_time': 1.0,
                                           'classify_time': 0.6,
                                           'classification_force_settle_time': 0.2},
            'selected (0.4/0.4/0.6/0.2)': {'probe_speed': 0.4, 'contact_hold_time': 0.4,
                                           'classify_time': 0.6,
                                           'classification_force_settle_time': 0.2},
        }
        metric = 'solid_accuracy'
    cfg['accuracy_vs_contact_latency'] = {
        'figsize': [8, 6],
        'dpi': 150,
        # Each point is one cell of these parameters (the others pooled).
        'group_params': group,
        # 'accuracy' (both arms) | 'solid_accuracy' | 'movable_accuracy'
        'metric': metric,
        # Highlighted points: {label: {param: value, ...}} over group_params.
        'highlight': {k: {p: v for p, v in sel.items() if p in group}
                      for k, sel in highlight.items()},
        'xlabel': 'median time CONTACT-onset to DECISION, correct trials (s)',
        'ylabel': {'accuracy': 'accuracy (both arms)', 'solid_accuracy': 'SOLID-arm accuracy',
                   'movable_accuracy': 'MOVABLE-arm accuracy'}[metric],
        'title': 'Safety vs. latency per parameter cell\n(%s pooled)'
                 % ' and '.join(p for p in sweep_params if p in POOLED_PARAMS) or '-',
    }
    cfg['diagnostics_over_sweep'] = {
        'figsize': [8, 6],
        'dpi': 150,
        'target_loop_rate_hz': 10.0,
        'loop_rate_color': 'tab:blue',
        'latency_color': 'tab:orange',
        'legend_fontsize': 8,
        'title': 'contact_probe_manager runtime diagnostics over the tuning sweep',
    }
    return cfg


def _load_summary(tag_dir, config=None):
    path = os.path.join(tag_dir, 'csv', 'summary.csv')
    df = pd.read_csv(path)
    n_before = len(df)
    df = df[df['end_reason'] != 'superseded']  # forced-close artifacts, not real trials
    # A trial interrupted by a stack restart (run_sweep.sh) is re-run on
    # resume and can be logged twice; the later row is the complete one.
    df = df.drop_duplicates('trial_id', keep='last')
    # sim_anomaly (SimHealthMonitor, trial_core.py): a Gazebo physics
    # explosion/teleport, tip-over, out-of-range height, or a stall was
    # detected during the trial. Older summary.csv files predate this
    # column; skip the filter rather than KeyError on them.
    if 'sim_anomaly' in df.columns:
        df = df[df['sim_anomaly'].fillna('') == '']
    n_dropped = n_before - len(df)
    if n_dropped:
        print('[tuning_plotting] Excluded %d/%d rows (superseded/sim_anomaly) from %s' %
              (n_dropped, n_before, tag_dir))

    ocfg = (config or {}).get('outlier_filter', {})
    if ocfg.get('enabled', True):
        n_before_outliers = len(df)
        df, dropped = exclude_duration_outliers(
            df, ocfg.get('group_by', ['trial_mode']),
            ocfg.get('value_col', 't_probe_to_classify_exit_s'),
            multiplier=ocfg.get('multiplier', 3.0), min_group_size=ocfg.get('min_group_size', 3))
        if len(dropped):
            value_col = ocfg.get('value_col', 't_probe_to_classify_exit_s')
            print('[tuning_plotting] Excluded %d/%d rows as duration outliers from %s:' %
                  (len(dropped), n_before_outliers, tag_dir))
            for _, row in dropped.iterrows():
                print('    trial_id=%s trial_mode=%s %s=%.2f' %
                     (row['trial_id'], row['trial_mode'], value_col, row[value_col]))
    return df


def _expected_label(trial_mode):
    return 'MOVABLE' if trial_mode == 'movable' else 'SOLID'


def plot_time_vs_param(df, param, out_path, cfg):
    """Three stacked panels for one tunable parameter -- see module
    docstring. Raises if `param` has no non-NaN values (e.g. an
    incomplete/aborted run)."""
    d = df.dropna(subset=[param])
    if d.empty:
        raise ValueError('no rows with a value for %s' % param)

    colors = dict(ARM_COLORS, **cfg.get('colors', {}))
    fig, axes = plt.subplots(3, 1, figsize=cfg.get('figsize', (8, 11)), sharex=True)
    any_plotted = False

    for arm in ARM_ORDER:
        sub = d[d['trial_mode'] == arm]
        if sub.empty:
            continue
        color = colors.get(arm)
        any_plotted = True

        g_dec = sub.groupby(param)['time_to_decision_s'].agg(['mean', 'std']).sort_index()
        axes[0].errorbar(g_dec.index, g_dec['mean'], yerr=g_dec['std'].fillna(0.0),
                         marker='o', capsize=3, color=color, label=arm)

        g_full = sub.groupby(param)['t_probe_to_classify_exit_s'].agg(['mean', 'std']).sort_index()
        axes[1].errorbar(g_full.index, g_full['mean'], yerr=g_full['std'].fillna(0.0),
                         marker='o', capsize=3, color=color, label=arm)

        expected = _expected_label(arm)
        correct = (sub['classified_label'] == expected).astype(float)
        g_acc = correct.groupby(sub[param]).mean().sort_index()
        axes[2].plot(g_acc.index, g_acc.values, marker='o', color=color, label=arm)

    if not any_plotted:
        plt.close(fig)
        raise ValueError('no movable/solid rows for %s' % param)

    legend_fontsize = cfg.get('legend_fontsize', 8)
    axes[0].set_ylabel(cfg.get('decision_ylabel', 'time (s)'))
    axes[0].set_title(cfg.get('decision_title',
                              'Time to classification DECISION (classify_time window itself)'))
    axes[1].set_ylabel(cfg.get('full_ylabel', 'time (s)'))
    axes[1].set_title(cfg.get('full_title', 'Time PROBE-entry to DECISION\n'
                              '(the "classification time" this sweep tunes)'),
                      fontsize=cfg.get('full_title_fontsize', 10))
    axes[2].set_ylabel(cfg.get('accuracy_ylabel', 'fraction correctly classified'))
    axes[2].set_title(cfg.get('accuracy_title', 'Classification correctness vs. expected label'))
    axes[2].set_ylim(-0.05, 1.05)
    axes[2].set_xlabel(cfg.get('xlabel', PARAM_LABELS.get(param, param)))
    for ax in axes:
        ax.legend(fontsize=legend_fontsize)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=cfg.get('dpi', 150))
    plt.close(fig)


def plot_diagnostics_vs_param(df, param, out_path, cfg):
    """Stability (peak roll/pitch) and wrench-latency vs. one tunable
    parameter -- the "is this value actually safe/healthy" complement to
    plot_time_vs_param's pure timing curves."""
    d = df.dropna(subset=[param])
    if d.empty:
        raise ValueError('no rows with a value for %s' % param)

    colors = dict(ARM_COLORS, **cfg.get('colors', {}))
    fig, axes = plt.subplots(2, 1, figsize=cfg.get('figsize', (7, 8)), sharex=True)
    any_plotted = False

    for arm in ARM_ORDER:
        sub = d[d['trial_mode'] == arm]
        if sub.empty:
            continue
        color = colors.get(arm)
        any_plotted = True

        peak = sub[['peak_roll_deg', 'peak_pitch_deg']].max(axis=1)
        g_peak = peak.groupby(sub[param]).agg(['mean', 'std']).sort_index()
        axes[0].errorbar(g_peak.index, g_peak['mean'], yerr=g_peak['std'].fillna(0.0),
                         marker='o', capsize=3, color=color, label=arm)

        g_lat = sub.groupby(param)['cpm_wrench_latency_ms_mean'].agg(['mean', 'std']).sort_index()
        axes[1].errorbar(g_lat.index, g_lat['mean'], yerr=g_lat['std'].fillna(0.0),
                         marker='o', capsize=3, color=color, label=arm)

    if not any_plotted:
        plt.close(fig)
        raise ValueError('no movable/solid rows for %s' % param)

    legend_fontsize = cfg.get('legend_fontsize', 8)
    axes[0].set_ylabel(cfg.get('stability_ylabel', 'peak |roll or pitch| (deg)'))
    axes[0].set_title(cfg.get('stability_title', 'Base stability during the trial'))
    axes[1].set_ylabel(cfg.get('latency_ylabel', 'mean wrench latency (ms)'))
    axes[1].set_title(cfg.get('latency_title', 'contact_probe_manager wrench latency'))
    axes[1].set_xlabel(cfg.get('xlabel', PARAM_LABELS.get(param, param)))
    for ax in axes:
        ax.legend(fontsize=legend_fontsize)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=cfg.get('dpi', 150))
    plt.close(fig)


def plot_combo_ranking(df, out_path, cfg):
    """One point per combo_id; writes the ranking next to the plot as
    combo_ranking.csv. Needs a full-factorial summary (combo_id column).
    Called with superseded rows KEPT (see generate_all): a trial the
    orchestrator gave up on because contact never happened is logged as
    superseded/INCOMPLETE and must count against its combination."""
    if 'combo_id' not in df.columns:
        raise ValueError('no combo_id column (not a full-factorial tuning sweep)')
    d = df.assign(correct=df['classified_label'] == df['trial_mode'].map(_expected_label))
    agg = d.groupby('combo_id').agg(
        n=('trial_id', 'size'),
        accuracy=('correct', 'mean'),
        incomplete=('classified_label', lambda s: int((s == 'INCOMPLETE').sum())),
        mean_time_s=('t_probe_to_classify_exit_s', 'mean'),
        max_time_s=('t_probe_to_classify_exit_s', 'max'),
        **{p: (p, 'first') for p in cfg.get('sweep_params', SWEEP_PARAMS) if p in df.columns})
    agg = agg.sort_values(['accuracy', 'mean_time_s'], ascending=[False, True])
    agg.to_csv(os.path.splitext(out_path)[0] + '.csv')

    top = agg.head(cfg.get('top_n', 10))
    fig, ax = plt.subplots(figsize=cfg.get('figsize', [8, 6]))
    ax.scatter(agg['mean_time_s'], agg['accuracy'], s=14, alpha=0.5,
               color=cfg.get('point_color', 'tab:gray'), label='combination')
    ax.scatter(top['mean_time_s'], top['accuracy'], s=30,
               color=cfg.get('top_color', 'tab:blue'), label='top %d' % len(top))
    for cid, row in top.iterrows():
        ax.annotate(str(cid), (row['mean_time_s'], row['accuracy']),
                    fontsize=7, xytext=(3, 3), textcoords='offset points')
    ax.set_xlabel(cfg.get('xlabel', ''))
    ax.set_ylabel(cfg.get('ylabel', ''))
    ax.set_title(cfg.get('title', ''))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=cfg.get('dpi', 150))
    plt.close(fig)


def _heatmap(ax, d, row, col, cmap, vmin=0.5):
    """Accuracy over (row, col), cell text = accuracy / n."""
    acc = d.pivot_table('correct', row, col, aggfunc='mean').sort_index()
    n = d.pivot_table('correct', row, col, aggfunc='size').reindex_like(acc)
    im = ax.imshow(acc.values, cmap=cmap, vmin=vmin, vmax=1.0, aspect='auto', origin='lower')
    for i in range(acc.shape[0]):
        for j in range(acc.shape[1]):
            if not np.isnan(acc.values[i, j]):
                ax.text(j, i, '%.2f\n%d' % (acc.values[i, j], n.values[i, j]),
                        ha='center', va='center', fontsize=8)
    ax.set_xticks(range(acc.shape[1]))
    ax.set_xticklabels(['%g' % v for v in acc.columns])
    ax.set_yticks(range(acc.shape[0]))
    ax.set_yticklabels(['%g' % v for v in acc.index])
    ax.set_xlabel(PARAM_LABELS.get(col, col))
    ax.set_ylabel(PARAM_LABELS.get(row, row))
    return im


def plot_accuracy_interactions(df, arm, out_path, cfg):
    """The main-effect curves in time_vs_<param> average over every other
    parameter; misclassifications are interactions. Panel 0: row x col over
    everything; then one panel_row x panel_col panel per panel_by value."""
    d = df[df['trial_mode'] == arm].assign(
        correct=lambda x: (x['classified_label'] == _expected_label(arm)).astype(float))
    if d.empty:
        raise ValueError('no %s rows' % arm)
    keys = [cfg.get(k) for k in ('row', 'col', 'panel_by', 'panel_row', 'panel_col')]
    missing = [k for k in keys if k not in d.columns]
    if missing:
        raise ValueError('columns not in summary: %s' % missing)
    row, col, panel_by, panel_row, panel_col = keys
    values = sorted(d[panel_by].dropna().unique())
    fig, axes = plt.subplots(1, 1 + len(values), figsize=cfg.get('figsize', [15, 4.5]),
                             gridspec_kw={'wspace': 0.35})
    cmap, vmin = cfg.get('cmap', 'RdYlGn'), cfg.get('vmin', 0.5)
    im = _heatmap(axes[0], d, row, col, cmap, vmin)
    axes[0].set_title('all other values pooled', fontsize=9)
    for ax, v in zip(axes[1:], values):
        _heatmap(ax, d[d[panel_by] == v], panel_row, panel_col, cmap, vmin)
        ax.set_title('%s = %g' % (panel_by, v), fontsize=9)
    fig.colorbar(im, ax=list(axes), shrink=0.8)
    fig.suptitle(cfg.get('title', ''))
    fig.savefig(out_path, dpi=cfg.get('dpi', 150), bbox_inches='tight')
    plt.close(fig)


def plot_accuracy_vs_contact_latency(df, out_path, cfg):
    """SOLID accuracy vs. contact-onset -> decision latency (~ hold +
    classify window) per parameter cell, with the configured highlight
    cells (current yaml vs. selected) marked. Contact-onset rather than
    probe-entry: probe-entry -> decision is dominated by approach / push
    travel (bimodal, ~1 s vs ~7-8 s), not by these parameters. Writes the
    table next to the plot as accuracy_vs_contact_latency.csv."""
    keys = [k for k in cfg.get('group_params', ['probe_speed', 'contact_hold_time',
                                                'classify_time',
                                                'classification_force_settle_time'])
            if k in df.columns]
    metric = cfg.get('metric', 'solid_accuracy')
    d = df.assign(correct=df['classified_label'] == df['trial_mode'].map(_expected_label),
                  latency=df['t_classify_exit'] - df['t_contact_onset'])
    rows = []
    for vals, g in d.groupby(keys):
        solid = g[g['trial_mode'] == 'solid']
        ok = g[g['correct']]
        rows.append(dict(zip(keys, vals), n=len(g), n_solid=len(solid),
                         accuracy=g['correct'].mean(),
                         solid_accuracy=solid['correct'].mean(),
                         movable_accuracy=g[g['trial_mode'] == 'movable']['correct'].mean(),
                         latency_median_s=ok['latency'].median(),
                         latency_max_s=ok['latency'].max()))
    agg = pd.DataFrame(rows).sort_values([metric, 'latency_median_s'],
                                         ascending=[False, True])
    agg.to_csv(os.path.splitext(out_path)[0] + '.csv', index=False)

    fig, ax = plt.subplots(figsize=cfg.get('figsize', [8, 6]))
    speeds = sorted(agg['probe_speed'].unique())
    for s, c in zip(speeds, plt.cm.viridis(np.linspace(0, 0.85, len(speeds)))):
        sub = agg[agg['probe_speed'] == s]
        ax.scatter(sub['latency_median_s'], sub[metric], s=22, alpha=0.7,
                   color=c, label='probe_speed %g' % s)
    for (label, sel), m in zip(cfg.get('highlight', {}).items(), ['s', '*']):
        mask = np.logical_and.reduce([np.isclose(agg[k], v) for k, v in sel.items()])
        hit = agg[mask]
        if not hit.empty:
            ax.scatter(hit['latency_median_s'], hit[metric], s=220, marker=m,
                       facecolors='none', edgecolors='k', linewidths=1.5,
                       label='%s: %.2f, %.2f s' % (label, hit[metric].iloc[0],
                                                   hit['latency_median_s'].iloc[0]))
    ax.set_xlabel(cfg.get('xlabel', ''))
    ax.set_ylabel(cfg.get('ylabel', ''))
    ax.set_title(cfg.get('title', ''), fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc='lower right')
    fig.tight_layout()
    fig.savefig(out_path, dpi=cfg.get('dpi', 150))
    plt.close(fig)


def plot_diagnostics_over_sweep(df, out_path, cfg):
    """Whole-sweep sanity check: did contact_probe_manager's loop rate /
    wrench latency stay stable trial to trial, independent of which
    parameter was being varied?"""
    d = df.sort_values('trial_id')
    target_hz = cfg.get('target_loop_rate_hz', 10.0)
    fig, axes = plt.subplots(2, 1, figsize=cfg.get('figsize', (8, 6)), sharex=True)
    axes[0].plot(d['trial_id'], d['cpm_loop_rate_hz_mean'], marker='o', ms=3,
                c=cfg.get('loop_rate_color', 'tab:blue'))
    axes[0].axhline(target_hz, ls='--', c='gray', lw=1, label='target (%.0f Hz)' % target_hz)
    axes[0].set_ylabel('loop rate (Hz)')
    axes[0].legend(fontsize=cfg.get('legend_fontsize', 8))
    axes[0].grid(alpha=0.3)
    axes[1].plot(d['trial_id'], d['cpm_wrench_latency_ms_mean'], marker='o', ms=3,
                c=cfg.get('latency_color', 'tab:orange'))
    axes[1].set_ylabel('wrench latency (ms)')
    axes[1].set_xlabel('trial_id')
    axes[1].grid(alpha=0.3)
    fig.suptitle(cfg.get('title', 'contact_probe_manager runtime diagnostics over the tuning sweep'))
    fig.tight_layout()
    fig.savefig(out_path, dpi=cfg.get('dpi', 150))
    plt.close(fig)


# ── Entry point ──────────────────────────────────────────────────────────────

_THIS_FILE = os.path.abspath(__file__)
_PLOT_CONFIG_FILE = os.path.join(os.path.dirname(_THIS_FILE), 'plot_config.py')

_REGENERATE_SCRIPT = '''#!/usr/bin/env python3
"""Standalone regenerator for this results folder's plots. No ROS, no
rospkg needed. Just:

    python3 regenerate.py

Requires: pandas, numpy, matplotlib, pyyaml (plain pip packages).
Edit the YAML files in ../plots/config/ first to change any plot's
titles/axis labels/legend text/colors/figure size, then re-run.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tuning_plotting import generate_all

if __name__ == '__main__':
    tag_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    written, errors = generate_all(tag_dir)
    for path in written:
        print('wrote', path)
    for filename, e in errors:
        print('SKIPPED %s: %s' % (filename, e), file=sys.stderr)
'''


def generate_all(tag_dir):
    """Writes every plot into <tag_dir>/plots/, per-plot config into
    <tag_dir>/plots/config/, and a self-contained script bundle into
    <tag_dir>/plot_scripts/ (see module docstring). Returns (written,
    errors) where written is a list of file paths and errors is a list of
    (filename, exception) tuples -- one bad/missing column skips only that
    plot, mirroring plotting.py's generate_all()."""
    sweep_params = sweep_params_for(tag_dir)
    decision = _sweep_config(tag_dir).get('classification_decision', 'window')
    config = load_or_init_config(tag_dir, default_config(sweep_params, decision))
    config.setdefault('combo_ranking', {})['sweep_params'] = sweep_params
    df = _load_summary(tag_dir, config)
    plots_dir = os.path.join(tag_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)

    written, errors = [], []

    def _run(filename, fn, *args):
        out_path = os.path.join(plots_dir, filename)
        section = os.path.splitext(filename)[0]
        try:
            fn(df, *args, out_path, config[section])
            written.append(out_path)
        except Exception as e:
            errors.append((filename, e))

    for param in sweep_params:
        _run('time_vs_%s.png' % param, plot_time_vs_param, param)
        _run('diagnostics_vs_%s.png' % param, plot_diagnostics_vs_param, param)
    raw = pd.read_csv(os.path.join(tag_dir, 'csv', 'summary.csv'))
    raw = raw.drop_duplicates('trial_id', keep='last')
    if 'sim_anomaly' in raw.columns:
        raw = raw[raw['sim_anomaly'].fillna('') == '']
    try:
        plot_combo_ranking(raw, os.path.join(plots_dir, 'combo_ranking.png'),
                           config['combo_ranking'])
        written.append(os.path.join(plots_dir, 'combo_ranking.png'))
    except Exception as e:
        errors.append(('combo_ranking.png', e))
    for arm in ARM_ORDER:
        _run('%s_accuracy_interactions.png' % arm, plot_accuracy_interactions, arm)
    _run('accuracy_vs_contact_latency.png', plot_accuracy_vs_contact_latency)
    _run('diagnostics_over_sweep.png', plot_diagnostics_over_sweep)

    bundle_scripts(tag_dir, [_THIS_FILE, _PLOT_CONFIG_FILE], _REGENERATE_SCRIPT)

    return written, errors
