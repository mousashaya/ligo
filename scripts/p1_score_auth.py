"""Score AresGW output the way arXiv:2509.05283 (Koloniari et al.) did.

Reimplements the algorithm of their notebook
`aresgw-variance/Sensitive Distance Plot/sensitive_distance_plot.ipynb`
(gitlab.com/Alexandra1120/aresgw-variance), which imports helpers from
`evaluator.py` in github.com/nnarenraju/sage. The three helpers it uses are
copied below verbatim from sage@251f6b03 (2024-07-29, the last change before
the paper), under sage's MIT licence:

    MIT License. Copyright (c) 2022 N. Naren Raju. Permission is hereby
    granted, free of charge, to any person obtaining a copy of this software
    ... (full text: sage repository, LICENSE).

Differences from the notebook are additions only: it logs which branch the
real-event removal takes for each listed event (removed / no trigger /
ambiguous), which the notebook skips silently, and it reports results at
several FAR points as JSON. Under 'matched' it reports detections and
sensitive distance at the SAME threshold, k background events above it
(k = 0, 1, 9, 10, 99, 100); the notebook's published pairing is detections
at k = 0/9/99 with distances at k = 1/10/100.

Usage:
  python -I p1_score_auth.py --fg-data fg.hdf --inj inj.hdf \
      --fg-events fgevents.hdf --bg-events bgevents.hdf \
      [--events-csv shifted_times.csv] [--out result.json]
"""
import argparse, json
import numpy as np, h5py


# ---- verbatim from sage@251f6b03 evaluator.py (MIT) ------------------------
def find_injection_times(fgfiles, injfile, padding_start=0, padding_end=0):
    duration = 0
    times = []
    for fpath in fgfiles:
        with h5py.File(fpath, 'r') as fp:
            det = list(fp.keys())[0]

            for key in fp[det].keys():
                ds = fp[f'{det}/{key}']
                start = ds.attrs['start_time']
                end = start + len(ds) * ds.attrs['delta_t']
                duration += end - start
                start += padding_start
                end -= padding_end
                if end > start:
                    times.append([start, end])

    with h5py.File(injfile, 'r') as fp:
        injtimes = fp['tc'][()]

    ret = np.full((len(times), len(injtimes)), False)
    for i, (start, end) in enumerate(times):
        ret[i] = np.logical_and(start <= injtimes, injtimes <= end)

    return duration, np.any(ret, axis=0)


def find_closest_index(array, value, assume_sorted=False):
    if len(array) == 0:
        raise ValueError('Cannot find closest index for empty input array.')
    if not assume_sorted:
        array = array.copy()
        array.sort()
    ridxs = np.searchsorted(array, value, side='right')
    lidxs = np.maximum(ridxs - 1, 0)
    comp = np.fabs(array[lidxs] - value) < \
           np.fabs(array[np.minimum(ridxs, len(array) - 1)] - value)  # noqa: E127, E501
    lisbetter = np.logical_or((ridxs == len(array)), comp)
    ridxs[lisbetter] -= 1
    return ridxs


def mchirp(mass1, mass2):
    return (mass1 * mass2) ** (3. / 5.) / (mass1 + mass2) ** (1. / 5.)
# ---------------------------------------------------------------------------


def read_events(path):
    with h5py.File(path, 'r') as fp:
        return np.vstack([fp['time'][()], fp['stat'][()], fp['var'][()]])


def remove_events(bg, event_times):
    """The notebook's removal rule, with each branch counted.

    For each listed time tc: windows (tc-0.5, tc+0.5), then (tc-0.5, tc+0.3),
    then (tc-0.3, tc+0.5). The first window holding exactly one background
    trigger has that trigger's stat set to 0. Otherwise the notebook skips the
    event silently; here it is counted.
    """
    bg = bg.copy()
    log = []
    for tc in sorted(event_times):
        t = bg[0]
        a = np.where((t < tc + 0.5) & (t > tc - 0.5))[0]
        b = np.where((t < tc + 0.3) & (t > tc - 0.5))[0]
        c = np.where((t < tc + 0.5) & (t > tc - 0.3))[0]
        if len(a) == 1:
            k, br = int(a[0]), 'removed'
        elif len(b) == 1:
            k, br = int(b[0]), 'removed (narrow window)'
        elif len(c) == 1:
            k, br = int(c[0]), 'removed (narrow window)'
        else:
            br = 'skipped: no trigger' if len(a) == 0 else f'skipped: {len(a)} triggers'
            log.append({'tc': float(tc), 'branch': br,
                        'max_stat_in_window': float(bg[1][a].max()) if len(a) else None})
            continue
        log.append({'tc': float(tc), 'branch': br, 'stat_zeroed': float(bg[1][k])})
        bg[1, k] = 0
    return bg, log


def score(fg_data, inj, fgev, bgev, event_times=()):
    dur, idxs = find_injection_times([fg_data], inj, padding_start=30, padding_end=30)
    with h5py.File(inj, 'r') as fp:
        injparams = {k: fp[k][()][idxs] for k in fp.keys()}
        use_chirp_distance = 'chirp_distance' in fp.keys()
    injtimes, dist = injparams['tc'], injparams['distance']
    # find_closest_index returns indices into the SORTED array; the notebook
    # then indexes the unsorted one. Correct only if tc is already sorted.
    assert np.all(np.diff(injtimes) >= 0), 'injection times not sorted'

    fg = read_events(fgev)
    bg = read_events(bgev)
    removal_log = []
    if len(event_times):
        bg, removal_log = remove_events(bg, event_times)

    fg = fg.T[fg[0].argsort()].T
    near = find_closest_index(injtimes, fg[0])
    diff = np.abs(injtimes[near] - fg[0])
    tp = diff <= fg[2]

    # best true-positive stat per injection (equivalent to the notebook's loop)
    best = {}
    for i, s in zip(near[tp], fg[1][tp]):
        if s > best.get(i, -np.inf):
            best[i] = s
    found = np.array(sorted(best.items(), key=lambda x: x[1])).T  # [idx, stat], ascending stat

    noise = np.sort(bg[1].copy())
    far = (len(noise) - np.arange(len(noise)) - 1) / dur

    nfound = len(found[1]) - np.searchsorted(found[1], noise, side='right')
    vtot = 4. / 3. * np.pi * dist.max() ** 3
    if use_chirp_distance:
        massc = mchirp(injparams['mass1'], injparams['mass2'])
        mcmax = massc.max()
        prefactor = vtot / (mcmax ** 2.5 * len(massc))
        fidx = np.searchsorted(found[1], noise, side='right')
        fm = np.flip(massc[found[0].astype(int)])
        cs = np.concatenate([np.flip(np.cumsum(fm ** 2.5)), np.zeros(1)])
        vol = prefactor * cs[fidx]
    else:
        vol = vtot / len(dist) * nfound
    rad = (3 * vol / (4 * np.pi)) ** (1. / 3.)

    # notebook convention: sort by FAR ascending, drop the first (FAR 0, the
    # loudest event); then entry k has k+1 background events above it.
    o = far.argsort()
    nf, rd, th = nfound[o][1:], rad[o][1:], noise[o][1:]
    out = {
        'duration_days': dur / 86400,
        'injections_in_data': int(idxs.sum()),
        'injections_found_any_stat': int(len(found[0])),
        'background_events': int(len(noise)),
        'chirp_mass_weighted': bool(use_chirp_distance),
        'loudest_background_stat': float(noise[-1]),
    }
    for k, name in ((0, '1/month'), (9, '10/month'), (99, '100/month')):
        out[name] = {'threshold_stat': float(th[k]), 'detections': int(nf[k]),
                     'sensitive_distance_mpc': float(rd[k])}
    # both metrics at the SAME threshold, for k background events above it
    desc = noise[::-1]
    if use_chirp_distance:
        w = massc[found[0].astype(int)] ** 2.5
    else:
        w = np.ones(len(found[0]))
    out['matched'] = {}
    for k in (0, 1, 9, 10, 99, 100):
        sel = found[1] > desc[k]
        v = prefactor * w[sel].sum() if use_chirp_distance else vtot / len(dist) * sel.sum()
        out['matched'][str(k)] = {'threshold_stat': float(desc[k]), 'detections': int(sel.sum()),
                                  'sensitive_distance_mpc': float((3 * v / (4 * np.pi)) ** (1 / 3))}
    if removal_log:
        br = [r['branch'] for r in removal_log]
        out['event_removal'] = {'listed': len(br),
                                'counts': {b: br.count(b) for b in sorted(set(br))},
                                'detail': removal_log}
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--fg-data', required=True)
    p.add_argument('--inj', required=True)
    p.add_argument('--fg-events', required=True)
    p.add_argument('--bg-events', required=True)
    p.add_argument('--events-csv', help="AUTh Shifted_Event_Times CSV; both columns are used")
    p.add_argument('--out')
    a = p.parse_args()
    times = []
    if a.events_csv:
        import csv
        with open(a.events_csv) as f:
            for row in csv.DictReader(f):
                times += [float(row['time_before_shift']), float(row['time_after_shift'])]
    r = score(a.fg_data, a.inj, a.fg_events, a.bg_events, times)
    s = json.dumps(r, indent=1)
    if a.out:
        open(a.out, 'w').write(s)
    print(s if not a.events_csv else json.dumps({k: v for k, v in r.items() if k != 'event_removal'}, indent=1)
          + '\nevent removal: ' + json.dumps(r.get('event_removal', {}).get('counts')))
