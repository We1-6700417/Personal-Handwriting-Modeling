"""Fold-specific FPCA, trajectory replay and page-block stability for EXP15."""
import json

import numpy as np
import pandas as pd

from . import functional_math as fm
from .functional_data import GRIDS
from .io import save


def rng(*parts):
    return np.random.default_rng(np.random.SeedSequence([59, 15, *parts]))


def solve(k, g, closed, train, random, audit=True, reference=None):
    """No observed values outside train influence fitting, including loop phases.

    A fold chooses one loop reference at 128 points and passes the same segment
    to every grid. This prevents a grid-dependent sign or phase convention.
    """
    alignment = {}
    selected = None
    if closed:
        t = np.flatnonzero(train)
        if reference is None:
            rep, members, losses = fm.medoid(k[t], g.page_id.values[t], random)
            selected = t[rep]
            member_ids = t[members]
            selection_losses = losses
        else:
            matches = np.flatnonzero(g.segment_id.values == reference)
            if len(matches) != 1 or not train[matches[0]]:
                raise ValueError("reference outside training fold")
            selected = matches[0]
            member_ids = np.flatnonzero(train)
            selection_losses = None
        reference_id = g.segment_id.iloc[selected]
        distance, reverse, shift, ties = fm.align(k[selected], k, True)
        usable = ties == 1
        transformed = np.where(reverse[:, None], fm.reversed_k(k, True), k)
        index = (np.arange(k.shape[1]) - shift[:, None]) % k.shape[1]
        transformed = np.take_along_axis(transformed, index, axis=1)
        alignment = dict(reference=reference_id,
                         members=g.segment_id.iloc[member_ids].tolist(),
                         losses=(selection_losses if selection_losses is not None
                                 else distance[member_ids]).tolist())
    else:
        reverse = g.reverse_chord.values == 1
        shift = np.zeros(len(g), dtype=int)
        usable = g.reverse_chord.values != -1
        ties = np.where(usable, 1, 2)
        distance = np.full(len(g), np.nan)
        transformed = np.where(reverse[:, None], fm.reversed_k(k), k)
    fit_rows = train & usable
    model = None
    if fit_rows.any():
        training = g.loc[fit_rows]
        p = fm.balanced(training.page_id, training.sample_id)
        model = fm.fit(transformed[fit_rows], p, closed, audit=audit)
        if closed:
            model["reference"] = k[selected]
    return model, transformed, usable, reverse, shift, ties, distance, alignment

def losses(actual, predicted, w, closed, theta=None, truth=None, native=None):
    """Original-K drift, direct errors, and increments relative to K integration."""
    delta = predicted - actual
    out = dict(rmse=np.sqrt((delta*delta) @ w), turn_bias=delta @ w)
    if truth is not None:
        y = fm.replay(predicted, theta, closed)
        def norm(error):
            return np.sqrt(np.mean(abs(error[:, :-1] if closed else error)**2, axis=1))
        out.update(position_rmse=norm(y-truth), endpoint=abs(y[:, -1]-truth[:, -1]),
                   displacement_rmse=norm(y-native), endpoint_increment=abs(y[:, -1]-native[:, -1]),
                   original_position_rmse=norm(native-truth),
                   original_endpoint=abs(native[:, -1]-truth[:, -1]),
                   closure_gap=abs(y[:, -1]) if closed else np.full(len(y), np.nan))
    return out


def held_replay(g, mask, data, model, k, reverse, shift, closed, n, fold):
    """Use the same initial condition for the mean, learned and fixed bases."""
    h = g.loc[mask].reset_index(drop=True)
    key = f"{fold}/{'closed' if closed else 'open'}_{n}"
    cols = ["sample_id", "segment_id", "method", "scale", "label", "page_id", "length", "closed"]
    ids = h[cols].assign(fold=fold, basis_id=key, n_grid=n, reverse=reverse[mask].astype(int),
                         shift=shift[mask].astype(int))
    w, mu = model["weights"], model["mean"]
    x = k[mask]
    phi = model["phi"]
    baseline = fm.comparison_basis(n, closed)
    theta = truth = native = None
    if n == 128:
        xy = data["xy"][h.index_global]
        tangent = data["tangent"][h.index_global]
        labels = zip(reverse[mask], shift[mask])
        aligned = [(fm.transform(r, rev, off, closed), fm.transform(t, rev, off, closed, True)[0])
                   for r, t, (rev, off) in zip(xy, tangent, labels)]
        y = np.stack([p for p, t in aligned])
        truth = (y-y[:, :1])/h.length.values[:, None]
        if closed:
            truth = np.column_stack([truth, truth[:, 0]])
        theta = np.angle([t for p, t in aligned])
        native = fm.replay(x, theta, closed)
    def measure(f):
        return losses(x, f, w, closed, theta, truth, native)
    mean_loss = measure(mu)
    pred_scores = (x-mu) @ (phi*w).T
    fixed_scores = (x-mu) @ (baseline*w).T
    ranks = [(str(i), i) for i in (1, 2, 4, 8, 16) if i <= model["rank"]]
    if model["r95"]:
        ranks.append(("r95", model["r95"]))
    recon = []
    if not ranks:
        row = ids.assign(rank_rule="mean", rank=0, **mean_loss)
        for k0 in ("rmse", "turn_bias", "position_rmse", "endpoint", "closure_gap"):
            if k0 in mean_loss:
                row["mean_"+k0] = mean_loss[k0]
                row["fixed_"+k0] = mean_loss[k0]
        row["gain_mean"] = 0.
        row["gain_fixed"] = 0.
        recon.append(row)
    for name, r in ranks:
        pred = mu + pred_scores[:, :r] @ phi[:r]
        comp = mu + fixed_scores[:, :r] @ baseline[:r]
        err = measure(pred)
        comparison = measure(comp)
        row = ids.assign(rank_rule=name, rank=r, **err)
        for k0 in ("rmse", "turn_bias", "position_rmse", "endpoint", "closure_gap"):
            if k0 in err:
                row["mean_"+k0] = mean_loss[k0]
                row["fixed_"+k0] = comparison[k0]
        row["gain_mean"] = row.mean_rmse - row.rmse
        row["gain_fixed"] = row.fixed_rmse - row.rmse
        recon.append(row)
    # Scores beyond the compared ranks are recoverable from basis.npz and the page arrays.
    keep = min(model["rank"], max(16, model["r95"]))
    return recon, ids.assign(n_scores=keep, scores=[json.dumps(v.tolist()) for v in pred_scores[:, :keep]])


def fold_data(f, data, fold, target):
    """The whole training basis is saved separately and never scored as validation."""
    train = f.page_id.values != fold
    if set(f.sample_id[train]) & set(f.sample_id[~train]):
        raise ValueError("page leakage")
    settings = dict(fold=fold, train_pages=sorted(set(f.page_id[train])),
                    orientation="right half-plane, vertical up; loops training medoid",
                    levels={}, weighting="page/sample/segment")
    seed = 0 if fold == "full_train" else int(fold[-3:])
    arrays, alignment, scores, recon = {}, [], [], []
    for closed in (False, True):
        g = f[f.closed == int(closed)].reset_index(drop=True)
        tr = g.page_id.values != fold
        if not tr.any():
            continue
        reference = None
        if closed:
            k128 = data["K128"][g.index_global]
            rep, members, losses = fm.medoid(k128[tr], g.page_id.values[tr], rng(seed, 128))
            selected = np.flatnonzero(tr)[rep]
            reference = g.segment_id.iloc[selected]
            settings["closed_reference"] = dict(reference=reference,
                members=g.segment_id.iloc[np.flatnonzero(tr)[members]].tolist(),
                losses=losses.tolist(), grid=128)
        for n in GRIDS:
            prefix = f"{'closed' if closed else 'open'}_{n}"
            k = data[f"K{n}"][g.index_global]
            model, x, ok, rev, off, ties, d, align = solve(k, g, closed, tr, rng(seed, n), reference=reference)
            alignment.append(g[["segment_id", "sample_id", "method", "scale", "closed"]].assign(
                fold=fold, n_grid=n, training=tr.astype(int), reverse=rev.astype(int), shift=off,
                ties=ties, usable=ok.astype(int), min_L2=d))
            level = dict(alignment=align, n_train=int((tr & ok).sum()),
                         ties=int((tr & ~ok).sum()))
            settings["levels"][prefix] = level
            if model is None:
                level.update(reason="no oriented training support")
                continue
            for name, value in model.items():
                if isinstance(value, np.ndarray):
                    arrays[prefix+"_"+name] = value
                else:
                    level[name] = value
            arrays[prefix+"_training_ids"] = g.segment_id[tr & ok].values.astype(str)
            if np.any(ok & ~tr):
                rows, projection = held_replay(g, ok & ~tr, data, model, x, rev, off, closed, n, fold)
                recon.extend(rows)
                scores.append(projection)
    np.savez(target / "basis.npz", **arrays)
    save(target / "settings.json", settings)
    for table, blocks in (("alignment", alignment), ("scores", scores), ("reconstruction", recon)):
        if blocks:
            pd.concat(blocks, ignore_index=True).to_csv(target / (table+".csv"), index=False)


def stability(f, data, full, start, stop, target):
    """Refit on whole pages with replacement. Re-align loop frames before comparison."""
    pages = sorted(set(f.page_id))
    lookup = [np.flatnonzero(f.page_id.values == p) for p in pages]
    rows, draws = [], []
    shown = {"open": [], "closed": []}
    for b in range(start, stop):
        idx = rng(100, b).integers(len(pages), size=len(pages))
        draws.append([pages[i] for i in idx])
        h = f.iloc[np.concatenate([lookup[i] for i in idx])].copy()
        # Repeated pages enter as distinct draws with equal total mass.
        h["page_id"] = np.repeat(np.arange(len(idx)), [len(lookup[i]) for i in idx])
        for closed in (False, True):
            prefix = "closed_128_" if closed else "open_128_"
            if prefix+"phi" not in full:
                continue
            reference = {name[len(prefix):]: v for name, v in full.items() if name.startswith(prefix)}
            g = h[h.closed == int(closed)].reset_index(drop=True)
            if not len(g):
                continue
            k = data["K128"][g.index_global]
            fit = solve(k, g, closed, np.ones(len(g), bool), rng(101, b), audit=False)
            model = fit[0]
            if model is None or not model["rank"]:
                continue
            if closed:
                _, rev, shift, ties = fm.align(reference["reference"], [model["reference"]], True)
                if ties[0] > 1:
                    continue
                if rev[0]:
                    model["phi"] = fm.reversed_k(model["phi"], True)
                model["phi"] = np.roll(model["phi"], shift[0], axis=1)
            block = list(fm.compare_modes(reference, model))
            for row in block:
                rows.append(dict(replicate=b, closed=int(closed), **row))
            # Sign-matched copies of the first axes for the instability figure only.
            dot = (reference["phi"] * reference["weights"]) @ model["phi"].T
            for row in block[:4]:
                if row["matched_axis"] is None or not np.isfinite(row["abs_dot"]):
                    continue
                i, j = row["axis"] - 1, row["matched_axis"] - 1
                shown["closed" if closed else "open"].append(
                    (b, i, np.sign(dot[i, j]) * model["phi"][j]))
    save(target / "draws.json", draws)
    if rows:
        pd.DataFrame(rows).to_csv(target / "stability.csv", index=False)
    modes = {}
    for kind, items in shown.items():
        if items:
            modes[kind + "_replicate"] = np.asarray([b for b, _, _ in items], int)
            modes[kind + "_axis"] = np.asarray([i for _, i, _ in items], int)
            modes[kind + "_phi"] = np.stack([v for _, _, v in items])
    np.savez(target / "modes.npz", **modes)
