"""Page-block PCA in a fixed feature basis. Never reads manuscript images."""
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
from .profile_common import write_json
from .profile_repeatability import _write


def model_feature_groups(features):
    """Use named metrics; exclude IDs, duplicated legacy fields, counts and angles."""
    shape = {"area", "aspect", "axis_reliability", "center_cell_emptiness",
             "complexity", "diagonal", "height", "hole_area_fraction", "hull_fill",
             "left_ratio", "normalized_cx", "normalized_cy", "occupancy",
             "outer_perimeter_px", "spectrum_largest_outer_perimeter_share",
             "spectrum_spectral_entropy", "top_ratio", "total_perimeter_px", "width",
             "topology_effective_longest_component_length_share"}
    local = {"curvature_k", "orientation_normalized_direction_entropy",
             "orientation_resultant_2", "orientation_resultant_4", "orientation_resultant_6",
             "orientation_valid_length_px", "width_px"}
    nonlocal_names = [x for x in features if x in shape or x.startswith("legacy_hu")
                      or x.startswith("fourier_relative_rmse_n512_")]
    local_names = [x for x in features if x in local or (
        x.startswith(("bending_", "curvature_", "stroke_")) and
        not any(t in x for t in ("jerk", "count", "sign_changes", "norm_max_error",
                                  "spearman", "raw_length")))]
    combined = nonlocal_names + local_names
    insensitive = {"aspect", "axis_reliability", "center_cell_emptiness", "hull_fill",
                   "left_ratio", "normalized_cx", "normalized_cy", "occupancy", "top_ratio",
                   "orientation_resultant_2", "orientation_resultant_4", "orientation_resultant_6",
                   "orientation_normalized_direction_entropy", "curvature_k"}
    reduced = [x for x in combined if x in insensitive or x.startswith((
        "bending_arc_chord_ratio_", "bending_turn_concentration_",
        "bending_total_absolute_curvature_", "bending_sum_bending_energy_"))]
    return dict(global_shape=nonlocal_names, local=local_names, combined=combined, reduced=reduced)


def align(reference, observed):
    """Columns share the original z-coordinate system. Match the leading pair."""
    k = min(len(reference), len(observed), 2)
    a, b = reference[:k], observed[:k]
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    dots = a @ b.T
    _, order = linear_sum_assignment(-abs(dots))
    matches = dots[np.arange(k), order]
    qa, qb = np.linalg.qr(a.T)[0], np.linalg.qr(b.T)[0]
    cosines = np.linalg.svd(qa.T @ qb, compute_uv=False)
    angles = np.degrees(np.arccos(np.clip(cosines, 0., 1.)))
    return dict(matched_components=(order + 1).tolist(), abs_cosine=abs(matches).tolist(),
                signs=np.where(matches < 0, -1, 1).tolist(),
                subspace_principal_angles_deg=angles.tolist())


def quartiles(cells):
    """Linear quartiles along page copies; missing pages sort last per column."""
    ordered = np.sort(cells, axis=1)
    count = np.isfinite(cells).sum(axis=1)
    if np.any(count == 0):
        raise ValueError("no finite page medians")
    result = []
    for probability in (.25, .5, .75):
        pos = (count - 1) * probability
        low = np.floor(pos).astype(int)
        high = np.ceil(pos).astype(int)
        a = np.take_along_axis(ordered, low[:, None, :], axis=1)[:, 0]
        b = np.take_along_axis(ordered, high[:, None, :], axis=1)[:, 0]
        result.append(a + (b - a) * (pos - low))
    return result


class Cases:
    """Complete cases per group. Cache only within-cell medians for resampling."""
    def __init__(self, rows, names, pages, min_pages=5, min_samples=10):
        self.names, self.pages = names, pages
        self.held_count = 0
        self.min_pages, self.min_samples = min_pages, min_samples
        x = np.asarray([[row.get(f) for f in names] for row in rows], float)
        self.available = np.isfinite(x).all(axis=1)
        self.x = x[self.available]
        self.rows = [row for row, ok in zip(rows, self.available) if ok]
        self.p = np.array([pages.index(row["page_id"]) for row in self.rows], int)
        self.labels, self.l = np.unique([row["label"] for row in self.rows], return_inverse=True)
        self.count = np.zeros((len(self.labels), len(pages)), int)
        np.add.at(self.count, (self.l, self.p), 1)
        self.medians = np.full(self.count.shape + (len(names),), np.nan)
        for label, page in zip(*np.nonzero(self.count)):
            sel = (self.l == label) & (self.p == page)
            self.medians[label, page] = np.median(self.x[sel], axis=0)

    def fit(self, weights, group, clip, global_fit=False):
        active = weights > 0
        eligible = ((self.count[:, active] > 0).sum(axis=1) >= self.min_pages) & (
            self.count @ weights >= self.min_samples)
        if global_fit:
            eligible[:] = True
        idx = np.repeat(np.flatnonzero(eligible[self.l]), weights[self.p[eligible[self.l]]])
        if len(idx) < max(3, len(self.names) + 1):
            raise ValueError(f"insufficient complete rows: {len(idx)} for {len(self.names)} features")
        if global_fit:
            cells = self.x[idx][None, :, :]
        else:
            # Each copy counts for robust centres, but never as a distinct original page.
            cells = np.repeat(self.medians[eligible], weights, axis=1)
        lo, center, hi = quartiles(cells)
        scale = 1.4826 * np.nanmedian(abs(cells - center[:, None, :]), axis=1)
        scale = np.where(scale > 0, scale, (hi - lo) / 1.349)
        keys = np.zeros(len(self.labels), int) if global_fit else np.cumsum(eligible) - 1
        held = np.flatnonzero(eligible[self.l] & ~active[self.p])
        indices = np.r_[idx, held]
        key = keys[self.l[indices]]
        raw = np.divide(self.x[indices] - center[key], scale[key],
                        out=np.zeros((len(indices), len(self.names))), where=scale[key] > 0)
        clipped = np.clip(raw, -clip, clip)
        train = clipped[:len(idx)]
        mean = train.mean(axis=0)
        divisor = np.ones(len(self.names))
        balance = []
        if group in ("combined", "reduced"):
            groups = model_feature_groups(self.names)
            for block in ("global_shape", "local"):
                mask = np.isin(self.names, groups[block])
                if not mask.any():
                    continue
                norm = float(np.sqrt(train[:, mask].var(axis=0, ddof=1).sum()))
                if norm == 0:
                    raise ValueError(f"constant block {block}")
                divisor[mask] = norm
                balance.append(dict(block=block, scale=norm, rule="unit total variance"))
        centered = (clipped - mean) / divisor
        covariance = centered[:len(idx)].T @ centered[:len(idx)] / (len(idx) - 1)
        eig, directions = np.linalg.eigh(covariance)
        eig, components = np.maximum(eig[::-1], 0), directions[:, ::-1].T
        if eig.sum() <= 0:
            raise ValueError("zero PCA variance")
        return dict(group=group, features=self.names, clip=clip, idx=idx, held=held,
                    raw_z=raw, mean=mean, divisor=divisor, balance=balance,
                    covariance=covariance, eigenvalues=eig, ratio=eig / eig.sum(),
                    components=components, effective_components=components / divisor,
                    scores=centered @ components.T, center=center, scale=scale,
                    keys=["__global__"] if global_fit else self.labels[eligible].tolist(),
                    zero=int((scale[key[:len(idx)]] == 0).sum()))

def save(folder, data, m, reference, mode, clipping):
    folder.mkdir(parents=True, exist_ok=False)
    n = len(m["idx"])
    indices = np.r_[m["idx"], m["held"]]
    rows = [data.rows[i] for i in indices]
    m["kept"] = rows[:n]
    params = dict(group=m["group"], standardization=mode, train_samples=n,
                  train_labels=len({row["label"] for row in rows[:n]}),
                  train_pages=sorted({row["page_id"] for row in rows[:n]}),
                  dropped_before_model=int(data.available.size - n - data.held_count),
                  zero_scale_entries=m["zero"], explained_ratio=m["ratio"].tolist(),
                  transform="scores=((clip((x-center)/scale)-mean)/divisor) @ components.T; "
                            "zero scale gives z=0; unknown label or incomplete sample excluded",
                  basis="complete-case training rows within this group; page median then MAD/IQR",
                  alignment=align(reference["effective_components"], m["effective_components"])
                  if reference else None,
                  **{k: m[k] for k in ("clip", "features", "balance", "keys")},
                  **{k: m[k].tolist() for k in ("center", "scale", "mean", "divisor")})
    write_json(folder / "parameters.json", params)
    np.savez_compressed(folder / "covariance.npz", feature_names=m["features"],
                        train_sample_ids=[row["sample_id"] for row in rows[:n]],
                        **{k: m[k] for k in ("covariance", "components", "effective_components",
                                             "eigenvalues", "mean", "divisor")})
    _write(folder / "loadings.csv", [
        dict(feature=f, component=i+1, loading=float(v))
        for i, pc in enumerate(m["effective_components"]) for f, v in zip(data.names, pc)])
    _write(folder / "explained_variance.csv", [
        dict(component=i+1, eigenvalue=v, ratio=m["ratio"][i], cumulative_ratio=c)
        for i, (v, c) in enumerate(zip(m["eigenvalues"], m["ratio"].cumsum()))])

    def scores(values):
        return {f"pc{i+1}": float(v) for i, v in enumerate(values)}

    _write(folder / "scores.csv", [
        dict(split="train_fold" if i < n else "held_page", page_id=row["page_id"],
             sample_id=row["sample_id"], label=row["label"], **scores(m["scores"][i]))
        for i, row in enumerate(rows)])
    _write(folder / "page_scores.csv", [
        dict(page_id=data.pages[page], split="train_fold" if page in data.p[m["idx"]] else "held_page",
             samples=int(sum(data.p[indices] == page)),
             **scores(m["scores"][data.p[indices] == page].mean(axis=0)))
        for page in np.unique(data.p[indices])])
    for i, j in zip(*np.nonzero(abs(m["raw_z"]) > m["clip"])):
        raw = m["raw_z"][i, j]
        clipping.append(dict(fold=folder.name, group=m["group"], sample_id=rows[i]["sample_id"],
                             feature=data.names[j], raw_z=raw, clipped_z=np.clip(raw, -m["clip"], m["clip"])))
    m["scores"] = m["scores"][:n]
    return dict(group=m["group"], fold="full_train" if mode == "global" else folder.name,
                standardization=mode, samples=n, held_samples=len(m["held"]),
                features=len(data.names), pc1=m["ratio"][0],
                pc2=m["ratio"][1] if len(data.names)>1 else None,
                clipped_entries=int((abs(m["raw_z"][:n]) > m["clip"]).sum()),
                zero_scale_entries=m["zero"])


@threadpool_limits.wrap(limits=1)
def run_pca_models(rows, features, destination, config):
    destination = Path(destination)
    pages = sorted({row["page_id"] for row in rows})
    seed = config.get("seed", 59)
    rng = np.random.default_rng(seed)
    stats = config.get("statistics", {})
    clip = stats.get("clip", 5.)
    full, ablation, failures, bootstrap_rows = {}, [], [], []
    clipping, missing, multiplicities = [], [], {}
    groups = model_feature_groups(features)
    write_json(destination / "pca_groups.json", dict(
        groups=groups, excluded=sorted(set(features)-set(groups["combined"])),
        basis="named continuous features, unique legacy Hu only; omit angles, counts, diagnostics, "
              "IDs, redundant bands, conditional directions, jerk and width correlations",
        eligibility="complete cases per group, distinct sampled pages and weighted sample counts",
        resampling="page copies contribute repeated medians and repeated samples",
        alignment="match leading two absolute cosines by assignment in z coordinates; "
                  "report PC indices and signs without reordering variance-ranked scores"))
    for group, names in groups.items():
        data = Cases(rows, names, pages, stats.get("min_pages_primary", 5),
                     stats.get("min_samples_primary", 10))
        for fold in ["full_train", "full_train_global"] + pages:
            weights = np.array([int(page != fold) for page in pages])
            mode = "global" if fold == "full_train_global" else "label"
            try:
                m = data.fit(weights, group, clip, mode == "global")
            except (ValueError, np.linalg.LinAlgError) as error:
                failures.append(dict(sample_id=f"__{group}_{fold}__", stage=fold,
                                     reason=str(error), affects_downstream=group))
                continue
            folder = destination / "models" / group / fold
            data.held_count = sum(row["page_id"] == fold for row in rows)
            ablation.append(save(folder, data, m, full.get(group), mode, clipping))
            if fold == "full_train":
                full[group] = m
            ntest = sum(row["page_id"] == fold for row in rows)
            missing.append(dict(group=group, fold=fold, samples=len(rows)-ntest-len(m["idx"]),
                                held_dropped=ntest-len(m["held"]),
                                reason="missing complete cases or unsupported label"))
        if group not in full:
            continue
        for draw in range(stats.get("pca_bootstrap_runs", 200)):
            weights = np.bincount(rng.choice(len(pages), len(pages)), minlength=len(pages))
            multiplicities[f"{group}_{draw}"] = weights
            row = dict(group=group, draw=draw, valid=0)
            try:
                m = data.fit(weights, group, clip)
                a = align(full[group]["effective_components"], m["effective_components"])
                cs = a["abs_cosine"]
                row.update(valid=1, pc1_abs_cos=cs[0], pc2_abs_cos=cs[1] if len(cs)>1 else None,
                           matched_components=a["matched_components"], signs=a["signs"],
                           subspace_max_angle_deg=max(a["subspace_principal_angles_deg"]))
            except (ValueError, np.linalg.LinAlgError) as error:
                row["reason"] = str(error)
            bootstrap_rows.append(row)
    np.savez_compressed(destination / "arrays/pca_bootstrap.npz", page_names=pages, **multiplicities)
    _write(destination / "tables/pca_bootstrap.csv", bootstrap_rows)
    _write(destination / "tables/ablation.csv", ablation)
    _write(destination / "tables/clipping.csv", clipping,
           ["fold", "group", "sample_id", "feature", "raw_z", "clipped_z"])
    _write(destination / "tables/model_missingness.csv", missing)
    # Exploratory page clustering on full-training scores; no state labels.
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    clusters, composition, page_variance = [], [], []
    for group, model in full.items():
        score_rows = model["scores"]
        page_scores = []
        for page in pages:
            selected = [index for index, row in enumerate(model["kept"]) if row["page_id"] == page]
            if selected:
                page_scores.append((page, score_rows[selected].mean(axis=0), selected))
        matrix = np.asarray([item[1] for item in page_scores])
        for pc in range(min(5, matrix.shape[1])):
            values = matrix[:, pc]
            within = sum(float(((score_rows[item[2], pc] - values[index]) ** 2).sum())
                         for index, item in enumerate(page_scores))
            total = float(((score_rows[:, pc] - score_rows[:, pc].mean()) ** 2).sum())
            page_variance.append({"group": group, "component": pc + 1,
                                  "page_explained_fraction": 1 - within / total if total > 0 else 0.0})
        for count in (2, 3, 4):
            if len(matrix) <= count:
                continue
            labels = KMeans(n_clusters=count, n_init=20, random_state=seed).fit_predict(matrix)
            if len(np.unique(labels)) < 2:
                continue
            silhouette = float(silhouette_score(matrix, labels))
            for index, (page, _, _) in enumerate(page_scores):
                clusters.append({"group": group, "page_id": page, "k": count,
                                 "cluster": int(labels[index]), "silhouette": silhouette})
                selected = [row for row in model["kept"] if row["page_id"] == page]
                for label, number in Counter(row["label"] for row in selected).items():
                    composition.append({"group": group, "k": count, "cluster": int(labels[index]),
                                        "page_id": page, "label": label, "samples": number})
    _write(destination / "tables/page_clusters.csv", clusters)
    _write(destination / "tables/page_cluster_composition.csv", composition)
    _write(destination / "tables/page_explained_variance.csv", page_variance)
    return full, ablation, failures, bootstrap_rows
