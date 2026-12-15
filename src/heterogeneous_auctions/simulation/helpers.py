import numpy as np


def triweight_kernel(u: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=float)
    return (35.0 / 32.0) * (1.0 - u**2) ** 3 * (np.abs(u) <= 1)


def uniform_kernel(u: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=float)
    return 0.5 * (np.abs(u) <= 1)


def normal_kernel(u: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=float)
    return np.exp(-0.5 * u**2) / np.sqrt(2.0 * np.pi)


def get_kernel_spec(kernel_name: str):
    kernel_key = kernel_name.strip().lower()
    kernel_map = {
        "triweight": (triweight_kernel, 1.0),
        "uniform": (uniform_kernel, 1.0),
        "normal": (normal_kernel, 5.0),
        "gaussian": (normal_kernel, 5.0),
    }
    try:
        func, support_radius = kernel_map[kernel_key]
    except KeyError as exc:
        raise ValueError(f"Unknown kernel: {kernel_name}") from exc
    return {
        "name": kernel_key,
        "func": func,
        "support_radius": float(support_radius),
    }


def get_kernel(kernel_name: str):
    return get_kernel_spec(kernel_name)["func"]


def bandwidth_rule_of_thumb(x: np.ndarray, robust: bool = False) -> float:
    x = np.asarray(x, dtype=float)
    n = x.size
    if n <= 1:
        return float(0.0)
    sigma_hat = x.std(ddof=1)
    if robust:
        iqr_scale = float(np.subtract(*np.quantile(x, [0.75, 0.25])) / 1.349)
        if iqr_scale > 0:
            sigma_hat = min(sigma_hat, iqr_scale)
    return float(1.06 * sigma_hat * (n ** (-1.0 / 5.0)))


def empirical_cdf(b_eval: np.ndarray, bids: np.ndarray) -> np.ndarray:
    bids = np.asarray(bids, dtype=float)
    b_eval = np.atleast_1d(b_eval).astype(float)
    n_total = bids.size
    if n_total == 0:
        return np.zeros_like(b_eval, dtype=float)
    bids_sorted = np.sort(bids, axis=None)
    counts = np.searchsorted(bids_sorted, b_eval, side="right")
    return counts / n_total


def empirical_pdf_k(
    b_eval: np.ndarray,
    bids: np.ndarray,
    h: float,
    kernel_func=triweight_kernel,
) -> np.ndarray:
    bids = np.asarray(bids, dtype=float)
    b_eval = np.atleast_1d(b_eval).astype(float)
    n_total = bids.size
    if n_total == 0 or h == 0:
        return np.zeros(b_eval.shape, dtype=float)
    finite_mask = np.isfinite(bids)
    if not np.all(finite_mask):
        bids = bids[finite_mask]
    if bids.size == 0:
        return np.zeros(b_eval.shape, dtype=float)
    max_elements = 5_000_000
    n_bids = bids.size
    block = max(1, int(max_elements / max(n_bids, 1)))
    dens = np.zeros(b_eval.shape, dtype=float)
    for start in range(0, b_eval.size, block):
        end = min(start + block, b_eval.size)
        u = (b_eval[start:end, None] - bids[None, :]) / h
        k_vals = kernel_func(u)
        dens[start:end] = k_vals.sum(axis=1) / (n_total * h)
    return dens


def inversion_homogeneous(b, I, G_over_g, winner_only: bool = False):
    coeff = I / (I - 1.0) if winner_only else 1.0 / (I - 1.0)
    return b + coeff * G_over_g


def trim_by_bandwidth(bids: np.ndarray, values: np.ndarray, h: float, rho: int):
    bids = np.asarray(bids, dtype=float).flatten()
    values = np.asarray(values)
    if bids.size == 0:
        return values[:0], np.zeros(bids.shape, dtype=bool)
    if h <= 0:
        mask = np.ones(bids.shape, dtype=bool)
    else:
        min_b, max_b = bids.min(), bids.max()
        pad = float(rho) * h / 2.0
        mask = (bids >= min_b + pad) & (bids <= max_b - pad)
    return values[mask], mask


def trim_bounds(b_min: float, b_max: float, h: float, rho: int):
    if h <= 0:
        return float(b_min), float(b_max)
    pad = trim_padding(h, rho)
    return float(b_min + pad), float(b_max - pad)


def trim_padding(h: float, rho: int) -> float:
    h_val = float(h)
    if not np.isfinite(h_val):
        return np.nan
    return float(rho) * h_val / 2.0


def padded_trim_pseudo_bounds(
    low_raw: float,
    high_raw: float,
    h_value: float,
    rho: int,
) -> tuple[float, float]:
    pad = trim_padding(h_value, rho)
    low_val = float(low_raw)
    high_val = float(high_raw)
    if not np.isfinite(low_val) or not np.isfinite(high_val) or not np.isfinite(pad):
        return np.nan, np.nan
    return float(low_val + pad), float(high_val - pad)


def apply_tail_trimming(
    bids: np.ndarray,
    values: np.ndarray,
    low: float,
    high: float,
):
    bids = np.asarray(bids, dtype=float)
    values = np.asarray(values).copy()
    low_mask = bids < low
    high_mask = bids > high
    values[low_mask] = -np.inf
    values[high_mask] = np.inf
    return values, low_mask, high_mask


def weighted_ecdf(
    x_eval: np.ndarray,
    x_sample: np.ndarray,
    weights: np.ndarray,
    weight_total: float = None,
) -> np.ndarray:
    x_eval = np.atleast_1d(np.asarray(x_eval, dtype=float))
    x = np.asarray(x_sample, dtype=float).reshape(-1)
    w = np.asarray(weights, dtype=float).reshape(-1)
    if x.size == 0:
        return np.zeros_like(x_eval, dtype=float)
    if x.shape != w.shape:
        raise ValueError("weights must match x_sample shape")
    if weight_total is None:
        weight_total = float(w.sum())
    if weight_total <= 0:
        return np.zeros_like(x_eval, dtype=float)
    order = np.argsort(x)
    xs = x[order]
    ws = w[order]
    cws = np.cumsum(ws)
    idx = np.searchsorted(xs, x_eval, side="right") - 1
    out = np.zeros_like(x_eval, dtype=float)
    ok = idx >= 0
    out[ok] = cws[idx[ok]] / weight_total
    return np.clip(out, 0.0, 1.0)


def weighted_kde(
    x_eval: np.ndarray,
    x_nodes: np.ndarray,
    weights: np.ndarray,
    h: float,
    kernel_func=triweight_kernel,
    weight_total: float = None,
) -> np.ndarray:
    x_eval = np.atleast_1d(np.asarray(x_eval, dtype=float))
    x_nodes = np.asarray(x_nodes, dtype=float).reshape(-1)
    w = np.asarray(weights, dtype=float).reshape(-1)
    if x_nodes.size == 0 or h <= 0:
        return np.zeros_like(x_eval, dtype=float)
    if x_nodes.shape != w.shape:
        raise ValueError("weights must match x_nodes shape")
    if weight_total is None:
        weight_total = float(w.sum())
    if weight_total <= 0:
        return np.zeros_like(x_eval, dtype=float)
    if kernel_func in (triweight_kernel, uniform_kernel) and np.isfinite(x_nodes).all():
        # Compact kernels vanish outside [x-h, x+h]. Evaluate the same weighted
        # sum only there, avoiding grid-by-sample arrays at large sample sizes.
        order = np.argsort(x_nodes)
        nodes, masses = x_nodes[order], w[order]
        left = np.searchsorted(nodes, np.nextafter(x_eval - h, -np.inf), side="left")
        right = np.searchsorted(nodes, np.nextafter(x_eval + h, np.inf), side="right")
        dens = np.empty_like(x_eval)
        for j, (lo, hi) in enumerate(zip(left, right)):
            u = (x_eval[j] - nodes[lo:hi]) / h
            dens[j] = np.sum(kernel_func(u) * masses[lo:hi]) / (weight_total * h)
        return dens
    # Exact evaluation in blocks keeps large empirical cells within memory.
    dens = np.empty_like(x_eval)
    for start in range(0, x_eval.size, 128):
        u = (x_eval[start:start + 128, None] - x_nodes[None, :]) / h
        dens[start:start + 128] = (kernel_func(u) * w[None, :]).sum(axis=1) / (weight_total * h)
    return dens
