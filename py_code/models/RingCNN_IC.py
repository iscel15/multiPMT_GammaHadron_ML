"""Reference-aware circular CNN for the original 38 integrated-charge features.

No time-trace bins, ADC sampling, target labels, or shower IDs are inputs.
Missing times and undefined global observables receive explicit validity masks.
"""
import numpy as np
import torch
from torch import nn

RING_PMTS = ("ref", "60", "120", "180", "240", "300")
PMTS = (*RING_PMTS, "0")
CHARGE_COLUMNS = tuple(f"ch{p}_pe" for p in PMTS)
NORM_COLUMNS = tuple(f"norm_ch{p}_pe" for p in PMTS)
TIME_COLUMNS = tuple(f"t{p}" for p in PMTS)
RELATIVE_COLUMNS = tuple(f"t_ref{p}" for p in PMTS[1:])
GLOBAL_COLUMNS = (
    "T_C", "multiplicity", "total_pe", "a_time_2ch", "a_time_6ch",
    "var", "r_bar", "a_6ch", "a_4ch", "a_2ch", "a_dyn",
)
# Exact feature list of the existing IC tabular models.
FEATURE_COLUMNS = (
    "T_C", "t0", "tref", "t60", "t120", "t180", "t240", "t300",
    "t_ref0", "t_ref60", "t_ref120", "t_ref180", "t_ref240", "t_ref300",
    "multiplicity", "total_pe", "a_time_2ch", "a_time_6ch",
    "ch0_pe", "chref_pe", "ch60_pe", "ch120_pe", "ch180_pe", "ch240_pe", "ch300_pe",
    "norm_ch0_pe", "norm_chref_pe", "norm_ch60_pe", "norm_ch120_pe",
    "norm_ch180_pe", "norm_ch240_pe", "norm_ch300_pe",
    "var", "r_bar", "a_6ch", "a_4ch", "a_2ch", "a_dyn",
)
assert len(FEATURE_COLUMNS) == len(set(FEATURE_COLUMNS)) == 38
assert set(FEATURE_COLUMNS) == set(
    (*CHARGE_COLUMNS, *NORM_COLUMNS, *TIME_COLUMNS, *RELATIVE_COLUMNS, *GLOBAL_COLUMNS)
)

def raw_inputs(frame):
    """Validate the IC feature convention and extract arrays in detector order."""
    missing = set(FEATURE_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing IC features: {sorted(missing)}")
    if frame.empty or not frame.columns.is_unique:
        raise ValueError("Expected a nonempty frame with unique columns.")
    q = frame.loc[:, list(CHARGE_COLUMNS)].to_numpy(dtype=np.float64)
    fractions = frame.loc[:, list(NORM_COLUMNS)].to_numpy(dtype=np.float64)
    t = frame.loc[:, list(TIME_COLUMNS)].to_numpy(dtype=np.float64)
    dt = np.column_stack((np.zeros(len(frame)), frame.loc[:, list(RELATIVE_COLUMNS)].to_numpy(dtype=np.float64)))
    g = frame.loc[:, list(GLOBAL_COLUMNS)].to_numpy(dtype=np.float64)
    total = g[:, 2]
    if not (np.isfinite(q).all() and np.isfinite(total).all()
            and np.isfinite(fractions).all() and np.all(q >= 0) and np.all(total > 0)):
        raise ValueError("Invalid IC charge or normalization.")
    if not np.allclose(q.sum(axis=1), total, rtol=0, atol=1e-6):
        raise ValueError("Integrated PMT charges do not sum to total_pe.")
    if not np.allclose(fractions, q / total[:, None], rtol=1e-6, atol=1e-7):
        raise ValueError("Stored relative charges disagree with integrated PMT charges.")
    if np.isinf(t).any() or np.isinf(dt).any() or np.isinf(g).any():
        raise ValueError("Infinite IC feature values.")
    active = q > 0
    if not active[:, 0].all() or not np.array_equal(np.isfinite(t), active):
        raise ValueError("Reference must be active and time validity must match PMT activation.")
    if not np.array_equal(np.isfinite(dt), active):
        raise ValueError("Invalid relative-time mask.")
    if not np.allclose(dt[active], (t - t[:, :1])[active], rtol=0, atol=1e-5):
        raise ValueError("Stored relative times disagree with t_i - t_ref.")
    for col in (0, 2, 5):
        if not np.isfinite(g[:, col]).all() or np.any(g[:, col] < 0):
            raise ValueError(f"Invalid physical feature {GLOBAL_COLUMNS[col]}.")
    # Logarithm preserves dynamic range for broad charge-derived observables.
    g = g.copy()
    g[:, [2, 5]] = np.log1p(g[:, [2, 5]])
    return np.log1p(q), fractions, t, dt, g

def _scale(values):
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("A feature has no valid training values.")
    scale = float(np.std(finite))
    return scale if scale > 1e-8 else 1.0

def fit_preprocessing(training_frame):
    """Fit common PMT scales and global standardization on training rows only."""
    q, _, t, dt, g = raw_inputs(training_frame)
    q_scale = float(q.max())
    if q_scale <= 0:
        raise ValueError("No positive training charge.")
    return {
        "version": 1,
        "charge_log_scale": q_scale,
        "time_scale": _scale(t),
        "relative_time_scale": _scale(dt),
        "global_mean": [float(np.nanmean(g[:, i])) for i in range(g.shape[1])],
        "global_scale": [_scale(g[:, i]) for i in range(g.shape[1])],
    }

def make_inputs(frame, *, preprocessing):
    """Return ring (N,5,6), center (N,5), global (N,22), all float32."""
    q, f, t, dt, g = raw_inputs(frame)
    if preprocessing["version"] != 1:
        raise ValueError("Unknown IC preprocessing version.")
    mask = np.isfinite(t)
    gmask = np.isfinite(g)
    # Zero fill is applied after scaling; the mask distinguishes it from a real zero.
    t_scaled = np.where(mask, t / preprocessing["time_scale"], 0.)
    dt_scaled = np.where(mask, dt / preprocessing["relative_time_scale"], 0.)
    gs = (g - np.asarray(preprocessing["global_mean"])) / np.asarray(preprocessing["global_scale"])
    gs = np.where(gmask, gs, 0.)
    pmt = np.stack((q / preprocessing["charge_log_scale"], f, t_scaled, dt_scaled, mask), axis=1)
    glob = np.concatenate((gs, gmask), axis=1)
    arrays = (pmt[:, :, :6], pmt[:, :, 6], glob)
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError("Nonfinite normalized IC input.")
    return tuple(torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)) for a in arrays)

class RingCNNIC(nn.Module):
    """Circular angular convolution, center fusion, and global IC features."""
    embedding_dim = 128
    def __init__(self, dropout=.2):
        super().__init__()
        self.ring_conv = nn.Conv1d(5, 16, 3, padding=1, padding_mode="circular")
        self.center_encoder = nn.Sequential(nn.Linear(5, 8), nn.GELU())
        self.fusion_conv1 = nn.Conv1d(24, 32, 3, padding=1, padding_mode="circular")
        self.fusion_conv2 = nn.Conv1d(32, 32, 3, padding=1, padding_mode="circular")
        self.global_encoder = nn.Sequential(nn.Linear(22, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU())
        self.activation = nn.GELU()
        self.head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def encode(self, ring, center, global_features):
        if ring.ndim != 3 or tuple(ring.shape[1:]) != (5, 6):
            raise ValueError("Ring input must have shape (N,5,6).")
        n = ring.shape[0]
        if center.shape != (n, 5) or global_features.shape != (n, 22):
            raise ValueError("Center/global input shape mismatch.")
        h = self.activation(self.ring_conv(ring))
        c = self.center_encoder(center).unsqueeze(-1).expand(-1, -1, 6)
        h = self.activation(self.fusion_conv1(torch.cat((h, c), dim=1)))
        h = self.activation(self.fusion_conv2(h))
        return torch.cat((h.mean(dim=-1), h.amax(dim=-1), h[:, :, 0],
                          self.global_encoder(global_features)), dim=1)

    def forward(self, ring, center, global_features):
        return self.head(self.encode(ring, center, global_features)).squeeze(-1)

    @torch.inference_mode()
    def predict_scores(self, ring, center, global_features):
        if self.training:
            raise RuntimeError("Call model.eval() before inference.")
        return torch.sigmoid(self(ring, center, global_features))
