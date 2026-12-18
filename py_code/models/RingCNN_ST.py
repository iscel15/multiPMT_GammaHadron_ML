"""Reference-aware spatio-temporal CNN for seven-PMT muon tagging.

Input traces contain nonnegative photoelectron counts per time bin.
The peripheral PMTs are ordered relative to the reference PMT; the
central PMT is processed separately. No spatial interpolation is used.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


# ============================================================
# 1. Detector geometry and temporal sampling
# ============================================================

PMT_COLUMNS = (
    "ch_ref", "ch_60", "ch_120", "ch_180", "ch_240", "ch_300", "ch_0"
)
SUPPORTED_ADC = (1000, 250, 125)


def expected_bins(adc_mhz=250, window_ns=500):
    """Return the number of bins, including a final partial bin."""
    if adc_mhz not in SUPPORTED_ADC:
        raise ValueError(f"Unsupported ADC frequency: {adc_mhz}")
    if not isinstance(window_ns, (int, np.integer)) or window_ns <= 0:
        raise ValueError("window_ns must be a positive integer.")
    dt = 1000 // adc_mhz
    return (window_ns + dt - 1) // dt


def _validate_traces(q):
    """Validate a batch of traces with shape (N, 7, T)."""
    q = np.asarray(q, dtype=np.float32)
    if q.ndim != 3 or q.shape[1] != 7 or min(q.shape) == 0:
        raise ValueError(f"Expected nonempty (N, 7, T); received {q.shape}.")
    if not np.isfinite(q).all() or np.any(q < 0):
        raise ValueError("Traces must contain finite, nonnegative counts.")
    return q


def traces_from_dataframe(df, *, adc_mhz=250, window_ns=500, sampled):
    """Extract traces in canonical PMT order without changing station order.

    sampled=True: traces have already been binned at adc_mhz.
    sampled=False: traces are 1 ns PE histograms to be rebinned by summation.
    Missing, ragged or inconsistent traces are rejected rather than padded.
    """
    n_bins = expected_bins(adc_mhz, window_ns)
    if not isinstance(sampled, (bool, np.bool_)):
        raise TypeError("sampled must be explicitly True or False.")
    missing = [name for name in PMT_COLUMNS if name not in df.columns]
    if missing:
        raise ValueError(f"Missing PMT columns: {missing}")
    if df.empty or not df.columns.is_unique:
        raise ValueError("Expected a nonempty frame with unique columns.")
    input_bins = n_bins if sampled else window_ns
    channels = []
    for name in PMT_COLUMNS:
        try:
            values = np.stack(df[name].to_numpy()).astype(np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid or ragged traces in {name}.") from exc
        if values.shape != (len(df), input_bins):
            raise ValueError(
                f"{name}: expected {(len(df), input_bins)}, got {values.shape}."
            )
        channels.append(values)
    q = _validate_traces(np.stack(channels, axis=1))
    if not sampled:
        # Sum consecutive 1 ns bins; retain the last partial ADC bin.
        dt = 1000 // adc_mhz
        q = np.add.reduceat(q, np.arange(0, window_ns, dt), axis=-1)
    return _validate_traces(q)



# ============================================================
# 2. Two-channel input representation
# ============================================================


def fit_trace_scale(q_train):
    """Fit the logarithmic intensity scale on training traces only."""
    q = _validate_traces(q_train)
    scale = float(np.log1p(q.max()))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Training traces must contain nonzero signal.")
    return scale


def make_inputs(q, *, scale):
    """Return peripheral (N, 2, 6, T) and central (N, 2, T) tensors.

    Channel 0: log(1 + q) / training scale, without clipping.
    Channel 1: q / total station charge, across all seven PMTs.
    """
    q = _validate_traces(q)
    scale = float(scale)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("The fitted scale must be finite and positive.")
    charge = q.sum(axis=(1, 2), keepdims=True, dtype=np.float64)
    if np.any(charge <= 0):
        raise ValueError("Zero-charge stations cannot be normalized.")
    absolute = np.log1p(q) / scale
    relative = (q / charge).astype(np.float32)
    x = np.stack((absolute, relative), axis=1).astype(np.float32, copy=False)
    return (torch.from_numpy(np.ascontiguousarray(x[:, :, :6, :])),
            torch.from_numpy(np.ascontiguousarray(x[:, :, 6, :])))


# ============================================================
# 3. Circular angular convolution
# ============================================================


class CircularConv2d(nn.Module):
    """Preserve angular periodicity and use zero padding in time."""

    def __init__(self, in_channels, out_channels, kernel_size, *, dilation_t=1):
        super().__init__()
        k_a, k_t = kernel_size
        if min(k_a, k_t, dilation_t) < 1 or k_a % 2 == 0 or k_t % 2 == 0:
            raise ValueError("Kernel sizes must be positive and odd.")
        if k_a > 7:
            raise ValueError("Angular kernel is too large for the six-PMT ring.")
        self.pad_a = k_a // 2
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=(k_a, k_t),
            stride=1, dilation=(1, dilation_t),
            padding=(0, dilation_t * (k_t // 2)), bias=True,
        )

    def forward(self, x):
        # F.pad order: (time_left, time_right, angle_top, angle_bottom).
        x = F.pad(x, (0, 0, self.pad_a, self.pad_a), mode="circular")
        return self.conv(x)


# ============================================================
# 4. Reference-aware RingCNN-ST-B
# ============================================================


class RingCNNST(nn.Module):
    """Spatio-temporal encoder and binary station classifier.

    The 128-dimensional embedding comprises global mean/max pooling
    and reference-specific mean/max pooling. Forward returns logits.
    """

    embedding_dim = 128

    def __init__(self, dropout=0.2):
        super().__init__()
        self.ring_conv = CircularConv2d(2, 16, (3, 7))
        self.center_conv = nn.Conv1d(2, 8, kernel_size=7, padding=3)
        self.fusion_conv1 = CircularConv2d(24, 32, (3, 5), dilation_t=2)
        self.fusion_conv2 = CircularConv2d(32, 32, (3, 5), dilation_t=4)
        self.activation = nn.GELU()
        self.head = nn.Sequential(
            nn.Linear(self.embedding_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def feature_map(self, ring, center):
        """Return the equivariant feature map with shape (N, 32, 6, T)."""
        if ring.ndim != 4 or tuple(ring.shape[1:3]) != (2, 6):
            raise ValueError("Ring input must have shape (N, 2, 6, T).")
        if center.shape != (ring.shape[0], 2, ring.shape[-1]):
            raise ValueError("Center input must have shape (N, 2, T).")
        if ring.shape[0] == 0 or ring.shape[-1] == 0:
            raise ValueError("Batch and time dimensions must be nonempty.")
        h = self.activation(self.ring_conv(ring))
        c = self.activation(self.center_conv(center))
        # The central representation is shared across all angular positions.
        c = c.unsqueeze(2).expand(-1, -1, 6, -1)
        h = torch.cat((h, c), dim=1)
        h = self.activation(self.fusion_conv1(h))
        return self.activation(self.fusion_conv2(h))

    def encode(self, ring, center):
        """Extract the embedding before the classification head."""
        h = self.feature_map(ring, center)
        ref = h[:, :, 0, :]
        return torch.cat((
            h.mean(dim=(2, 3)), h.amax(dim=(2, 3)),
            ref.mean(dim=-1), ref.amax(dim=-1),
        ), dim=1)

    def forward(self, ring, center):
        """Return one logit per station for BCEWithLogitsLoss."""
        return self.head(self.encode(ring, center)).squeeze(-1)

    def predict_scores(self, ring, center):
        """Return sigmoid scores; evaluation mode is required."""
        if self.training:
            raise RuntimeError("Call model.eval() before inference.")
        with torch.no_grad():
            return torch.sigmoid(self(ring, center))
