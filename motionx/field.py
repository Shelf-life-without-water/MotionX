from __future__ import annotations
from dataclasses import dataclass
from typing import Union
import torch
from torch import Tensor, nn
import torch.nn.functional as F

def inverse_softplus(x: Tensor) -> Tensor:
    return x + torch.log(-torch.expm1(-x))

def _integration_dtype(x: Tensor) -> torch.dtype:
    return torch.float64 if x.dtype == torch.float64 else torch.float32

@dataclass
class FieldRepresentation:
    mean: Tensor
    durations: Tensor
    mass: Tensor
    weights: Tensor

    def __post_init__(self) -> None:
        if self.mean.ndim != 4 or self.mean.shape[1] != 3:
            raise ValueError('mean must have shape [B,3,H,W]')
        b, _, h, w = self.mean.shape
        if self.durations.ndim != 4 or self.durations.shape[0] != b:
            raise ValueError('durations must have shape [B,K,H,W]')
        k = self.durations.shape[1]
        if self.durations.shape[-2:] != (h, w):
            raise ValueError('duration spatial dimensions do not match mean')
        if self.mass.shape != (b, 3, k, h, w):
            raise ValueError('mass must have shape [B,3,K,H,W]')
        if self.weights.shape != (b, 3, k, 4, h, w):
            raise ValueError('weights must have shape [B,3,K,4,H,W]')
        dtype = _integration_dtype(self.mean)
        self.mean = self.mean.to(dtype)
        self.durations = self.durations.to(dtype)
        self.mass = self.mass.to(dtype)
        self.weights = self.weights.to(dtype)

    @property
    def boundaries(self) -> Tensor:
        inner = torch.cumsum(self.durations, dim=1)[:, :-1]
        shape = self.durations[:, :1]
        return torch.cat([torch.zeros_like(shape), inner, torch.ones_like(shape)], dim=1)

    def _times(self, times: Union[Tensor, float]) -> Tensor:
        t = torch.as_tensor(times, dtype=self.mean.dtype, device=self.mean.device)
        b = self.mean.shape[0]
        if t.ndim == 0:
            t = t.reshape(1, 1).expand(b, 1)
        elif t.ndim == 1:
            if t.numel() != b:
                raise ValueError('1-D times mean [B]; use times[None,:] for a shared query grid')
            t = t[:, None]
        elif t.ndim == 2 and t.shape[0] == 1:
            t = t.expand(b, -1)
        elif t.ndim != 2 or t.shape[0] != b:
            raise ValueError('times must be scalar, [B], [B,Q], or [1,Q]')
        if t.shape[1] == 0:
            raise ValueError('query grid must not be empty')
        if not bool(torch.isfinite(t).all()) or bool(((t < 0) | (t > 1)).any()):
            raise ValueError('timestamps must be finite and lie in [0,1]')
        return t

    def sharp(self, times: Union[Tensor, float]) -> Tensor:
        t = self._times(times)
        b, _, h, w = self.mean.shape
        k = self.durations.shape[1]
        edges = self.boundaries
        starts, ends = (edges[:, :-1], edges[:, 1:])
        widths = ends - starts
        outputs = []
        for q in range(t.shape[1]):
            tq = t[:, q, None, None, None]
            index = (tq >= ends).sum(dim=1, keepdim=True).clamp_max(k - 1)
            start = starts.gather(1, index)
            width = widths.gather(1, index)
            u = ((tq - start) / width).clamp(0, 1)
            index_c = index[:, None].expand(b, 3, 1, h, w)
            m = self.mass.gather(2, index_c).squeeze(2)
            index_w = index[:, None, :, None].expand(b, 3, 1, 4, h, w)
            coeff = self.weights.gather(2, index_w).squeeze(2)
            v = 1 - u
            density = coeff[:, :, 0] * (4 * v.pow(3)) + coeff[:, :, 1] * (12 * u * v.square()) + coeff[:, :, 2] * (12 * u.square() * v) + coeff[:, :, 3] * (4 * u.pow(3))
            outputs.append(self.mean * m * density / width)
        return torch.stack(outputs, dim=1)

    def cumulative(self, times: Union[Tensor, float]) -> Tensor:
        t = self._times(times)
        edges = self.boundaries
        starts, widths = (edges[:, :-1], edges[:, 1:] - edges[:, :-1])
        outputs = []
        for q in range(t.shape[1]):
            u = ((t[:, q, None, None, None] - starts) / widths).clamp(0, 1)
            v = 1 - u
            c0 = u * (1 + v + v.square() + v.pow(3))
            c1 = u.square() * (1 + 2 * v + 3 * v.square())
            c2 = u.pow(3) * (1 + 3 * v)
            c3 = u.pow(4)
            fraction = self.weights[:, :, :, 0] * c0[:, None] + self.weights[:, :, :, 1] * c1[:, None] + self.weights[:, :, :, 2] * c2[:, None] + self.weights[:, :, :, 3] * c3[:, None]
            value = self.mean * (self.mass * fraction).sum(dim=2)
            tq = t[:, q, None, None, None]
            value = torch.where(tq == 0, torch.zeros_like(value), value)
            value = torch.where(tq == 1, self.mean, value)
            outputs.append(value)
        return torch.stack(outputs, dim=1)

    def interval(self, start: Union[Tensor, float], end: Union[Tensor, float]) -> Tensor:
        s, t = (self._times(start), self._times(end))
        s, t = torch.broadcast_tensors(s, t)
        if bool((t < s).any()):
            raise ValueError('interval end must be >= start')
        edges = self.boundaries
        seg_s, seg_t = (edges[:, :-1], edges[:, 1:])
        widths = seg_t - seg_s
        outputs = []
        for q in range(t.shape[1]):
            sq, tq = (s[:, q, None, None, None], t[:, q, None, None, None])
            dt = tq - sq
            left, right = (torch.maximum(sq, seg_s), torch.minimum(tq, seg_t))
            overlap = (right - left).clamp_min(0)
            safe_dt = torch.where(dt > 0, dt, torch.ones_like(dt))
            fraction = overlap / safe_dt
            a = ((left - seg_s) / widths).clamp(0, 1)
            z = ((right - seg_s) / widths).clamp(0, 1)
            A, Z = (1 - a, 1 - z)
            p0 = A.pow(3) + A.square() * Z + A * Z.square() + Z.pow(3)
            p1 = 3 * a * A.square() + z * A.square() + 2 * a * A * Z + a * Z.square() + 2 * z * A * Z + 3 * z * Z.square()
            p2 = 3 * a.square() * A + a.square() * Z + 2 * a * z * A + z.square() * A + 2 * a * z * Z + 3 * z.square() * Z
            p3 = a.pow(3) + a.square() * z + a * z.square() + z.pow(3)
            local_density = self.weights[:, :, :, 0] * p0[:, None] + self.weights[:, :, :, 1] * p1[:, None] + self.weights[:, :, :, 2] * p2[:, None] + self.weights[:, :, :, 3] * p3[:, None]
            value = self.mean * (self.mass * local_density * (fraction / widths)[:, None]).sum(dim=2)
            zero = dt == 0
            if bool(zero.any()):
                point = self.sharp(s[:, q])[:, 0]
                value = torch.where(zero, point, value)
            value = torch.where((sq == 0) & (tq == 1), self.mean, value)
            outputs.append(value)
        return torch.stack(outputs, dim=1)

class _ResidualBlock(nn.Module):

    def __init__(self, width: int):
        super().__init__()
        self.body = nn.Sequential(nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, width, 3, padding=1), nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, width, 3, padding=1))

    def forward(self, x: Tensor) -> Tensor:
        return x + self.body(x)

class CumulativeField(nn.Module):

    def __init__(self, feature_channels: int, segments: int=8, min_width: float=1 / 128, width: int=64):
        super().__init__()
        if segments < 1 or not 0 <= min_width < 1 / segments:
            raise ValueError('require K>=1 and 0<=min_width<1/K')
        if width % 8:
            raise ValueError('width must be divisible by 8 for GroupNorm')
        self.segments, self.min_width = (segments, min_width)
        self.feature_channels = feature_channels
        self.project = nn.Conv2d(feature_channels, width, 1)
        self.low = nn.Sequential(nn.Conv2d(width + 6, width, 3, padding=1), _ResidualBlock(width), _ResidualBlock(width))
        self.mid = nn.Sequential(_ResidualBlock(width), _ResidualBlock(width))
        self.full = nn.Sequential(nn.Conv2d(width + 6, width, 3, padding=1), _ResidualBlock(width), _ResidualBlock(width))
        self.cut_low = nn.Conv2d(width, segments, 1)
        self.cut_refine = nn.Conv2d(width, segments, 1)
        self.mass_head = nn.Conv2d(width, 3 * segments, 1)
        self.shape_head = nn.Conv2d(width, 3 * segments * 4, 1)
        self.mean_head = nn.Conv2d(width, 3, 1)
        for layer in (self.cut_low, self.cut_refine, self.mass_head, self.shape_head, self.mean_head):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, features: Tensor, blur: Tensor, reference: Tensor, *, cut_scale: float=1.0, anchor_mode: str='learned', calibrated_linear: bool=False) -> FieldRepresentation:
        if blur.ndim != 4 or blur.shape[1] != 3 or reference.shape != blur.shape:
            raise ValueError('blur and reference must both be [B,3,H,W]')
        if features.ndim != 4 or features.shape[0] != blur.shape[0]:
            raise ValueError('features must be [B,C,h,w]')
        if not 0 <= cut_scale <= 1:
            raise ValueError('cut_scale must lie in [0,1]')
        b, _, h, w = blur.shape
        image = torch.cat((blur, reference), dim=1)
        x = self.project(features)
        low_size = (max(1, h // 4), max(1, w // 4))
        x = F.interpolate(x, size=low_size, mode='bilinear', align_corners=False)
        x = self.low(torch.cat((x, F.interpolate(image, size=low_size, mode='bilinear', align_corners=False)), dim=1))
        low_cuts = self.cut_low(x)
        x = F.interpolate(x, size=(max(1, h // 2), max(1, w // 2)), mode='bilinear', align_corners=False)
        x = self.mid(x)
        x = F.interpolate(x, size=(h, w), mode='bilinear', align_corners=False)
        x = self.full(torch.cat((x, image), dim=1))
        cut_logits = (F.interpolate(low_cuts, size=(h, w), mode='bilinear', align_corners=False) + 0.1 * self.cut_refine(x)).float()
        durations = self.min_width + (1 - self.segments * self.min_width) * F.softmax(cut_logits * cut_scale, dim=1)
        mass = F.softmax(self.mass_head(x).float().reshape(b, 3, self.segments, h, w), dim=2)
        weights = F.softmax(self.shape_head(x).float().reshape(b, 3, self.segments, 4, h, w), dim=3)
        if anchor_mode == 'learned':
            baseline = blur.float().clamp_min(0.0001)
            mean = F.softplus(inverse_softplus(baseline) + self.mean_head(x).float())
        elif anchor_mode == 'hard_observed':
            if not calibrated_linear:
                raise ValueError('hard_observed requires explicitly calibrated linear exposure data')
            if bool((blur < 0).any()):
                raise ValueError('linear exposure values must be nonnegative')
            mean = blur.float()
        else:
            raise ValueError("anchor_mode must be 'learned' or 'hard_observed'")
        return FieldRepresentation(mean, durations, mass, weights)
