from __future__ import annotations
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from .field import CumulativeField, FieldRepresentation, inverse_softplus
MODES = ('independent', 'shared_endpoints')

def unique_coefficient_count(segments: int, mode: str) -> int:
    if segments < 1 or mode not in MODES:
        raise ValueError('Expected positive segment count and a known coefficient mode')
    return 4 * segments if mode == 'independent' else 3 * segments + 1

def assemble_log_coefficients(unique: Tensor, segments: int, mode: str) -> Tensor:
    count = unique_coefficient_count(segments, mode)
    if unique.ndim != 5 or unique.shape[1] != 3 or unique.shape[2] != count:
        raise ValueError('Unique coefficient logits must have shape [B,3,U,H,W]')
    b, _, _, h, w = unique.shape
    if mode == 'independent':
        return unique.reshape(b, 3, segments, 4, h, w)
    endpoints = unique[:, :, :segments + 1]
    interior = unique[:, :, segments + 1:].reshape(b, 3, segments, 2, h, w)
    return torch.stack((endpoints[:, :, :-1], interior[:, :, :, 0], interior[:, :, :, 1], endpoints[:, :, 1:]), dim=3)

def effective_widths(durations: Tensor) -> Tensor:
    if durations.ndim != 4:
        raise ValueError('Durations must have shape [B,K,H,W]')
    inner = torch.cumsum(durations, dim=1)[:, :-1]
    zero, one = (torch.zeros_like(durations[:, :1]), torch.ones_like(durations[:, :1]))
    edges = torch.cat((zero, inner, one), dim=1)
    return edges[:, 1:] - edges[:, :-1]

def coefficient_representation(mean: Tensor, durations: Tensor, log_coefficients: Tensor) -> FieldRepresentation:
    dtype = torch.float64 if mean.dtype == torch.float64 else torch.float32
    mean, durations, logits = (mean.to(dtype), durations.to(dtype), log_coefficients.to(dtype))
    if logits.ndim != 6 or logits.shape[:3] != (mean.shape[0], 3, durations.shape[1]) or logits.shape[3] != 4 or (logits.shape[-2:] != mean.shape[-2:]):
        raise ValueError('Assembled coefficient logits must have shape [B,3,K,4,H,W]')
    logits = logits - logits.amax(dim=(2, 3), keepdim=True)
    widths = effective_widths(durations)
    weights = torch.softmax(logits, dim=3)
    segment_log_integrals = widths.log()[:, None] + torch.logsumexp(logits, dim=3)
    mass = torch.softmax(segment_log_integrals, dim=2)
    return FieldRepresentation(mean, durations, mass, weights)

def boundary_values(field: FieldRepresentation) -> tuple[Tensor, Tensor]:
    widths = effective_widths(field.durations)
    scale = 4 * field.mean[:, :, None] * field.mass / widths[:, None]
    left = scale[:, :, :-1] * field.weights[:, :, :-1, 3]
    right = scale[:, :, 1:] * field.weights[:, :, 1:, 0]
    return (left, right)

class CoefficientField(CumulativeField):

    def __init__(self, feature_channels: int, segments: int=8, min_width: float=1 / 128, width: int=64, coefficient_mode: str='independent'):
        count = unique_coefficient_count(segments, coefficient_mode)
        super().__init__(feature_channels, segments=segments, min_width=min_width, width=width)
        del self.mass_head
        del self.shape_head
        self.coefficient_mode = coefficient_mode
        self.coefficient_head = nn.Conv2d(width, 3 * count, 1)
        nn.init.zeros_(self.coefficient_head.weight)
        nn.init.zeros_(self.coefficient_head.bias)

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
        unique = self.coefficient_head(x).float().reshape(b, 3, unique_coefficient_count(self.segments, self.coefficient_mode), h, w)
        logits = assemble_log_coefficients(unique, self.segments, self.coefficient_mode)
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
            raise ValueError('Unknown exposure anchor mode')
        return coefficient_representation(mean, durations, logits)
