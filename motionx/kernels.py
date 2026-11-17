from __future__ import annotations
import torch
from torch import Tensor

def _randint(high: int, generator: torch.Generator | None) -> int:
    device = generator.device if generator is not None else 'cpu'
    return int(torch.randint(high, (), generator=generator, device=device).item())

def sample_queries(lengths: Tensor, generator: torch.Generator | None=None, point_probability: float=0.25, pair_sampling: str='appendix_inclusive') -> dict[str, Tensor]:
    if pair_sampling not in {'appendix_inclusive', 'nonzero_mixture'}:
        raise ValueError('Unknown pair_sampling policy')
    if not 0 <= point_probability <= 1:
        raise ValueError('point_probability must be in [0,1]')
    out: dict[str, list] = {k: [] for k in ('i', 'j', 'm', 'valid', 'tau', 'center')}
    for length in lengths.detach().cpu().tolist():
        n = int(length)
        if n < 3:
            raise ValueError('At least three real subframes are required')
        device = generator.device if generator is not None else 'cpu'
        is_point = bool(torch.rand((), generator=generator, device=device) < point_probability)
        if is_point:
            i = j = _randint(n, generator)
        else:
            pairs = torch.triu_indices(n, n, offset=0 if pair_sampling == 'appendix_inclusive' else 1)
            i, j = pairs[:, _randint(pairs.shape[1], generator)].tolist()
        valid = j - i > 1
        m = i + 1 + _randint(j - i - 1, generator) if valid else i
        for key, value in (('i', i), ('j', j), ('m', m), ('valid', valid), ('tau', _randint(n, generator)), ('center', 1 + _randint(n - 2, generator))):
            out[key].append(value)
    return {key: torch.tensor(value, device=lengths.device, dtype=torch.bool if key == 'valid' else torch.long) for key, value in out.items()}

def charbonnier(prediction: Tensor, target: Tensor, eps: float=0.001) -> Tensor:
    return ((prediction.float() - target.float()).square() + eps * eps).sqrt().mean()

def temporal_change_loss(prediction: Tensor, target: Tensor, times: Tensor, min_coverage: float=0.2) -> tuple[Tensor, Tensor]:
    if prediction.shape[1] != 3 or times.shape[1] != 3:
        raise ValueError('Temporal loss needs three adjacent actual GT timestamps')
    dt = (times[:, 1:] - times[:, :-1]).float()
    if torch.any(dt <= 0):
        raise ValueError('Temporal timestamps must be strictly increasing')
    shape = dt[..., None, None, None]
    gt_delta = target[:, 1:].float() - target[:, :-1].float()
    gt_slopes = gt_delta / shape
    pred_slopes = (prediction[:, 1:].float() - prediction[:, :-1].float()) / shape
    with torch.no_grad():
        small_change = gt_delta.abs().amax(dim=(1, 2)) < 0.1
        curvature_ratio = (gt_slopes[:, 1] - gt_slopes[:, 0]).abs() / (gt_slopes[:, 1].abs() + gt_slopes[:, 0].abs() + 0.001)
        mask = (small_change & (curvature_ratio.amax(dim=1) < 0.5)).detach()
        coverage = mask.float().mean()
    error = ((pred_slopes - gt_slopes) / 32.0).abs().mean(dim=(1, 2))
    if float(coverage) < min_coverage:
        return (prediction.sum() * 0, coverage)
    return ((error * mask).sum() / mask.sum().clamp_min(1), coverage)
