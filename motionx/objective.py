import torch
from .kernels import charbonnier, temporal_change_loss

def field_loss(representation, reference, blur, batch, options, perceptual, step):
    prediction = representation.sharp(batch['ab_times'].float())
    target = batch['ab_triplet'].float()
    terms = dict(point=charbonnier(prediction, target), interval=charbonnier(representation.interval(batch['ab_s'], batch['ab_t'])[:, 0], batch['ab_interval']), exposure=charbonnier(representation.mean, blur), perceptual=perceptual(prediction[:, 1], target[:, 1]), reference=charbonnier(reference, batch['ab_center']))
    temporal, coverage = temporal_change_loss(prediction, target, batch['ab_times'])
    terms['temporal'] = temporal
    ramp = min(max(float(step), 0.0) / max(int(options['time_warmup_steps']), 1), 1.0)
    total = sum((options[k + '_weight'] * value * (ramp if k == 'temporal' else 1.0) for k, value in terms.items()))
    metrics = {'r3/' + k: value.detach() for k, value in terms.items()}
    metrics.update({'total_loss': total.detach(), 'r3/mask_coverage': coverage.detach(), 'r3/temporal_effective_weight': total.new_tensor(options['temporal_weight'] * ramp)})
    return (total, metrics)
