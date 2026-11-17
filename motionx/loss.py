import torch
from torch.utils.checkpoint import checkpoint
from .objective import field_loss

def compute_loss(model, batch, config, perceptual_net, step):
    model.set_module_step(step)
    field, reference = model.build_rgb_field(batch['x_blur'])
    def evaluate(prediction, target):
        with torch.autocast(prediction.device.type, enabled=False):
            return perceptual_net(prediction.float() * 2 - 1, target.float() * 2 - 1).mean()
    def perceptual(prediction, target):
        if torch.is_grad_enabled() and (prediction.requires_grad or target.requires_grad):
            return checkpoint(evaluate, prediction, target, use_reentrant=False, preserve_rng_state=True)
        return evaluate(prediction, target)
    return field_loss(field, reference, (batch['x_blur'].float() + 1) / 2, batch, config['module'], perceptual, step)
