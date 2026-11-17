def install_decoder_checkpoint(model, sliced=False):
    import torch
    from torch.utils.checkpoint import checkpoint
    if model.vae.training or any((p.requires_grad for p in model.vae.parameters())):
        raise RuntimeError('V63 requires a frozen VAE in eval mode')
    for module in model.vae.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm) and (not module.track_running_stats):
            raise RuntimeError('Batch-dependent normalization cannot use per-image decoding')
    if not hasattr(model, '_v63_original_decode'):
        model._v63_original_decode = model.decode
    original = model._v63_original_decode
    use_slices = bool(sliced)

    def decode(latents):
        if model.vae.training:
            raise RuntimeError('Frozen VAE switched to training mode')
        pieces = latents.split(1, dim=0) if use_slices else (latents,)
        values = []
        for piece in pieces:
            if torch.is_grad_enabled() and piece.requires_grad:
                value = checkpoint(original, piece, use_reentrant=False, preserve_rng_state=True)
            else:
                value = original(piece)
            values.append(value)
        return torch.cat(values, dim=0) if use_slices else values[0]
    model.decode = decode
    model._v63_decoder_mode = 'per_image_checkpoint' if use_slices else 'whole_batch_checkpoint'
    return model._v63_decoder_mode
