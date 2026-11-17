import torch
from .field import CumulativeField
from torch.utils.checkpoint import checkpoint
VARIANTS = ('a_r3_rgb_time', 'b_r3_rgb_notime')

class CheckpointedField(torch.nn.Module):

    def __init__(self, core):
        super().__init__()
        self.core = core

    def forward(self, features, blur, reference, *, cut_scale, anchor_mode):
        if torch.is_grad_enabled():
            return checkpoint(self.core, features, blur, reference, cut_scale=cut_scale, anchor_mode=anchor_mode, use_reentrant=False)
        return self.core(features, blur, reference, cut_scale=cut_scale, anchor_mode=anchor_mode)

def unwrap(module):
    return module.module if hasattr(module, 'module') else module

def make_model_class(base, variant, options):
    if variant not in VARIANTS:
        raise ValueError(variant)

    class AppearanceBackbone(base):
        architecture = 'appearance_backbone'

        def __init__(self, args, mode='train', checkpoint_path=None):
            if checkpoint_path is not None:
                raise ValueError('Use strict own-output checkpoint restore')
            super().__init__(args, mode=mode, checkpoint_path=None)
            self.module_adapter_config = dict(variant=variant, settings=dict(options))
            self._module_step = 0
            transformer = unwrap(self.transformer)
            channels = getattr(transformer, 'inner_dim', None)
            if channels is None:
                channels = transformer.config.num_attention_heads * transformer.config.attention_head_dim
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(17011)
                adapter = CumulativeField(int(channels), segments=options['segments'], min_width=options['min_width'], width=options['width'])
            self.module_adapter = CheckpointedField(adapter).to(device=self.device, dtype=torch.float32)

        def set_module_step(self, step):
            self._module_step = int(step)

        def cut_scale(self):
            return min(1.0, max(0.0, (self._module_step - options['cut_freeze_steps']) / max(1, options['cut_ramp_steps'])))

        def build_rgb_field(self, x_blur):
            z = self.encode(x_blur, mode='mean')
            b, _, h, w = z.shape
            captured = []
            hook = unwrap(self.transformer).norm_out.register_forward_hook(lambda _module, _inputs, output: captured.append(output))
            try:
                middle = torch.zeros(b, device=z.device, dtype=torch.float32)
                ref_z = base.predict_mean_image(self, z, middle, middle)
            finally:
                hook.remove()
            if len(captured) != 1 or captured[0].ndim != 3 or tuple(captured[0].shape[:2]) != (b, h * w):
                raise RuntimeError('Expected exactly one native image-token feature grid')
            features = captured[0].transpose(1, 2).reshape(b, captured[0].shape[-1], h, w)
            reference = (self.decode(ref_z).float() + 1) / 2
            if reference.shape != x_blur.shape:
                raise RuntimeError('Reference/blur sizes differ')
            field = self.module_adapter(features.float(), (x_blur.float() + 1) / 2, reference, cut_scale=self.cut_scale(), anchor_mode='learned')
            return (field, reference)

        def get_trainable_params(self):
            return list(super().get_trainable_params()) + [p for p in self.module_adapter.parameters() if p.requires_grad]

        def set_train(self):
            super().set_train()
            self.module_adapter.train().requires_grad_(True)
            self.vae.eval()

        def set_eval(self):
            super().set_eval()
            self.module_adapter.eval()
            self.vae.eval()

        @torch.no_grad()
        def deblur(self, x_blur, eps=0.01):
            field, _ = self.build_rgb_field(x_blur)
            return (field.sharp(0.5)[:, 0] * 2 - 1).clamp(-1, 1)
    return AppearanceBackbone
