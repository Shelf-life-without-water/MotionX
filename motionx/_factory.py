import torch
from ._adapter import make_model_class as make_b, unwrap
from .coefficients import CoefficientField
VARIANTS = ('b_k8_coeff', 'b_k8_coeff_c0')
MODES = {'b_k8_coeff': 'independent', 'b_k8_coeff_c0': 'shared_endpoints'}

def make_model_class(base, variant, options):
    if variant not in MODES:
        raise ValueError('Unknown coefficient experiment: ' + str(variant))
    coefficient_mode = MODES[variant]
    if options['segments'] != 8 or options.get('coefficient_mode', coefficient_mode) != coefficient_mode:
        raise ValueError('Both coefficient experiments require K8 and their declared mode')
    original = make_b(base, 'b_r3_rgb_notime', options)

    class BCoefficients(original):
        architecture = 'positive_rgb_coefficients_c0_v43' if coefficient_mode == 'shared_endpoints' else 'positive_rgb_coefficients_v43'

        def __init__(self, args, mode='train', checkpoint_path=None):
            super().__init__(args, mode=mode, checkpoint_path=checkpoint_path)
            canonical = unwrap(self.module_adapter).core
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(17011)
                replacement = CoefficientField(canonical.feature_channels, segments=options['segments'], min_width=options['min_width'], width=options['width'], coefficient_mode=coefficient_mode)
            canonical_shared = {name: value for name, value in canonical.state_dict().items() if not name.startswith(('mass_head.', 'shape_head.'))}
            shared = {name: value for name, value in replacement.state_dict().items() if not name.startswith('coefficient_head.')}
            if set(canonical_shared) != set(shared) or any((canonical_shared[name].shape != value.shape for name, value in shared.items())):
                raise RuntimeError('Canonical B shared-layer layout unexpectedly changed')
            merged = replacement.state_dict()
            merged.update(canonical_shared)
            replacement.load_state_dict(merged, strict=True)
            device = next(canonical.parameters()).device
            unwrap(self.module_adapter).core = replacement.to(device=device, dtype=torch.float32)
            self.module_adapter_config = dict(variant=variant, settings=dict(options))
            self.last_coefficient_diagnostics = {}

        def cut_scale(self):
            if options['cut_freeze_steps'] == 0 and options['cut_ramp_steps'] == 0:
                return 1.0
            return super().cut_scale()
    return BCoefficients
