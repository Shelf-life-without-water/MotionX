import gc
import random
from pathlib import Path
import numpy as np
import torch
from .io import RELEASE_SHA256, digest
from ._vendor.backbone import IntervalBackbone, BackboneArgs
from ._factory import make_model_class
from .decoder import install_decoder_checkpoint

COMPONENTS = {'transformer': 'state_dict_transformer', 'null_conditioner': 'null_conditioner', 'module_adapter': 'adapter_state'}

def configure_runtime():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True

def create(backbone, options, training=False, seed=42):
    if not torch.cuda.is_available():
        raise RuntimeError('The full MotionX model requires CUDA')
    configure_runtime()
    factory = make_model_class(IntervalBackbone, 'b_k8_coeff', options)
    args = BackboneArgs(str(backbone), num_cond_tokens=4, enable_grad_checkpointing=training)
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            model = factory(args)
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
    model.vae.eval().requires_grad_(False)
    if training:
        model.set_train()
    else:
        model.set_eval()
        model.requires_grad_(False)
    return model

def verify_frozen_assets(backbone, config):
    records = config.get('initialization', {}).get('files', {})
    vae = {name: value for name, value in records.items() if name.startswith('vae/')}
    if not vae:
        raise ValueError('Checkpoint lacks frozen VAE file identities')
    root = Path(backbone).resolve()
    for name, entry in vae.items():
        path = (root / name).resolve()
        if root not in path.parents or not path.is_file() or path.stat().st_size != entry['bytes'] or digest(path) != entry['sha256']:
            raise ValueError('Frozen VAE file differs: ' + name)

def load_release(checkpoint, backbone, expected_sha256=RELEASE_SHA256):
    if len(expected_sha256) != 64 or any(c not in '0123456789abcdef' for c in expected_sha256):
        raise ValueError('Expected a full lowercase checkpoint SHA256')
    if digest(checkpoint) != expected_sha256:
        raise ValueError('Checkpoint differs from its declared SHA256')
    value = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    if value.get('step') != 15000 or value.get('variant') != 'b_k8_coeff' or value.get('use_lora') is not False:
        raise ValueError('Checkpoint step or architecture mismatch')
    config = value['config']
    if config['module']['segments'] != 8 or config['module']['coefficient_mode'] != 'independent':
        raise ValueError('Expected independent K8 representation')
    verify_frozen_assets(backbone, config)
    model = create(backbone, config['module'])
    for component, key in COMPONENTS.items():
        getattr(model, component).load_state_dict(value[key], strict=True)
    model.set_module_step(15000)
    install_decoder_checkpoint(model, sliced=True)
    del value
    gc.collect()
    return model
