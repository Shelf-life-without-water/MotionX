import importlib
import importlib.metadata
import json

def main():
    names = ['torch', 'torchvision', 'diffusers', 'accelerate', 'numpy', 'cv2', 'lpips', 'PIL', 'skimage']
    versions = {}
    for name in names:
        module = importlib.import_module(name)
        versions[name] = getattr(module, '__version__', 'installed')
    from diffusers.models import Flux2Transformer2DModel, AutoencoderKLFlux2
    import torch
    import motionx.model
    import motionx.train
    import motionx.evaluate
    versions['cuda'] = torch.version.cuda
    versions['gpu_count'] = torch.cuda.device_count()
    print(json.dumps(versions, indent=2))

if __name__ == '__main__':
    main()
