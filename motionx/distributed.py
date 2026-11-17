from accelerate import Accelerator

def unwrap_eager_ddp(model, keep_fp32_wrapper=True, keep_torch_compile=True):
    from torch.nn import DataParallel
    from torch.nn.parallel import DistributedDataParallel
    if not keep_fp32_wrapper:
        raise ValueError('This DDP adapter preserves the existing precision wrapper')
    while isinstance(model, (DistributedDataParallel, DataParallel)):
        model = model.module
    if hasattr(model, '_orig_mod'):
        raise ValueError('Compiled models are outside this eager-DDP recipe')
    return model

class DDPCheckpointAccelerator(Accelerator):

    def unwrap_model(self, model, keep_fp32_wrapper=True, keep_torch_compile=True):
        kind = getattr(self.distributed_type, 'name', str(self.distributed_type).split('.')[-1])
        if kind not in ('NO', 'MULTI_GPU', 'MULTI_CPU'):
            raise RuntimeError('DDP checkpoint adapter does not support distributed backend: ' + kind)
        return unwrap_eager_ddp(model, keep_fp32_wrapper, keep_torch_compile)
