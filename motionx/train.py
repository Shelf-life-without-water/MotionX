import argparse
from contextlib import ExitStack
import datetime
import gc
import os
from pathlib import Path
import random
import signal
import time
import uuid
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR
from accelerate.utils import set_seed, DistributedDataParallelKwargs, InitProcessGroupKwargs
from tqdm import tqdm
from .distributed import DDPCheckpointAccelerator
from .io import read_json, write_json, digest, identity
from .model import create, COMPONENTS
from .decoder import install_decoder_checkpoint
from .training_data import IndexedCrops, RankIndices, stage_for, samples_before
from .loss import compute_loss

def cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_tree(item) for item in value)
    return value

def backbone_identity(root):
    root = Path(root).resolve()
    records = {}
    for component in ('transformer', 'vae'):
        folder = root / component
        if not (folder / 'config.json').is_file():
            raise ValueError('Missing backbone configuration: ' + component)
        files = [p for p in folder.rglob('*') if p.is_file() and (p.suffix in ('.safetensors', '.bin') or p.name == 'config.json' or p.name.endswith('.index.json'))]
        if not any(p.suffix in ('.safetensors', '.bin') for p in files):
            raise ValueError('Missing backbone weights: ' + component)
        for path in sorted(files):
            records[path.relative_to(root).as_posix()] = dict(bytes=path.stat().st_size, sha256=digest(path))
    return dict(kind='pretrained_backbone', files=records, sha256=identity(records))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/motionx_15k.json')
    parser.add_argument('--backbone', required=True)
    parser.add_argument('--pairs-train', required=True)
    parser.add_argument('--subframes-train', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    config = read_json(args.config)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    accelerator = DDPCheckpointAccelerator(mixed_precision='bf16', gradient_accumulation_steps=1, rng_types=[], step_scheduler_with_optimizer=False, kwargs_handlers=[DistributedDataParallelKwargs(gradient_as_bucket_view=True, bucket_cap_mb=25), InitProcessGroupKwargs(timeout=datetime.timedelta(hours=1))])
    if accelerator.num_processes != config['world_size'] or config['world_size'] != 8:
        raise ValueError('This 15K training recipe requires 8 CUDA processes')
    torch.cuda.set_device(accelerator.local_process_index)
    set_seed(config['seed'], device_specific=True)
    config['backbone'] = str(Path(args.backbone).resolve())
    config['pairs_train'] = str(Path(args.pairs_train).resolve())
    config['subframes_train'] = str(Path(args.subframes_train).resolve())
    proof = [backbone_identity(args.backbone) if accelerator.is_main_process else None]
    dist.broadcast_object_list(proof, src=0)
    config['initialization'] = proof[0]
    signature = identity(config)
    existing = sorted((output / 'checkpoints').glob('step_*/COMPLETE.json'))
    if existing and not args.resume:
        raise ValueError('Checkpoints already exist; use --resume')
    if not existing and args.resume:
        raise ValueError('No committed checkpoint to resume')
    if not existing and (output / 'status.json').exists():
        raise ValueError('Previous run has no committed checkpoint; use a new output directory')
    step, training_state = 0, None
    model = create(args.backbone, config['module'], training=True, seed=config['seed'])
    if existing:
        folder = existing[-1].parent
        receipt = read_json(folder / 'COMPLETE.json')
        if receipt.get('config_sha256') != signature:
            raise ValueError('Resume configuration changed')
        for name, item in receipt['files'].items():
            if Path(name).name != name or digest(folder / name) != item['sha256']:
                raise ValueError('Checkpoint integrity failed')
        payload = torch.load(folder / 'model.pt', map_location='cpu', weights_only=True, mmap=True)
        for component, key in COMPONENTS.items():
            getattr(model, component).load_state_dict(payload[key], strict=True)
        step = payload['step']
        del payload
        training_state = torch.load(folder / 'training.pt', map_location='cpu', weights_only=False, mmap=True)
    parameters = [p for name in COMPONENTS for p in getattr(model, name).parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, **config['optimizer'])
    schedule = config['schedule']
    warmup = schedule['warmup_steps']
    scheduler = SequentialLR(optimizer, [LinearLR(optimizer, start_factor=schedule['start_factor'], end_factor=1., total_iters=warmup), CosineAnnealingLR(optimizer, T_max=schedule['cosine_end'] - warmup, eta_min=schedule['min_lr'])], milestones=[warmup])
    if training_state:
        if training_state['step'] != step:
            raise ValueError('Model and optimizer step differ')
        optimizer.load_state_dict(training_state['optimizer'])
        scheduler.load_state_dict(training_state['scheduler'])
    prepared = accelerator.prepare(*[getattr(model, name) for name in COMPONENTS], optimizer)
    for name, module in zip(COMPONENTS, prepared[:-1]):
        setattr(model, name, module)
    optimizer = prepared[-1]
    import lpips
    perceptual = lpips.LPIPS(net='vgg').float().to(accelerator.device).eval().requires_grad_(False)
    if training_state:
        rng = training_state['rng'][accelerator.process_index]
        random.setstate(rng['python'])
        np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['torch'].cpu())
        torch.cuda.set_rng_state(rng['cuda'].cpu())
        del training_state
        gc.collect()
    stopped = [False]
    def on_signal(signum, frame):
        stopped[0] = True
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, on_signal)
    def stopping():
        value = torch.tensor(int(stopped[0]), device=accelerator.device)
        dist.all_reduce(value, op=dist.ReduceOp.MAX)
        return bool(value)
    def status(state, **extra):
        if accelerator.is_main_process:
            write_json(output / 'status.json', dict(state=state, step=step, total=config['total_steps'], samples_seen=samples_before(step, config), updated=time.time(), **extra))
    def save():
        status('CHECKPOINT')
        rng = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())
        all_rng = [None] * accelerator.num_processes
        dist.all_gather_object(all_rng, rng)
        error = [None]
        if accelerator.is_main_process:
            try:
                folder = output / 'checkpoints' / f'step_{step:08d}'
                if not folder.exists():
                    temp = folder.with_name(folder.name + '.tmp.' + uuid.uuid4().hex)
                    temp.mkdir(parents=True)
                    value = dict(step=step, config=config, variant='b_k8_coeff', use_lora=False, initialization=config['initialization'], format='motionx_portable_training_v1')
                    for name, key in COMPONENTS.items():
                        value[key] = cpu_tree(accelerator.unwrap_model(getattr(model, name)).state_dict())
                    torch.save(value, temp / 'model.pt')
                    del value
                    torch.save(dict(step=step, optimizer=cpu_tree(optimizer.state_dict()), scheduler=scheduler.state_dict(), rng=all_rng), temp / 'training.pt')
                    files = {name: dict(bytes=(temp / name).stat().st_size, sha256=digest(temp / name)) for name in ('model.pt', 'training.pt')}
                    write_json(temp / 'COMPLETE.json', dict(step=step, config_sha256=signature, files=files))
                    os.replace(temp, folder)
            except Exception as exc:
                error[0] = repr(exc)
        dist.broadcast_object_list(error, src=0)
        if error[0]:
            raise RuntimeError(error[0])
        accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        write_json(output / 'config.json', config)
    active, loader, iterator = None, None, None
    bar = tqdm(total=config['total_steps'], initial=step, desc='MotionX', unit='update', disable=not accelerator.is_main_process)
    while step < config['total_steps']:
        if stopping():
            save()
            status('INTERRUPTED')
            return
        index, stage = stage_for(step, config)
        if index != active:
            if iterator is not None:
                del iterator, loader
                gc.collect()
            install_decoder_checkpoint(model, sliced=index > 0)
            sampler = RankIndices(step, stage['end'], accelerator.process_index, config)
            dataset = IndexedCrops(args.pairs_train, args.subframes_train, stage['patch'], config['seed'], config)
            count = config['workers_per_rank']
            kwargs = dict(num_workers=count, pin_memory=True, persistent_workers=count > 0, generator=torch.Generator().manual_seed(config['seed'] + index * 1009 + accelerator.process_index))
            if count:
                kwargs.update(prefetch_factor=2, multiprocessing_context='spawn')
            loader = DataLoader(dataset, batch_size=stage['micro'] * stage['accum'], sampler=sampler, drop_last=True, **kwargs)
            iterator = iter(loader)
            active = index
        if step >= schedule['cosine_end']:
            for group in optimizer.param_groups:
                group['lr'] = schedule['extension_lr']
        started = time.monotonic()
        cpu = next(iterator)
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=accelerator.device)
        for micro in range(stage['accum']):
            left, right = micro * stage['micro'], (micro + 1) * stage['micro']
            batch = {key: value[left:right].to(accelerator.device, non_blocking=True) for key, value in cpu.items()}
            with ExitStack() as stack:
                if micro < stage['accum'] - 1:
                    for name in COMPONENTS:
                        module = getattr(model, name)
                        if hasattr(module, 'no_sync'):
                            stack.enter_context(module.no_sync())
                loss, metrics = compute_loss(model, batch, config, perceptual, step)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite training loss')
                accelerator.backward(loss / stage['accum'])
            loss_sum += loss.detach().float() / stage['accum']
            del loss, metrics, batch
        norm = accelerator.clip_grad_norm_(parameters, 1.)
        if not torch.isfinite(norm):
            raise RuntimeError('Nonfinite gradient norm')
        optimizer.step()
        if step < schedule['cosine_end']:
            scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        mean_loss = float(accelerator.reduce(loss_sum, reduction='mean'))
        torch.cuda.synchronize()
        elapsed = time.monotonic() - started
        status('RUNNING', stage=index + 1, seconds_per_update=elapsed, loss=mean_loss, lr=optimizer.param_groups[0]['lr'])
        bar.update(1)
        bar.set_postfix(loss=round(mean_loss, 4), stage=index + 1)
        stop = stopping()
        if step % config['save_every'] == 0 or step == config['total_steps'] or stop:
            save()
        if stop:
            status('INTERRUPTED')
            return
    bar.close()
    status('COMPLETE')
    accelerator.wait_for_everyone()

if __name__ == '__main__':
    main()
