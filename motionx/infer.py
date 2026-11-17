import argparse
import collections
import concurrent.futures
import gc
import os
from pathlib import Path
import subprocess
import sys
import time
from .io import RELEASE_SHA256, digest, identity, rows, read_json, write_json

def parse():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--backbone', required=True)
    parser.add_argument('--checkpoint-sha256', default=RELEASE_SHA256)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--data-root', default='.')
    parser.add_argument('--output', required=True)
    parser.add_argument('--devices', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--rank', type=int, default=-1)
    parser.add_argument('--world', type=int, default=1)
    return parser.parse_args()

def worker(args):
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from accelerate import Accelerator
    from tqdm import tqdm
    from .io import image_read, image_write
    from .model import load_release, COMPONENTS
    cv2.setNumThreads(1)
    torch.cuda.set_device(0)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rankfile = output / f'rank{args.rank}.json'
    statusfile = output / f'rank{args.rank}_status.json'
    manifest = rows(args.manifest)
    mine = manifest[args.rank::args.world]
    protocol = identity(dict(checkpoint=args.checkpoint_sha256, manifest=digest(args.manifest), precision='bf16_components', readout='center_0.5', padding='reflect32', world=args.world, data_root=str(Path(args.data_root).resolve())))
    old = read_json(rankfile) if rankfile.exists() else {}
    if old and old.get('protocol') != protocol:
        raise ValueError('Existing output belongs to another inference run')
    completed = {item['id']: item for item in old.get('rows', [])}
    for record in completed.values():
        for key in ('png', 'float'):
            if digest(output / record[key]) != record[key + '_sha256']:
                raise ValueError('Saved prediction checksum mismatch: ' + record['id'])
    def status(state, **extra):
        write_json(statusfile, dict(state=state, rank=args.rank, completed=len(completed), total=len(mine), updated=time.time(), **extra))
    status('LOADING_MODEL')
    model = load_release(args.checkpoint, args.backbone, args.checkpoint_sha256)
    accelerator = Accelerator(mixed_precision='bf16')
    if accelerator.num_processes != 1:
        raise RuntimeError('Use the launcher; inference ranks are independent processes')
    for name in COMPONENTS:
        setattr(model, name, accelerator.prepare(getattr(model, name)))
    def decode(row):
        path = Path(args.data_root) / row['blurry']
        if row.get('blurry_sha256') and digest(path) != row['blurry_sha256']:
            raise ValueError('Input checksum mismatch: ' + row['id'])
        return image_read(path)
    groups = collections.defaultdict(list)
    for row in mine:
        if row['id'] not in completed:
            shape = row.get('shape')
            if shape is None:
                shape = decode(row).shape
            groups[tuple(shape)].append(row)
    capfile = output / f'batch_caps_rank{args.rank}.json'
    caps = read_json(capfile) if capfile.exists() else {}
    bar = tqdm(total=len(mine), initial=len(completed), desc=f'GPU {args.rank}', position=args.rank)
    def attempt(images):
        try:
            x = torch.stack([torch.from_numpy(a.copy()).permute(2, 0, 1) * 2 - 1 for a in images]).cuda()
            height, width = x.shape[-2:]
            ph, pw = (-height) % 32, (-width) % 32
            if ph >= height or pw >= width:
                raise ValueError('Image too small for native reflection padding')
            if ph or pw:
                x = F.pad(x, (0, pw, 0, ph), mode='reflect')
            with torch.inference_mode():
                value = model.deblur(x)[..., :height, :width].float().cpu()
            return ((value + 1) / 2).permute(0, 2, 3, 1).numpy()
        except torch.cuda.OutOfMemoryError:
            return None
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for shape, group in groups.items():
            key = identity(dict(shape=shape, gpu=torch.cuda.get_device_name(), torch=torch.__version__, protocol=protocol))
            cap = min(args.batch, int(caps.get(key, args.batch)))
            offset = 0
            while offset < len(group):
                batch = group[offset:offset + cap]
                status('INFERENCE', batch_cap=cap, actual_batch=len(batch))
                images = list(pool.map(decode, batch))
                predictions = attempt(images)
                if predictions is None:
                    gc.collect()
                    torch.cuda.empty_cache()
                    if cap == 1:
                        raise RuntimeError('OOM at batch1; native-resolution inference cannot continue')
                    cap = max(1, cap // 2)
                    caps[key] = cap
                    write_json(capfile, caps)
                    continue
                caps[key] = cap
                write_json(capfile, caps)
                for row, pred in zip(batch, predictions):
                    name = identity(row['id'])
                    png = Path('images') / (name + '.png')
                    raw = Path('float') / (name + '.npy')
                    (output / raw.parent).mkdir(exist_ok=True)
                    temp = output / raw.with_suffix('.tmp')
                    with temp.open('wb') as stream:
                        np.save(stream, pred.astype(np.float32), allow_pickle=False)
                    os.replace(temp, output / raw)
                    image_write(output / png, pred)
                    completed[row['id']] = dict(id=row['id'], png=str(png), float=str(raw), png_sha256=digest(output / png), float_sha256=digest(output / raw))
                write_json(rankfile, dict(protocol=protocol, rows=list(completed.values())))
                offset += len(batch)
                bar.update(len(batch))
    bar.close()
    status('COMPLETE')

def main():
    args = parse()
    if args.batch < 1:
        raise ValueError('Batch must be positive')
    if args.rank >= 0:
        try:
            worker(args)
        except BaseException as exc:
            write_json(Path(args.output) / f'rank{args.rank}_status.json', dict(state='FAILED', error=repr(exc), updated=time.time()))
            raise
        return
    devices = args.devices.split(',')
    if not devices or len(set(devices)) != len(devices):
        raise ValueError('Devices must be distinct')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    children = []
    handles = []
    try:
        for rank, device in enumerate(devices):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
            for key in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT'):
                env.pop(key, None)
            log = (output / f'rank{rank}.log').open('ab')
            handles.append(log)
            command = [sys.executable, '-u', '-m', 'motionx.infer', '--checkpoint', args.checkpoint, '--checkpoint-sha256', args.checkpoint_sha256, '--backbone', args.backbone, '--manifest', args.manifest, '--data-root', args.data_root, '--output', args.output, '--batch', str(args.batch), '--rank', str(rank), '--world', str(len(devices))]
            children.append(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT))
        while any(child.poll() is None for child in children):
            reports = [read_json(output / f'rank{rank}_status.json') if (output / f'rank{rank}_status.json').exists() else {} for rank in range(len(devices))]
            print(f"MotionX 15K: {sum(r.get('completed', 0) for r in reports)}/{len(rows(args.manifest))}", flush=True)
            time.sleep(5)
        codes = [child.wait() for child in children]
        if any(codes):
            raise RuntimeError('Inference workers failed; inspect rank logs: ' + str(codes))
        result = [item for rank in range(len(devices)) for item in read_json(output / f'rank{rank}.json')['rows']]
        if sorted(x['id'] for x in result) != sorted(x['id'] for x in rows(args.manifest)):
            raise RuntimeError('Incomplete or duplicated outputs')
        write_json(output / 'predictions.json', dict(state='COMPLETE', checkpoint_sha256=args.checkpoint_sha256, manifest_sha256=digest(args.manifest), rows=result))
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            if child.poll() is None:
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
        for handle in handles:
            handle.close()

if __name__ == '__main__':
    main()
