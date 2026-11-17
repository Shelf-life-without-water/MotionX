import argparse
import math
import os
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from tqdm import tqdm
from .io import DISTS_SHA256, digest, read_json, rows, write_json, image_read
from ._vendor import metrics
from ._vendor.dists import DISTS

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--data-root', default='.')
    parser.add_argument('--predictions', required=True)
    parser.add_argument('--dataset', choices=['gopro', 'hide', 'realblur_j', 'realblur_r', 'blurscope'], required=True)
    parser.add_argument('--dists-weights', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local_rank)
    torch.set_num_threads(2)
    device = torch.device('cuda', local_rank)
    import cv2
    import lpips
    cv2.setNumThreads(1)
    if world > 1:
        dist.init_process_group(backend='gloo')
    manifest = rows(args.manifest)
    root = Path(args.predictions)
    saved = read_json(root / 'predictions.json')
    if saved.get('state') != 'COMPLETE' or saved.get('manifest_sha256') != digest(args.manifest):
        raise ValueError('Prediction manifest mismatch or incomplete inference')
    predictions = {item['id']: item for item in saved['rows']}
    if set(predictions) != {item['id'] for item in manifest}:
        raise ValueError('Prediction IDs differ from ground-truth IDs')
    if digest(args.dists_weights) != DISTS_SHA256:
        raise ValueError('DISTS learned-weight checksum mismatch')
    alex = lpips.LPIPS(net='alex', version='0.1').float().to(device).eval().requires_grad_(False)
    dists = DISTS(load_weights=False)
    weights = torch.load(args.dists_weights, map_location='cpu', weights_only=True)
    if set(weights) != {'alpha', 'beta'}:
        raise ValueError('Invalid DISTS parameter keys')
    with torch.no_grad():
        for name in weights:
            parameter = getattr(dists, name)
            if parameter.shape != weights[name].shape:
                raise ValueError('DISTS parameter shape mismatch')
            parameter.copy_(weights[name])
    dists = dists.float().to(device).eval().requires_grad_(False)
    records = []
    for row in tqdm(manifest[rank::world], desc=f'Metrics {rank}', position=rank):
        record = predictions[row['id']]
        if digest(root / record['float']) != record['float_sha256']:
            raise ValueError('Float prediction checksum mismatch')
        prediction = np.load(root / record['float'], allow_pickle=False).astype(np.float32).clip(0, 1)
        target_path = Path(args.data_root) / row['hq']
        if row.get('hq_sha256') and digest(target_path) != row['hq_sha256']:
            raise ValueError('Ground-truth checksum mismatch')
        target = image_read(target_path)
        if prediction.shape != target.shape:
            raise ValueError('Prediction/target dimensions differ')
        if args.dataset.startswith('realblur'):
            prediction, target, mask = metrics.ecc_align(prediction, target)
            psnr = float(metrics.calc_psnr_masked(target, prediction, mask, data_range=1.))
            ssim = float(metrics.calc_ssim_masked(target, prediction, mask, data_range=1.))
        else:
            pu, gu = metrics.to_uint8(prediction), metrics.to_uint8(target)
            psnr = float(metrics.calc_psnr_rgb(pu, gu))
            ssim = float(metrics.calc_ssim_3d(pu, gu, device))
        p = torch.from_numpy(prediction.copy()).permute(2, 0, 1)[None].to(device)
        g = torch.from_numpy(target.copy()).permute(2, 0, 1)[None].to(device)
        with torch.no_grad(), torch.autocast('cuda', enabled=False):
            lp = float(alex(p * 2 - 1, g * 2 - 1).item())
            di = float(dists(p, g).item())
        values = dict(psnr=psnr, ssim=ssim, lpips_alex=lp, dists=di)
        if any(not math.isfinite(value) for value in values.values()):
            raise ValueError('Nonfinite metric for ' + row['id'])
        records.append(dict(id=row['id'], **values))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / f'rank{rank}.json', dict(state='COMPLETE', rows=records))
    if world > 1:
        dist.barrier()
    if rank == 0:
        all_records = [r for index in range(world) for r in read_json(output / f'rank{index}.json')['rows']]
        if sorted(r['id'] for r in all_records) != sorted(r['id'] for r in manifest):
            raise ValueError('Duplicate or missing evaluation records')
        keys = ('psnr', 'ssim', 'lpips_alex', 'dists')
        summary = {key: sum(r[key] for r in all_records) / len(all_records) for key in keys}
        result = dict(state='COMPLETE', dataset=args.dataset, n=len(all_records), checkpoint_sha256=saved['checkpoint_sha256'], manifest_sha256=digest(args.manifest), metrics=summary, rows=all_records)
        write_json(output / 'results.json', result)
        print(summary, flush=True)
    if world > 1:
        dist.destroy_process_group()

if __name__ == '__main__':
    main()
