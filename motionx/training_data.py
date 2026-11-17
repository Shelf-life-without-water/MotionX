import random
import numpy as np
import torch
from .raw_data import GoProTrainDataset

INPUT_KEYS = ('x_blur', 'n_frames', 'ab_times', 'ab_triplet', 'ab_interval', 'ab_s', 'ab_t', 'ab_center')

def stage_for(step, config):
    for index, stage in enumerate(config['stages']):
        if step < stage['end']:
            return index, stage
    return len(config['stages']) - 1, config['stages'][-1]

def samples_before(step, config):
    result, start = 0, 0
    for stage in config['stages']:
        result += max(0, min(step, stage['end']) - start) * stage['micro'] * stage['accum'] * config['world_size']
        start = stage['end']
    return result

class RankIndices:
    def __init__(self, start, end, rank, config):
        self.start, self.end, self.rank, self.config = start, end, rank, config
        _, stage = stage_for(start, config)
        self.local = stage['micro'] * stage['accum']
        self.global_batch = self.local * config['world_size']
        if not 0 <= rank < config['world_size'] or not start < end <= stage['end']:
            raise ValueError('Invalid sampler range')
    def __iter__(self):
        base = samples_before(self.start, self.config)
        for index in range(self.end - self.start):
            left = base + index * self.global_batch + self.rank * self.local
            yield from range(left, left + self.local)
    def __len__(self):
        return (self.end - self.start) * self.local

class IndexedCrops:
    def __init__(self, pairs, subframes, patch, seed, config):
        self.pairs, self.subframes, self.patch, self.seed, self.config = pairs, subframes, patch, seed, config
        self.dataset = None
    def __len__(self):
        return samples_before(self.config['total_steps'], self.config)
    def __getitem__(self, index):
        if self.dataset is None:
            self.dataset = GoProTrainDataset(self.pairs, self.subframes, patch_size=self.patch, epoch_size=50000, sharp_ratio=.25, frame_parity='all')
        previous = random.getstate(), np.random.get_state(), torch.get_rng_state()
        seed = (int(self.seed) * 10000019 + int(index) * 1000003 + 63000019) % (2**63)
        try:
            random.seed(seed)
            np.random.seed(seed % (2**32))
            torch.random.default_generator.manual_seed(seed)
            self.dataset._ab_rng_seed = None
            result = self.dataset[index]
            return {key: torch.as_tensor(result[key]) for key in INPUT_KEYS}
        finally:
            random.setstate(previous[0])
            np.random.set_state(previous[1])
            torch.set_rng_state(previous[2])
