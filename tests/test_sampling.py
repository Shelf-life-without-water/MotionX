import json
from pathlib import Path
import unittest
from motionx.training_data import RankIndices, samples_before, stage_for

CONFIG = json.loads((Path(__file__).resolve().parents[1] / 'configs/motionx_15k.json').read_text())

class SamplingTests(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(samples_before(3750, CONFIG), 480000)
        self.assertEqual(samples_before(7500, CONFIG), 720000)
        self.assertEqual(samples_before(12500, CONFIG), 880000)
        self.assertEqual(samples_before(15000, CONFIG), 960000)
    def test_rank_partition(self):
        for start in (0, 3749, 3750, 7499, 7500, 14999):
            values = [list(RankIndices(start, start + 1, rank, CONFIG)) for rank in range(8)]
            all_values = [value for group in values for value in group]
            self.assertEqual(len(all_values), len(set(all_values)))
            self.assertEqual(sorted(all_values), list(range(samples_before(start, CONFIG), samples_before(start + 1, CONFIG))))
    def test_resume_stream(self):
        full = list(RankIndices(0, 20, 3, CONFIG))
        resumed = list(RankIndices(7, 20, 3, CONFIG))
        self.assertEqual(full[7 * 16:], resumed)
    def test_stage_boundaries(self):
        self.assertEqual(stage_for(3750, CONFIG)[0], 1)
        self.assertEqual(stage_for(7500, CONFIG)[0], 2)

if __name__ == '__main__':
    unittest.main()
