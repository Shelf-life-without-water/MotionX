import hashlib
import json
import os
from pathlib import Path
import uuid

RELEASE_SHA256 = 'cab309799a50f69c0f3f50ad5ce1a50898debbd82544ff71bcb24fc6dd5c2598'
DISTS_SHA256 = 'f5e65c96230b7f6ca995691647d482237e4cab8a50c5c4a5784f219ef0748218'

def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            value.update(block)
    return value.hexdigest()

def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text())

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temp.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)

def rows(path):
    path = Path(path)
    if path.suffix == '.jsonl':
        values = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:
        values = read_json(path)
        if isinstance(values, dict):
            values = values['rows']
    ids = [item['id'] for item in values]
    if not values or len(set(ids)) != len(ids):
        raise ValueError('Manifest must contain unique nonempty image IDs')
    for item in values:
        if not isinstance(item['id'], str) or not item['id'] or not item.get('blurry'):
            raise ValueError('Each image needs an ID and a blurry path')
    return values

def image_read(path):
    import cv2
    import numpy as np
    value = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if value is None or value.ndim != 3 or value.shape[-1] != 3 or value.dtype not in (np.uint8, np.uint16):
        raise ValueError('Expected an RGB uint8/uint16 image: ' + str(path))
    scale = 65535 if value.dtype == np.uint16 else 255
    return value[..., ::-1].astype(np.float32) / scale

def image_write(path, value):
    import cv2
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + '.' + uuid.uuid4().hex + '.png')
    if not np.isfinite(value).all():
        raise ValueError('Nonfinite image output')
    pixels = (value.clip(0, 1) * 255).round().astype(np.uint8)[..., ::-1]
    if not cv2.imwrite(str(temp), pixels):
        raise OSError('PNG encoding failed')
    os.replace(temp, path)
