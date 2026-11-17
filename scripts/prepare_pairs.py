import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from motionx.io import digest, write_json

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--blurry', required=True)
    parser.add_argument('--hq', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    blurry, hq = Path(args.blurry).resolve(), Path(args.hq).resolve()
    files = sorted(p for p in blurry.rglob('*') if p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.tif', '.tiff'))
    def pair(path):
        relative = path.relative_to(blurry)
        target = hq / relative
        if not target.is_file():
            raise ValueError('Missing exact relative-path counterpart: ' + str(relative))
        return dict(id=relative.as_posix(), blurry=str(path), hq=str(target), blurry_sha256=digest(path), hq_sha256=digest(target))
    with ThreadPoolExecutor(max_workers=16) as pool:
        rows = list(pool.map(pair, files))
    if not rows:
        raise ValueError('No image pairs found')
    write_json(args.output, dict(rows=rows))
    print(f'{len(rows)} exact-path pairs written')

if __name__ == '__main__':
    main()
