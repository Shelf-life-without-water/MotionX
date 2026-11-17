import ast
import io
from pathlib import Path
import re
import tokenize

ROOT = Path(__file__).resolve().parents[1]

def main():
    readme = (ROOT / 'README.md').read_text()
    if 'pickmoment' in readme.lower():
        raise ValueError('README naming constraint failed')
    forbidden = re.compile(r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|hf_[A-Za-z0-9]{30,}')
    count = 0
    for folder in ('motionx', 'scripts', 'tests', 'configs', 'docs', 'licenses'):
        for path in (ROOT / folder).rglob('*'):
            if not path.is_file() or '__pycache__' in path.parts or path.suffix == '.pyc':
                continue
            if path.stat().st_size > 5 * 1024**2 or path.suffix.lower() in ('.pt', '.pth', '.ckpt', '.safetensors', '.npy', '.npz', '.png', '.jpg', '.zip'):
                raise ValueError('Unexpected data/weight/large file: ' + str(path))
            text = path.read_text()
            if forbidden.search(text):
                raise ValueError('Potential credential in ' + str(path))
            if path.suffix == '.py':
                tree = ast.parse(text)
                if any(t.type == tokenize.COMMENT for t in tokenize.generate_tokens(io.StringIO(text).readline)):
                    raise ValueError('Code comment remains: ' + str(path))
                if any(ast.get_docstring(n) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))):
                    raise ValueError('Code docstring remains: ' + str(path))
                count += 1
    for required in ('LICENSE', 'NOTICE', 'licenses/UPSTREAM_LICENSE.txt', 'licenses/DISTS_LICENSE.txt'):
        if not (ROOT / required).is_file():
            raise ValueError('Missing licensing file')
    print(f'Release check passed: {count} Python files; no comments/docstrings, credentials, weights or data in source folders')

if __name__ == '__main__':
    main()
