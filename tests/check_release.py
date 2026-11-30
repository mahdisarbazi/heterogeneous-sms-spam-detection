"""Verify all distributed release files; no research data or packages needed."""
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'RELEASE_SHA256SUMS.txt'


def main():
    if not __debug__:
        raise RuntimeError('Run verification without Python -O.')
    seen = set()
    for line in MANIFEST.read_text(encoding='utf-8').splitlines():
        digest, name = line.split('  ', 1)
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts or name in seen:
            raise ValueError(f'Unsafe or duplicate release path: {name}')
        if not re.fullmatch(r'[a-f0-9]{64}', digest):
            raise ValueError(f'Invalid digest: {name}')
        path = ROOT / relative
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise ValueError(f'Invalid release path: {name}')
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f'Release file differs: {name}')
        seen.add(name)
    for directory in ('src', 'config', 'reference_results'):
        for path in (ROOT / directory).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
                if path.relative_to(ROOT).as_posix() not in seen:
                    raise RuntimeError(f'Unlisted reference file: {path.relative_to(ROOT)}')
    print(f'PASS: {len(seen)} distributed files match the release manifest.')
    print('Checks integrity, not authorship or independent reproduction; verify against the published release tag.')


if __name__ == '__main__':
    main()
