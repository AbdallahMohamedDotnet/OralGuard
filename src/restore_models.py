"""Reassemble the original Keras and KNN files without loading model code."""
import hashlib
from pathlib import Path


def restore() -> None:
    parts = Path('models/parts')
    for line in (parts / 'SHA256SUMS').read_text().splitlines():
        digest, filename = line.split()
        target = Path(filename)
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                raise FileExistsError(f'Preserving modified {target}. Move it before restoring.')
            continue
        data = b''.join(p.read_bytes() for p in sorted(parts.glob(target.name + '.[0-9][0-9]')))
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'Incomplete or damaged parts for {target}')
        with target.open('xb') as output:
            output.write(data)
        print(f'Verified and restored {target}')


if __name__ == '__main__':
    restore()
