"""Resume and verify the official checkpoint used for the baseline comparison."""
import hashlib
import json
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor

import requests

REVISION = '765f09adbce63ae201dfa451256fbbc419919450'
NAME = 'MaskCLIP_sd15_20241108_09_14_22.pth'
ROOT = Path('data/weights/maskclip')


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    meta = requests.get('https://huggingface.co/api/models/nebula/MaskCLIP-weights/revision/' + REVISION + '?blobs=true', timeout=60)
    meta.raise_for_status()
    item = next(x for x in meta.json()['siblings'] if x['rfilename'] == NAME)
    size, sha = item['size'], item['lfs']['sha256']
    target, partial = ROOT / NAME, ROOT / NAME.replace('.pth', '.part')
    if not target.exists() and not partial.exists():
        segments=16
        # Preserve earlier four-part progress while opening smaller parallel ranges.
        for i in range(segments):
            path=ROOT/(NAME+f'.segment{i}')
            if path.exists():
                continue
            start,end=i*size//segments,(i+1)*size//segments
            old_index=i//4
            old=ROOT/(NAME+f'.chunk{old_index}')
            old_start=old_index*size//4
            available=min(end-start,max(0,(old.stat().st_size if old.exists() else 0)-(start-old_start)))
            if available:
                with old.open('rb') as src,path.open('wb') as dest:
                    src.seek(start-old_start)
                    dest.write(src.read(available))
        def chunk(index):
            start, end = index*size//segments, (index+1)*size//segments-1
            path = ROOT / (NAME+f'.segment{index}')
            for attempt in range(12):
                have = path.stat().st_size if path.exists() else 0
                offset = start+have
                if offset == end+1:
                    return path
                try:
                    url = f'https://huggingface.co/nebula/MaskCLIP-weights/resolve/{REVISION}/{NAME}?chunk={index}&offset={offset}'
                    with requests.get(url,headers={'Range':f'bytes={offset}-{end}'},stream=True,timeout=(30,120)) as r:
                        r.raise_for_status()
                        if not r.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                            raise ValueError('Invalid chunk range')
                        with path.open('ab' if have else 'wb') as f:
                            last = time.monotonic()
                            for b in r.iter_content(1048576):
                                f.write(b)
                                if time.monotonic()-last > 20:
                                    print('Chunk',index,round(f.tell()/1e6),'MB',flush=True)
                                    last=time.monotonic()
                    if path.stat().st_size != end-start+1:
                        raise ValueError('Incomplete chunk')
                except (requests.RequestException,ValueError) as exc:
                    print('Chunk',index,'retry',attempt+1,type(exc).__name__,flush=True)
                    time.sleep(2)
            raise RuntimeError(f'Incomplete chunk {index}')
        with ThreadPoolExecutor(segments) as pool:
            paths=list(pool.map(chunk,range(segments)))
        with partial.open('wb') as f:
            for path in paths:
                with path.open('rb') as src:
                    while b:=src.read(4194304):
                        f.write(b)
    for attempt in range(12):
        if target.exists():
            break
        offset = partial.stat().st_size if partial.exists() else 0
        if offset == size:
            partial.replace(target)
            break
        try:
            url = f'https://huggingface.co/nebula/MaskCLIP-weights/resolve/{REVISION}/{NAME}?offset={offset}'
            with requests.get(url, headers={'Range': f'bytes={offset}-'}, stream=True, timeout=(30, 120)) as r:
                r.raise_for_status()
                if offset and not r.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                    raise ValueError('Server did not honor resume offset')
                last = time.monotonic()
                with partial.open('ab' if offset else 'wb') as f:
                    for chunk in r.iter_content(1048576):
                        f.write(chunk)
                        if time.monotonic()-last > 20:
                            print(round(f.tell()/1e6), '/', round(size/1e6), 'MB', flush=True)
                            last = time.monotonic()
            if partial.stat().st_size == size:
                partial.replace(target)
        except (requests.RequestException, ValueError) as exc:
            print('Resume attempt', attempt+1, type(exc).__name__, flush=True)
            time.sleep(2)
    if not target.exists():
        raise RuntimeError('Checkpoint download incomplete; partial retained')
    actual = hashlib.file_digest(target.open('rb'), 'sha256').hexdigest()
    if actual != sha or target.stat().st_size != size:
        raise ValueError('Checkpoint checksum mismatch')
    (ROOT / 'provenance.json').write_text(json.dumps(dict(repository='nebula/MaskCLIP-weights', revision=REVISION,
        filename=NAME, bytes=size, sha256=sha), indent=2))
    # Discard only our verified download fragments after the complete file is safe.
    for suffix,count in [('segment',16),('chunk',4)]:
        for i in range(count):
            fragment=ROOT/(NAME+f'.{suffix}{i}')
            if fragment.exists():
                assert fragment.resolve().parent == ROOT.resolve()
                fragment.unlink()
    print('Checkpoint SHA-256 verified', sha, flush=True)


if __name__ == '__main__':
    main()
