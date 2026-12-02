"""Explicit large download on the recipient's machine; never auto-download."""
from pathlib import Path
import argparse
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True);p.add_argument('--download',action='store_true')
    a=p.parse_args()
    if not a.download:raise SystemExit('No download performed. Add --download to authorize the >18GB model download.')
    from huggingface_hub import snapshot_download
    path=Path(snapshot_download(repo_id='OraRL/Video-ORA-9B',
        revision='fc14c214ed1161ad05a7911740b0f6be89d1b6b9',local_dir=a.out))
    (path/'REVISION').write_text('fc14c214ed1161ad05a7911740b0f6be89d1b6b9\n')
    print(path)
if __name__=='__main__':main()
