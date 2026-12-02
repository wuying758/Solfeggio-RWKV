#!/usr/bin/env python3
"""Serve rhythm candidate scores, audio and persistent human reviews on localhost."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'source'))
from solfege.review.server import ReviewServer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, default=ROOT/'runs/rhythm-candidates-v041')
    parser.add_argument('--port', type=int, default=8766)
    args = parser.parse_args()
    with ReviewServer(args.batch, args.port) as server:
        print(f'审核页面：http://localhost:{server.server_address[1]}', flush=True)
        print(f'保存位置：{server.store.csv_path}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
