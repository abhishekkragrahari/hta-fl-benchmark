"""Run one configuration and write results/<out-dir>/<run_name>.json.

    python experiments/run_experiment.py --dataset dermamnist --aggregator hta \
        --attack labelflip --malicious-fraction 0.2 --n-hospitals 10
"""

from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from medfl.config import build_parser, config_from_args  # noqa: E402
from medfl.server import FederatedSimulator              # noqa: E402
from medfl.utils import save_json                        # noqa: E402


def main() -> int:
    args = build_parser().parse_args()
    cfg = config_from_args(args)
    if not os.path.isabs(cfg.data_root):
        cfg.data_root = os.path.join(ROOT, cfg.data_root)

    out_dir = args.out_dir if os.path.isabs(args.out_dir) else os.path.join(ROOT, args.out_dir)
    path = os.path.join(out_dir, cfg.run_name() + ".json")
    if os.path.exists(path):
        print("exists, skipping:", os.path.relpath(path, ROOT))
        return 0

    t0 = time.perf_counter()
    print(f"running {cfg.run_name()}")
    sim = FederatedSimulator(cfg)
    result = sim.run()
    save_json(path, result)

    f = result["final"]
    print(f"  acc={f.get('accuracy', 0):.4f} bal_acc={f.get('balanced_accuracy', 0):.4f} "
          f"f1={f.get('f1_macro', 0):.4f} asr={f.get('asr', 0):.4f} "
          f"[{time.perf_counter() - t0:.0f}s] -> {os.path.relpath(path, ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
