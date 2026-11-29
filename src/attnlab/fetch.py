"""Download the pinned models and dev datasets into the HuggingFace cache.

``python -m attnlab.fetch`` (``make fetch``) is the only step that needs the
network. Everything else (``make test``, ``make verify``, ``make eval``) runs
offline against exactly these revisions.
"""

from __future__ import annotations

import sys

from attnlab.config import EXPERIMENT_CONFIG
from attnlab.data import sample_split
from attnlab.models import load_track


def main() -> int:
    for track in EXPERIMENT_CONFIG.tracks:
        load_track(track.name)
        sample_split(track, "dev", 1, EXPERIMENT_CONFIG.partition_seed)
        print(f"cached {track.name}: {track.model}@{track.model_revision[:7]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
