# Copyright 2026 The BenthicSage Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Fetch the NOAA coral-bleaching patches of Benthic-VLBench from NOAA's own release and check every file.

The patches are not redistributed with the dataset. They come from the Hugging Face dataset of NOAA Fisheries
(NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset) at the revision listed in noaa_patches.csv, and each one is checked
against its sha256 there.

    python scripts/download_noaa.py        # BENTHIC_VLBENCH_ROOT points at the dataset folder
"""

import csv
import hashlib
import os
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    root = Path(os.environ["BENTHIC_VLBENCH_ROOT"])
    listing = (root / "noaa_patches.csv").read_text(encoding="utf-8").splitlines()
    repo, revision = listing[0].split("Hugging Face dataset ", 1)[1].split(", revision ")
    rows = list(csv.DictReader(line for line in listing if not line.startswith("#")))
    target = root / "NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset"
    snapshot_download(repo, repo_type="dataset", revision=revision, local_dir=target, allow_patterns=["*/CORAL*/*"])
    bad = [
        r["repo_path"]
        for r in rows
        if hashlib.sha256((target / r["repo_path"]).read_bytes()).hexdigest() != r["sha256"]
    ]
    if bad:
        raise SystemExit(f"{len(bad)} patches do not match their sha256, e.g. {bad[:3]}")
    print(f"all {len(rows)} NOAA patches present and verified in {target}")


if __name__ == "__main__":
    main()
