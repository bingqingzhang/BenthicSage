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
"""The CATAMI v1.4 taxonomy and the evaluation levels built on it.

Labels are looked up by their full path from the root, never by leaf name, so repeated leaves such as "Colonial"
stay distinct. Chains start with the "CATAMI" wrapper node.
"""

import json
import re
from collections import defaultdict
from pathlib import Path


MAJOR_SUBSTRATE = (
    ("Physical", "Substrate", "Consolidated (hard)"),
    ("Physical", "Substrate", "Unconsolidated (soft)"),
)


def normalize(value):
    return " ".join(value.casefold().split())


def split_chain(value):
    # Do not split the > inside "Waves (>10cm height)".
    return re.split(r"\s+>\s+", value.strip())


class Taxonomy:
    def __init__(self, nodes):
        self.nodes = nodes
        self.by_code = {n["code"]: n for n in nodes}
        self.by_key = {tuple(map(normalize, n["chain"])): n for n in nodes}
        if len(self.by_code) != len(nodes) or len(self.by_key) != len(nodes):
            raise ValueError("Taxonomy codes and chains must be unique")
        self.children = defaultdict(list)
        for node in nodes:
            if node["parent"] is not None:
                self.children[node["parent"]].append(node["code"])
        self._lineage = {}

    def code(self, *names):
        """Look up a node by its chain below the CATAMI wrapper, such as ("Biota", "Sponges")."""
        return self.by_key[("catami", *map(normalize, names))]["code"]

    def chain(self, code):
        return tuple(self.by_code[code]["chain"])

    def depth(self, code):
        return len(self.by_code[code]["chain"]) - 1

    def lineage(self, code):
        """Codes from the top-level node down to ``code`` inclusive."""
        if code not in self._lineage:
            parent = self.by_code[code]["parent"]
            self._lineage[code] = (*self.lineage(parent), code) if parent else (code,)
        return self._lineage[code]

    def is_ancestor(self, ancestor, code):
        return ancestor != code and ancestor in self.lineage(code)


def load_taxonomy(path):
    return Taxonomy(json.loads(Path(path).read_text(encoding="utf-8")))


def point_xy(annotation):
    """Normalized 0-1 coordinates of a raw BenthicNet point at source precision, or None when absent or out of range."""
    coordinates = annotation.get("coordinates") or {}
    x, y = coordinates.get("x_normalized"), coordinates.get("y_normalized")
    if x is None or y is None:
        xy = coordinates.get("point_1000")
        if xy is None or len(xy) != 2:
            return None
        x, y = xy[0] / 1000, xy[1] / 1000
    if not (0 <= x <= 1 and 0 <= y <= 1):
        return None
    return round(x, 6), round(y, 6)


def site_key(row):
    return f"{row['dataset']}/{row['site']}"


def site_split(rows):
    """Map record_id to train / val / test_site_disjoint / test_shared.

    A test site is shared when any train or val image, annotated or not, comes from it.
    """
    seen = {site_key(r) for r in rows if r["split"] in ("train", "val")}
    return {
        r["record_id"]: r["split"]
        if r["split"] != "test"
        else "test_shared"
        if site_key(r) in seen
        else "test_site_disjoint"
        for r in rows
    }


def major_level(taxonomy):
    """Major evaluation level: first-level Biota taxa plus hard / soft substrate."""
    biota = taxonomy.code("Biota")
    return frozenset([*taxonomy.children[biota], *(taxonomy.code(*chain) for chain in MAJOR_SUBSTRATE)])


def project(taxonomy, code, level_codes):
    """The unique ancestor-or-self of ``code`` in ``level_codes``; None when the label is coarser."""
    hits = [c for c in taxonomy.lineage(code) if c in level_codes]
    if len(hits) > 1:
        raise ValueError(f"Evaluation level is nested along {taxonomy.chain(code)}")
    return hits[0] if hits else None


def load_levels(path):
    """The frozen evaluation levels: ``major`` and the BenthicNet fine level (``benthicnet``)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        ("major" if key == "major" else key.removeprefix("fine_")): frozenset(r["code"] for r in rows)
        for key, rows in data.items()
    }


def load_macro(path, fine_level="benthicnet"):
    """The frozen class sets that macro-F1 averages over, per level."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))[fine_level]
    return {name: frozenset(r["code"] for r in rows) for name, rows in data.items()}
