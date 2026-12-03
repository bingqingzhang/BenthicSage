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
"""Request and answer text of the point-labelling task, shared by the task builder and inference.

A point request is one image: its points carry 0-1000 coordinates and reading-order numbers, and the answer is one
JSON object mapping every point number to a CATAMI label path.
"""

import json


SEPARATOR = " > "
# LLaMA-Factory replaces this placeholder with the vision tokens. No newline follows it, because the model's own
# chat template joins an image item and a text item without one.
IMAGE_PLACEHOLDER = "<image>"
INSTRUCTION = "Identify the seabed at each numbered point in this image."
COORDINATES = (
    "Coordinates are normalized to 0–1000: (0,0) is the top-left corner and (1000,1000) is the bottom-right corner."
)
REQUEST = 'Return one JSON object that maps every point number to its label path, with levels separated by " > ".'
# Answer budget of a point request: room for a full chain per point with some slack.
TOKENS_PER_POINT, TOKEN_MARGIN = 64, 256


def user_text(points):
    """The instruction and the numbered point list."""
    listing = "\n".join(f"{p['n']}: ({p['x']}, {p['y']})" for p in points)
    return f"{INSTRUCTION}\n{COORDINATES}\nPoints:\n{listing}\n{REQUEST}"


def with_image_newline(record):
    """The same sample for a model whose chat template puts a newline after the image (InternVL)."""
    human = record["conversations"][0]
    assert human["value"].startswith(IMAGE_PLACEHOLDER)
    value = IMAGE_PLACEHOLDER + "\n" + human["value"].removeprefix(IMAGE_PLACEHOLDER)
    return dict(record, conversations=[dict(human, value=value), record["conversations"][1]])


def point_answer_budget(n):
    return n * TOKENS_PER_POINT + TOKEN_MARGIN


def path_text(taxonomy, code):
    return SEPARATOR.join(taxonomy.chain(code)[1:])


def answer_text(points, label):
    """Single-line JSON keyed by point number in order; ``label`` maps a point to its path text."""
    return json.dumps({str(p["n"]): label(p) for p in points}, ensure_ascii=False)
