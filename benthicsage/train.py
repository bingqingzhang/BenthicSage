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
"""Fine-tuning and LoRA merging through LLaMA-Factory.

LLaMA-Factory is used unmodified, as a pinned dependency. This entry point only registers the one chat template it
lacks, ``intern_vl_nosystem``: LLaMA-Factory's ``intern_vl`` template without its default system prompt, which the
InternVL3.5 Hugging Face chat template does not add. Then it runs LLaMA-Factory's own training or export.

    torchrun --nproc_per_node 2 -m benthicsage.train train configs/train/vlb_q35_9b.yaml
    python -m benthicsage.train export configs/merge/vlb_q35_9b.yaml

Extra ``key=value`` arguments after the config override it, as with ``llamafactory-cli``.
"""

import sys


def register_templates():
    from llamafactory.data.formatter import EmptyFormatter, StringFormatter
    from llamafactory.data.mm_plugin import get_mm_plugin
    from llamafactory.data.template import TEMPLATES, register_template

    if "intern_vl_nosystem" in TEMPLATES:
        return
    # Adapted from LLaMA-Factory's "intern_vl" template (Apache-2.0); only the default system prompt is removed.
    register_template(
        name="intern_vl_nosystem",
        format_user=StringFormatter(slots=["<|im_start|>user\n{{content}}<|im_end|>\n<|im_start|>assistant\n"]),
        format_assistant=StringFormatter(slots=["{{content}}<|im_end|>\n"]),
        format_system=StringFormatter(slots=["<|im_start|>system\n{{content}}<|im_end|>\n"]),
        format_prefix=EmptyFormatter(slots=[{"bos_token"}]),
        stop_words=["<|im_end|>"],
        mm_plugin=get_mm_plugin(name="intern_vl", image_token="<image>", video_token="<video>"),
    )


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("train", "export"):
        raise SystemExit(__doc__)
    command = sys.argv.pop(1)  # LLaMA-Factory reads the config path from sys.argv[1]
    register_templates()
    from llamafactory.train.tuner import export_model, run_exp

    run_exp() if command == "train" else export_model()


if __name__ == "__main__":
    main()
