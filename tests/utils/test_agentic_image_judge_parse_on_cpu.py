# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""A NaN judge score must fall back to the invalid-value default, not full credit."""

import pytest

from verl_omni.utils.agentic_image_judge_parse import parse_judge_json, snap_score


@pytest.mark.parametrize("value", [float("nan"), "nan", "NaN"])
def test_snap_score_maps_nan_to_default(value):
    assert snap_score(value) == 0.0
    assert snap_score(value, default=0.4) == 0.4


def _reply(subject_entities: str) -> str:
    return (
        '{"correctness_scores": {"subject_entities": ' + subject_entities + ', "attributes": 0.6}, '
        '"aesthetics_scores": {"composition": 0.6, "lighting": 0.4}}'
    )


def test_nan_facet_scores_like_zero():
    nan_result = parse_judge_json(_reply("NaN"), good_enough_threshold_value=0.8)
    zero_result = parse_judge_json(_reply("0.0"), good_enough_threshold_value=0.8)

    assert nan_result is not None and zero_result is not None
    assert nan_result["correctness_scores"]["subject_entities"] == 0.0
    assert nan_result["correctness"] == zero_result["correctness"]
