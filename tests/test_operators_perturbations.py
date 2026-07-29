"""build_prompt()のperturbations引数(forge_meta_prompt用フック)の配線検証。
既定(None/省略)で出力・rng消費量が完全不変であること、リストを渡すとそちらが使われる
ことを確認する。"""
from __future__ import annotations

import random

from forge.operators import PERTURBATIONS, build_prompt


class _Problem:
    DESCRIPTION = "テスト問題"


def test_perturbations_none_matches_omitted_argument():
    p_omitted = build_prompt(_Problem(), [], "", random.Random(1))
    p_none = build_prompt(_Problem(), [], "", random.Random(1), perturbations=None)
    assert p_omitted == p_none
    # 変更前の出力形式(Instruction:行にPERTURBATIONSのいずれかを含む)を維持。
    assert any(f"Instruction: {text}" in p_omitted for text in PERTURBATIONS)


def test_perturbations_injection_overrides_instruction_line():
    custom = ["CUSTOM MARKER XYZ"]
    p = build_prompt(_Problem(), [], "", random.Random(1), perturbations=custom)
    assert "Instruction: CUSTOM MARKER XYZ" in p
    assert not any(f"Instruction: {text}" in p for text in PERTURBATIONS)


def test_rng_consumption_identical_for_none_and_list():
    # rng.choice()の内部消費量(_randbelowが要求するビット数)はリストの要素数だけで
    # 決まり中身には依存しない。PERTURBATIONSと同じ長さ(6)のリストを渡せば、
    # 同一seedで後続のrng.random()値が一致することを確認する。
    assert len(PERTURBATIONS) == 6
    rng_none = random.Random(42)
    build_prompt(_Problem(), [], "", rng_none, perturbations=None)
    after_none = rng_none.random()

    rng_list = random.Random(42)
    build_prompt(_Problem(), [], "", rng_list,
                 perturbations=["opt1", "opt2", "opt3", "opt4", "opt5", "opt6"])
    after_list = rng_list.random()

    assert after_none == after_list
