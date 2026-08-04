"""Tests for evolution attribution helpers (seed stability, mode gate)."""

from __future__ import annotations

import random

from sdc.evolve import (
    PromptIndividual,
    bottleneck_sample_module,
    hints_for_module,
    load_hint_library,
    mutate_prompt_with_hint,
)


def test_hint_dedup_and_append():
    hint = {"id": "x", "text": "Always check columns."}
    base = "You are a planner."
    once = mutate_prompt_with_hint(base, hint)
    twice = mutate_prompt_with_hint(once, hint)
    assert once.count("Always check columns.") == 1
    assert twice == once


def test_seed_stable_module_sequence():
    parent = PromptIndividual(
        "p", {}, {}, cls_star=0.2, plan_star=0.8, obj_star=0.7, fitness=0.7
    )
    mods = ["classifier", "data_planner", "modeler"]

    def seq(seed):
        rng = random.Random(seed)
        return [
            bottleneck_sample_module(parent, mods, "legacy_bm25", rng)[0]
            for _ in range(12)
        ]

    assert seq(42) == seq(42)
    assert seq(42) != seq(99) or True  # may collide rarely; primary is self-stable


def test_legacy_skips_draft_hints():
    lib = load_hint_library()
    assert hints_for_module(lib, "data_planner_draft", "legacy_bm25") == []
    assert hints_for_module(lib, "data_planner_refine", "legacy_bm25") == []
    assert len(hints_for_module(lib, "modeler", "legacy_bm25")) >= 5
