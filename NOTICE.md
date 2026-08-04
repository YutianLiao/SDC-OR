SDC-OR — Third-Party and Vendor Notices
=========================================

This repository includes material from external projects for reproducibility.
Unless stated otherwise, the **SDC-OR application code** (under `sdc/`) is
licensed under the MIT License (see LICENSE).

Vendor Code (Reproduction Use Only)
-----------------------------------

The following files in `vendor/` are copied from the
[LEAN-LLM-OPT](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5329027)
reference implementation for experiment logging and scoring compatibility.

| File | Purpose |
|------|---------|
| `vendor/leanopt_exp.py` | LLM factory, token/cost tracking, RunLogger |
| `vendor/score_runs.py` | Isolated Gurobi execution and objective scoring |
| `vendor/exp_config_base.yaml` | Minimal config skeleton merged at runtime |

**These vendor files are included solely to reproduce and compare against the
original LEAN-LLM-OPT benchmark pipeline. Copyright remains with the original
project authors. Do not treat them as MIT-licensed without explicit permission
from the upstream authors.**

If you redistribute this repository, retain this NOTICE and cite the original paper.

Benchmark Data
--------------

The directory `Test_Dataset/Large-scale-or/` contains the **Large-Scale-OR**
101-instance benchmark distributed with LEAN-LLM-OPT, including CSV files and
ground-truth labels. Use it for academic reproduction and citation; do not
assume unrestricted commercial redistribution without checking upstream terms.

Recommended citation for the baseline framework:

> LEAN-LLM-OPT: LLM for Large-Scale Optimization Model Auto-Formulation  
> https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5329027

Upstream Repository Reference
-----------------------------

Original code base (unchanged sibling copy may exist separately):

- LEAN-LLM-OPT academic repository (Large-Scale-OR notebooks and utilities)

SDC-OR is an independent fork focused on **Schema-Driven Codegen** experiments
(ablation experiments) and does not modify the upstream repository when installed side-by-side.