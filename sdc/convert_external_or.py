"""Convert IndustryOR + OR-Space Build into Large-Scale-OR style tables/CSVs."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

INDUSTRYOR_HF_JSON = (
    "https://huggingface.co/datasets/CardinalOperations/IndustryOR/"
    "resolve/main/IndustryOR.json"
)
ORSPACE_REPO = "Chenyu-Zhou/OR-Space"

STANDARD_COLS = [
    "Type by size",
    "Token",
    "Problem Type",
    "Query",
    "Dataset_address",
    "Label-objective",
    "Label-model",
    "source",
    "source_instance_id",
    "extraction_status",
    "type_method",
    "type_evidence",
]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _download(url: str, dest: Path, timeout: int = 120, retries: int = 5) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "sdc-or-converter/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                dest.write_bytes(resp.read())
            return dest
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(min(2 ** attempt, 20))
    assert last_err is not None
    raise last_err


def _estimate_tokens(text: str) -> int:
    # Rough o200k-ish estimate: ~4 chars / token for English-heavy OR text.
    return max(1, int(round(len(text) / 4)))


def _size_bucket(n_rows_hint: int, token: int) -> str:
    if n_rows_hint >= 100 or token >= 2500:
        return "L"
    if n_rows_hint >= 20 or token >= 800:
        return "M"
    return "S"


def _safe_float(x: Any) -> Optional[float]:
    try:
        return float(str(x).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _rel(path: Path, root: Path) -> str:
    return str(path.resolve().relative_to(root.resolve())).replace("\\", "/")


# --------------------------------------------------------------------------- #
# Taxonomy resolver (rules_v1)
# --------------------------------------------------------------------------- #


def resolve_problem_type(
    query: str,
    csv_paths: Sequence[Path],
    *,
    columns: Optional[Sequence[str]] = None,
) -> Tuple[str, str]:
    """Return (problem_type, evidence) using deterministic keyword/column rules."""
    text = (query or "").lower()
    cols = [str(c).lower() for c in (columns or [])]
    names = " ".join(p.name.lower() for p in csv_paths)
    blob = " ".join([text, names, " ".join(cols)])

    evidence: List[str] = []

    def hit(*needles: str) -> bool:
        found = [n for n in needles if n in blob]
        if found:
            evidence.extend(found)
            return True
        return False

    # Priority order from the plan.
    if hit(
        "transport", "shipping", "distribution center", "customer demand",
        "supply_capacity", "transportation_cost", "warehouse to customer",
        "from each source", "to each destination",
    ) and hit("demand", "supply", "capacity", "cost"):
        return "TP", ",".join(dict.fromkeys(evidence))

    if hit(
        "assign", "assignment", "one-to-one", "bijection", "manager", "project",
        "worker to task", "agent", "task",
    ) and hit("cost", "assign", "project", "task", "manager"):
        return "AP", ",".join(dict.fromkeys(evidence))

    if hit(
        "facility location", "open a facility", "warehouse location",
        "fixed cost", "open warehouse", "uncapacitated", "uflp",
    ):
        return "FLP", ",".join(dict.fromkeys(evidence))

    if hit(
        "revenue", "initial inventory", "network revenue", "accept demand",
        "sales horizon", "no replenishment",
    ) and hit("demand", "inventory", "revenue", "profit"):
        return "NRM", ",".join(dict.fromkeys(evidence))

    if hit(
        "resource allocation", "knapsack", "weight limit", "budget constraint",
        "resource_use", "capacity.csv",
    ) and hit("value", "profit", "weight", "capacity", "budget", "resource"):
        # Prefer RA for shared resource / knapsack-like.
        if hit("knapsack", "weight", "items"):
            return "Others -Knapsack", ",".join(dict.fromkeys(evidence))
        return "RA", ",".join(dict.fromkeys(evidence))

    if hit("cutting", "cut", "steel bar", "raw material", "waste"):
        return "Others -Cutting stock", ",".join(dict.fromkeys(evidence))
    if hit("schedule", "scheduling", "shift", "workforce", "machine"):
        return "Others -Scheduling", ",".join(dict.fromkeys(evidence))
    if hit("production planning", "produce", "period", "inventory balance"):
        return "Others -Production planning", ",".join(dict.fromkeys(evidence))
    if hit("flow", "network flow", "min-cost flow", "minimum cost flow"):
        return "Others -Network flow", ",".join(dict.fromkeys(evidence))
    if hit("diet", "nutrition"):
        return "Others -Diet problem", ",".join(dict.fromkeys(evidence))
    if hit("traveling salesman", "tsp", "tour"):
        return "Others -Traveling Salesman Problem", ",".join(dict.fromkeys(evidence))

    return "Others -Generic", "fallback"


# --------------------------------------------------------------------------- #
# IndustryOR markdown / prose extraction
# --------------------------------------------------------------------------- #


_MD_TABLE_RE = re.compile(
    r"(?:^|\n)((?:\|[^\n]*\|\n)+)",
    re.MULTILINE,
)


def _parse_markdown_table(block: str) -> Optional[pd.DataFrame]:
    lines = [ln.strip() for ln in block.strip().splitlines() if ln.strip()]
    if len(lines) < 2:
        return None
    # Drop separator rows like |---|---|
    rows = []
    for ln in lines:
        if re.match(r"^\|?\s*:?-{3,}", ln.replace("|", " ").strip()) or set(ln.replace("|", "").strip()) <= set("-: "):
            continue
        cells = [c.strip() for c in ln.strip("|").split("|")]
        rows.append(cells)
    if len(rows) < 2:
        return None
    header = rows[0]
    body = rows[1:]
    width = len(header)
    body = [r + [""] * (width - len(r)) if len(r) < width else r[:width] for r in body]
    try:
        return pd.DataFrame(body, columns=header)
    except Exception:  # noqa: BLE001
        return None


def extract_industryor_tables(question: str) -> Tuple[str, List[pd.DataFrame], str]:
    """Return rewritten query (without table bodies), tables, extraction_status."""
    tables: List[pd.DataFrame] = []
    rewritten = question
    for m in list(_MD_TABLE_RE.finditer(question)):
        df = _parse_markdown_table(m.group(1))
        if df is None or df.empty:
            continue
        tables.append(df)
        # Replace table block with a placeholder that will be rewritten with filename later.
        rewritten = rewritten.replace(m.group(1), f"\n[TABLE_PLACEHOLDER_{len(tables)-1}]\n")

    # Also catch "Table X" captions left behind; placeholders filled after CSV write.
    if tables:
        status = "ok"
    else:
        # Try to pull simple key-value style numbers into params.csv
        pairs = re.findall(
            r"([A-Za-z][A-Za-z0-9_\- ]{2,40}?)\s*[:=]\s*(-?\d+(?:\.\d+)?)",
            question,
        )
        if len(pairs) >= 3:
            df = pd.DataFrame(pairs, columns=["Parameter", "Value"])
            tables.append(df)
            status = "partial"
            rewritten = (
                rewritten.rstrip()
                + "\n\nNumeric parameters are provided in [TABLE_PLACEHOLDER_0].\n"
            )
        else:
            status = "prose_only"
    return rewritten, tables, status


def convert_industryor(
    repo_root: Path,
    *,
    source_json: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    out_dir = repo_root / "Test_Dataset" / "IndustryOR"
    inst_root = out_dir / "instances"
    cache = cache_dir or (repo_root / ".cache" / "sdc-or" / "industryor")
    cache.mkdir(parents=True, exist_ok=True)

    if source_json and source_json.is_file():
        raw = json.loads(source_json.read_text(encoding="utf-8"))
    else:
        local = _download(INDUSTRYOR_HF_JSON, cache / "IndustryOR.json")
        raw = json.loads(local.read_text(encoding="utf-8"))

    rows: List[dict] = []
    audit: List[dict] = []
    type_counter: Counter = Counter()
    status_counter: Counter = Counter()

    if inst_root.exists():
        shutil.rmtree(inst_root)
    inst_root.mkdir(parents=True, exist_ok=True)

    for item in raw:
        sid = str(item.get("id", len(rows) + 1))
        iid = f"IOR{int(sid):03d}" if sid.isdigit() else f"IOR_{sid}"
        q = str(item.get("en_question", ""))
        ans = _safe_float(item.get("en_answer"))
        difficulty = str(item.get("difficulty", ""))

        rewritten, tables, status = extract_industryor_tables(q)
        inst_dir = inst_root / iid
        inst_dir.mkdir(parents=True, exist_ok=True)
        csv_paths: List[Path] = []
        all_cols: List[str] = []
        for ti, tdf in enumerate(tables):
            # Prefer semantic names for first table when it looks like demand/params.
            name = f"table_{ti}.csv" if status == "ok" else ("params.csv" if ti == 0 else f"table_{ti}.csv")
            p = inst_dir / name
            _write_csv(tdf, p)
            csv_paths.append(p)
            all_cols.extend(list(tdf.columns))
            rewritten = rewritten.replace(
                f"[TABLE_PLACEHOLDER_{ti}]",
                f"the data file `{name}`",
            )

        # Clean leftover placeholders
        rewritten = re.sub(r"\[TABLE_PLACEHOLDER_\d+\]", "the associated CSV data files", rewritten)
        if csv_paths:
            rewritten = rewritten.rstrip() + (
                "\n\nPlease use pandas.read_csv on the Dataset_address files; "
                "do not invent numeric coefficients.\n"
            )

        ptype, evidence = resolve_problem_type(rewritten, csv_paths, columns=all_cols)
        token = _estimate_tokens(rewritten)
        n_hint = max((len(t) for t in tables), default=0)
        addr = "\n".join(_rel(p, repo_root) for p in csv_paths)

        row = {
            "Type by size": _size_bucket(n_hint, token),
            "Token": token,
            "Problem Type": ptype,
            "Query": rewritten,
            "Dataset_address": addr,
            "Label-objective": ans if ans is not None else item.get("en_answer"),
            "Label-model": "",
            "source": "industry_or",
            "source_instance_id": sid,
            "extraction_status": status,
            "type_method": "rules_v1",
            "type_evidence": evidence,
            "difficulty": difficulty,
        }
        rows.append(row)
        type_counter[ptype] += 1
        status_counter[status] += 1
        audit.append(
            {
                "source": "industry_or",
                "source_instance_id": sid,
                "instance_key": iid,
                "problem_type": ptype,
                "type_evidence": evidence,
                "extraction_status": status,
                "n_csv": len(csv_paths),
                "query_preview": rewritten[:240].replace("\n", " "),
            }
        )

    df = pd.DataFrame(rows)
    # Keep only standard + difficulty helper
    keep = [c for c in STANDARD_COLS if c in df.columns]
    if "difficulty" in df.columns:
        keep.append("difficulty")
    df = df[keep]
    out_csv = out_dir / "IndustryOR-100.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    audit_df = pd.DataFrame(audit)
    audit_df.to_csv(out_dir / "type_audit.csv", index=False)
    report = {
        "n": len(df),
        "out_csv": _rel(out_csv, repo_root),
        "extraction_status": dict(status_counter),
        "problem_type": dict(type_counter),
        "n_with_csv": int((df["Dataset_address"].astype(str).str.len() > 0).sum()),
    }
    (out_dir / "conversion_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return df, report


# --------------------------------------------------------------------------- #
# OR-Space Build
# --------------------------------------------------------------------------- #


def _ensure_orspace_snapshot(cache: Path) -> Path:
    """Download OR-Space Build subset into cache via huggingface_hub snapshot."""
    snap = cache / "snapshot"
    marker = snap / ".sdc_orspace_ready"
    if marker.is_file() and (snap / "supporting_files" / "metadata" / "workspace_index.csv").is_file():
        return snap
    from huggingface_hub import snapshot_download  # noqa: WPS433

    snapshot_download(
        repo_id=ORSPACE_REPO,
        repo_type="dataset",
        local_dir=str(snap),
        allow_patterns=[
            "workspace_benchmark/build/**",
            "evaluation/build_evaluation/**",
            "supporting_files/metadata/workspace_index.csv",
            "supporting_files/metadata/*.md",
        ],
        max_workers=4,
    )
    marker.write_text("ok", encoding="utf-8")
    return snap


def convert_orspace_build(
    repo_root: Path,
    *,
    local_root: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    out_dir = repo_root / "Test_Dataset" / "OR-Space"
    inst_root = out_dir / "instances"
    cache = cache_dir or (repo_root / ".cache" / "sdc-or" / "orspace")
    cache.mkdir(parents=True, exist_ok=True)

    if inst_root.exists():
        shutil.rmtree(inst_root)
    inst_root.mkdir(parents=True, exist_ok=True)

    if local_root and local_root.is_dir():
        root = local_root
    else:
        root = _ensure_orspace_snapshot(cache)

    index_path = root / "supporting_files" / "metadata" / "workspace_index.csv"
    if not index_path.is_file():
        index_path = root / "metadata" / "workspace_index.csv"
    obj_path = root / "evaluation" / "build_evaluation" / "reference_objectives.csv"
    if not index_path.is_file():
        raise FileNotFoundError(f"OR-Space workspace_index.csv not found under {root}")
    index = pd.read_csv(index_path)
    objectives = pd.read_csv(obj_path) if obj_path.is_file() else pd.DataFrame()

    obj_map: Dict[int, Any] = {}
    if not objectives.empty and "instance_number" in objectives.columns:
        for _, r in objectives.iterrows():
            if str(r.get("task_type", "build")).lower() != "build":
                continue
            obj_map[int(r["instance_number"])] = r.get("reference_objective")

    build = index[index["task_type"].astype(str).str.lower() == "build"].copy()
    rows: List[dict] = []
    audit: List[dict] = []
    type_counter: Counter = Counter()
    status_counter: Counter = Counter()

    for _, r in build.iterrows():
        inst_num = int(r["instance_number"])
        sid = str(r.get("instance_id", f"IndustryOR_{inst_num}"))
        iid = f"ORS{inst_num:03d}"
        src_ws = root / "workspace_benchmark" / "build" / f"instance_{inst_num}"
        dest = inst_root / iid
        dest_data = dest / "data"
        dest_docs = dest / "docs"
        dest_docs.mkdir(parents=True, exist_ok=True)
        dest_data.mkdir(parents=True, exist_ok=True)

        doc_src = src_ws / "docs" / "business_requirement.md"
        doc = doc_src.read_text(encoding="utf-8") if doc_src.is_file() else ""
        (dest_docs / "business_requirement.md").write_text(doc, encoding="utf-8")

        csv_paths: List[Path] = []
        data_src = src_ws / "data"
        if data_src.is_dir():
            for src in sorted(data_src.glob("*.csv")):
                dst = dest_data / src.name
                shutil.copy2(src, dst)
                csv_paths.append(dst)

        all_cols: List[str] = []
        for p in csv_paths:
            try:
                all_cols.extend(list(pd.read_csv(p, nrows=3).columns))
            except Exception:  # noqa: BLE001
                pass

        names = [p.name for p in csv_paths]
        if names:
            file_list_txt = ", ".join(f"`{n}`" for n in names)
            query = (
                f"{doc.strip()}\n\n"
                f"Required data files are under Dataset_address: {file_list_txt}. "
                f"Load them with pandas.read_csv; do not invent numeric coefficients."
            )
            status = "ok"
        else:
            query = doc.strip()
            status = "missing_csv"

        label = obj_map.get(inst_num)
        if label is None:
            status = "missing_oracle" if status == "ok" else f"{status}+missing_oracle"

        ptype, evidence = resolve_problem_type(query, csv_paths, columns=all_cols)
        token = _estimate_tokens(query)
        n_hint = 0
        for p in csv_paths:
            try:
                n_hint = max(n_hint, sum(1 for _ in open(p, encoding="utf-8", errors="ignore")) - 1)
            except OSError:
                pass
        addr = "\n".join(_rel(p, repo_root) for p in csv_paths)
        row = {
            "Type by size": _size_bucket(n_hint, token),
            "Token": token,
            "Problem Type": ptype,
            "Query": query,
            "Dataset_address": addr,
            "Label-objective": label,
            "Label-model": "",
            "source": "or_space_build",
            "source_instance_id": sid,
            "extraction_status": status,
            "type_method": "rules_v1",
            "type_evidence": evidence,
            "difficulty": str(r.get("difficulty", "")),
        }
        rows.append(row)
        type_counter[ptype] += 1
        status_counter[status] += 1
        audit.append(
            {
                "source": "or_space_build",
                "source_instance_id": sid,
                "instance_key": iid,
                "problem_type": ptype,
                "type_evidence": evidence,
                "extraction_status": status,
                "n_csv": len(csv_paths),
                "query_preview": query[:240].replace("\n", " "),
            }
        )

    df = pd.DataFrame(rows)
    keep = [c for c in STANDARD_COLS if c in df.columns]
    if "difficulty" in df.columns:
        keep.append("difficulty")
    df = df[keep]
    out_csv = out_dir / "OR-Space-Build-100.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    pd.DataFrame(audit).to_csv(out_dir / "type_audit.csv", index=False)
    report = {
        "n": len(df),
        "out_csv": _rel(out_csv, repo_root),
        "extraction_status": dict(status_counter),
        "problem_type": dict(type_counter),
        "n_with_oracle": int(df["Label-objective"].notna().sum()) if "Label-objective" in df else 0,
        "snapshot": str(root),
    }
    (out_dir / "conversion_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return df, report


# --------------------------------------------------------------------------- #
# Combined benchmark
# --------------------------------------------------------------------------- #


def load_large_scale_or(repo_root: Path, path: Optional[Path] = None) -> pd.DataFrame:
    p = path or (repo_root / "Test_Dataset" / "Large-scale-or" / "Large-scale-or-101.csv")
    df = pd.read_csv(p)
    df["source"] = "large_scale_or"
    df["source_instance_id"] = df.index.astype(str)
    df["extraction_status"] = "native"
    df["type_method"] = "gold"
    df["type_evidence"] = "benchmark_label"
    for col in STANDARD_COLS:
        if col not in df.columns:
            df[col] = ""
    return df[STANDARD_COLS]


def build_combined_benchmark(
    repo_root: Path,
    industry_df: pd.DataFrame,
    orspace_df: pd.DataFrame,
    lsor_df: Optional[pd.DataFrame] = None,
) -> Path:
    lsor = lsor_df if lsor_df is not None else load_large_scale_or(repo_root)
    parts = []
    for df in (industry_df, orspace_df, lsor):
        d = df.copy()
        for col in STANDARD_COLS:
            if col not in d.columns:
                d[col] = ""
        parts.append(d[STANDARD_COLS])
    combined = pd.concat(parts, ignore_index=True)
    # Stable instance_id based on source + source_instance_id (not row order alone)
    keys = combined["source"].astype(str) + "::" + combined["source_instance_id"].astype(str)
    combined.insert(0, "stable_key", keys)
    out = repo_root / "Test_Dataset" / "combined-benchmark.csv"
    combined.drop(columns=["stable_key"]).to_csv(out, index=False)
    return out


def convert_all(
    repo_root: Path | None = None,
    *,
    industryor_json: Optional[Path] = None,
    orspace_local: Optional[Path] = None,
    skip_orspace: bool = False,
    skip_industryor: bool = False,
) -> Dict[str, Any]:
    root = repo_root or REPO_ROOT
    reports: Dict[str, Any] = {}
    if skip_industryor:
        ior_path = root / "Test_Dataset" / "IndustryOR" / "IndustryOR-100.csv"
        ior_df = pd.read_csv(ior_path)
        reports["industryor"] = {"n": len(ior_df), "skipped": True}
    else:
        ior_df, reports["industryor"] = convert_industryor(root, source_json=industryor_json)

    if skip_orspace:
        ors_path = root / "Test_Dataset" / "OR-Space" / "OR-Space-Build-100.csv"
        ors_df = pd.read_csv(ors_path)
        reports["orspace_build"] = {"n": len(ors_df), "skipped": True}
    else:
        ors_df, reports["orspace_build"] = convert_orspace_build(root, local_root=orspace_local)

    out = build_combined_benchmark(root, ior_df, ors_df)
    reports["combined"] = {
        "path": _rel(out, root),
        "n": int(pd.read_csv(out).shape[0]),
    }
    # Merged type audit
    audits = []
    for p in (
        root / "Test_Dataset" / "IndustryOR" / "type_audit.csv",
        root / "Test_Dataset" / "OR-Space" / "type_audit.csv",
    ):
        if p.is_file():
            audits.append(pd.read_csv(p))
    if audits:
        pd.concat(audits, ignore_index=True).to_csv(
            root / "Test_Dataset" / "type_audit.csv", index=False
        )
    (root / "Test_Dataset" / "conversion_report.json").write_text(
        json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return reports


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Convert IndustryOR + OR-Space Build")
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--industryor-json", type=Path, default=None)
    ap.add_argument("--orspace-local", type=Path, default=None)
    ap.add_argument("--skip-orspace", action="store_true")
    ap.add_argument("--skip-industryor", action="store_true")
    args = ap.parse_args()
    rep = convert_all(
        args.repo_root,
        industryor_json=args.industryor_json,
        orspace_local=args.orspace_local,
        skip_orspace=args.skip_orspace,
        skip_industryor=args.skip_industryor,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
