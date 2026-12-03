"""
Result digest: the analysis results, read and checked before any writing.

The manuscript writers used to receive the execution record directly. Most
of it was the plan's own step list repeated per objective; most steps print
nothing, so the real outputs reached the writers only through a file-stats
block capped at 12,000 characters and filled alphabetically by large spatial
layers. In AGSI Case1 the spatial lag, spatial error and Moran's I result
files were all cut, and the abstract reported none of the study's findings.

The digest replaces that with four things, built here:

  1. Structured findings. Each result table is read whole, one table per LLM
     call, and the model returns findings as records (statement, statistic,
     value, p, n, where in the table) rather than prose.
  2. Whole tables only. A table is either passed whole or not passed to the
     model at all; large tables and spatial layers get a code-computed
     summary (true row count, CRS, columns, numeric ranges) instead.
  3. Verification. Every number in a finding must be found in the file it
     cites, allowing only the rounding its own precision implies. Findings
     that fail are kept apart, as unverified, and are not given to writers.
  4. Objective status. Each objective is completed, partial, failed or
     not_run, with the steps whose results were not obtained listed by name,
     so a manuscript cannot describe an analysis that never ran.

Saved as ``result_digest.json`` in the run's output folder and on
``ctx["artifacts"]["result_digest"]``.
"""

import hashlib
import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation

DIGEST_FILE = "result_digest.json"
DIGEST_VERSION = 1

# A table is read whole by the model only if it is at most this size.
RESULT_TABLE_MAX_ROWS = 200
RESULT_TABLE_MAX_CHARS = 20_000
RESULT_JSON_MAX_CHARS = 15_000
# Numeric columns summarised for a data layer.
LAYER_MAX_NUMERIC_COLUMNS = 15
LAYER_MAX_COLUMNS_LISTED = 40
# Parallel LLM calls while reading tables.
MAX_WORKERS = 4

TABLE_EXTS = (".csv", ".tsv", ".xlsx", ".xls", ".parquet")
SPATIAL_EXTS = (".gpkg", ".shp", ".geojson")
TEXT_EXTS = (".txt", ".log", ".md")
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".svg", ".html")
SKIP_NAMES = {"manifest.json", DIGEST_FILE}

STATUSES = ("completed", "partial", "failed", "not_run")


# ── Inventory ───────────────────────────────────────────────────────────────

def _file_index(output_dir):
    """basename -> paths under output_dir, for resolving stored paths that
    no longer exist where they were recorded (moved or copied runs)."""
    index = {}
    if output_dir and os.path.isdir(output_dir):
        for root, _dirs, files in os.walk(output_dir):
            for name in files:
                index.setdefault(name, []).append(os.path.join(root, name))
    return index


def _resolve(path, index):
    if isinstance(path, str) and os.path.isfile(path):
        return path
    matches = index.get(os.path.basename(path or ""), [])
    return matches[0] if matches else None


def _manifest_entries(output_dir):
    """basename -> manifest entry (caption, kind, role) from every manifest.json."""
    entries = {}
    if not output_dir or not os.path.isdir(output_dir):
        return entries
    for root, _dirs, files in os.walk(output_dir):
        if "manifest.json" not in files:
            continue
        try:
            with open(os.path.join(root, "manifest.json"), "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        for e in data.get("figures") or []:
            if isinstance(e, dict) and e.get("path"):
                entries.setdefault(os.path.basename(e["path"]), e)
    return entries


def _plan_objectives(ctx):
    plan = (ctx.get("artifacts") or {}).get("research_plan_final") or {}
    out = {}
    for obj in plan.get("objectives") or []:
        if isinstance(obj, dict):
            out[f"objective_{obj.get('number', 1)}"] = obj
    return out


def _inventory(ctx):
    """One record per output file, attributed to the objective/step that made it."""
    artifacts = ctx.get("artifacts") or {}
    output_dir = ctx.get("output_dir") or ""
    index = _file_index(output_dir)
    manifest = _manifest_entries(output_dir)
    files = {}
    for obj_key, steps in (artifacts.get("step_execution_results") or {}).items():
        for s in steps or []:
            if not isinstance(s, dict):
                continue
            result = s.get("result") if isinstance(s.get("result"), dict) else {}
            for p in result.get("created_files") or []:
                path = _resolve(p, index)
                if not path:
                    continue
                name = os.path.basename(path)
                if name in SKIP_NAMES or name in files:
                    continue
                entry = manifest.get(name, {})
                files[name] = {
                    "path": path,
                    "objective": obj_key,
                    "step": s.get("step_index"),
                    "step_description": s.get("step_description", ""),
                    "caption": entry.get("caption", ""),
                    "manifest_kind": entry.get("kind"),
                    "manifest_role": entry.get("role"),
                }
    return files


# ── Reading files ───────────────────────────────────────────────────────────

def _load_frame(path):
    """(frame, total_rows) for a tabular or spatial file."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".csv",) + SPATIAL_EXTS:
        from utils.table_summary import load_table
        frame, total, _sampled = load_table(path)
        return frame, total
    import pandas as pd
    if ext == ".tsv":
        frame = pd.read_csv(path, sep="\t")
    elif ext in (".xlsx", ".xls"):
        frame = pd.read_excel(path)
    elif ext == ".parquet":
        frame = pd.read_parquet(path)
    else:
        raise ValueError(f"Not a table: {path}")
    return frame, len(frame)


def _table_text(frame):
    df = frame.drop(columns="geometry", errors="ignore")
    return df.to_csv(index=False, float_format="%.6g")


def _numbers_in_frame(frame):
    import pandas as pd
    df = frame.drop(columns="geometry", errors="ignore")
    nums = []
    for col in df.columns:
        series = df[col]
        if not pd.api.types.is_numeric_dtype(series):
            series = pd.to_numeric(series, errors="coerce")
        nums.extend(float(v) for v in series.dropna().tolist())
        # Numbers written inside text cells, e.g. "0.42 (0.11)"
        if df[col].dtype == object:
            for cell in df[col].dropna().astype(str):
                nums.extend(_numbers_in_text(cell))
    return nums


_NUMBER_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _numbers_in_text(text):
    out = []
    for m in _NUMBER_RE.findall(text or ""):
        try:
            out.append(float(m))
        except ValueError:
            pass
    return out


def _numbers_in_json(obj):
    nums = []
    if isinstance(obj, bool):
        return nums
    if isinstance(obj, (int, float)):
        nums.append(float(obj))
    elif isinstance(obj, str):
        nums.extend(_numbers_in_text(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            nums.extend(_numbers_in_json(v))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            nums.extend(_numbers_in_json(v))
    return nums


def _layer_summary(frame, total, path):
    """Code-computed summary of a data layer: nothing here comes from a model."""
    import pandas as pd
    df = frame.drop(columns="geometry", errors="ignore")
    summary = {
        "rows": total,
        "columns": [str(c) for c in df.columns[:LAYER_MAX_COLUMNS_LISTED]],
        "n_columns": len(df.columns),
    }
    crs = getattr(frame, "crs", None)
    if crs is not None:
        summary["crs"] = str(crs)
    numeric = {}
    for col in df.columns:
        if len(numeric) >= LAYER_MAX_NUMERIC_COLUMNS:
            break
        s = df[col]
        if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            continue
        s = s.dropna()
        if s.empty:
            continue
        numeric[str(col)] = {
            "min": float(s.min()), "median": float(s.median()),
            "max": float(s.max()), "non_missing": int(s.size),
        }
    if numeric:
        summary["numeric"] = numeric
    if total is not None and total > len(frame):
        summary["note"] = f"statistics from the first {len(frame)} of {total} rows"
    return summary


def _classify_and_read(name, rec):
    """Return (category, payload). Categories: result_table, result_json,
    data_layer, audit, figure, other, error."""
    path = rec["path"]
    ext = os.path.splitext(name)[1].lower()
    try:
        if ext in IMAGE_EXTS:
            return "figure", {}
        if ext in TEXT_EXTS:
            return "audit", {}
        if ext == ".json":
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            text = json.dumps(data, indent=1, default=str)
            if len(text) > RESULT_JSON_MAX_CHARS:
                return "other", {"note": f"JSON too large to read whole ({len(text)} chars)"}
            return "result_json", {"text": text, "numbers": _numbers_in_json(data)}
        if ext in SPATIAL_EXTS:
            frame, total = _load_frame(path)
            return "data_layer", _layer_summary(frame, total, path)
        if ext in TABLE_EXTS:
            frame, total = _load_frame(path)
            intermediate = (rec.get("manifest_role") == "intermediate"
                            and rec.get("manifest_kind") != "table")
            text = _table_text(frame) if total is not None and total <= RESULT_TABLE_MAX_ROWS else ""
            if intermediate or not text or len(text) > RESULT_TABLE_MAX_CHARS:
                return "data_layer", _layer_summary(frame, total, path)
            return "result_table", {"text": text, "rows": total,
                                    "numbers": _numbers_in_frame(frame),
                                    "summary": _layer_summary(frame, total, path)}
        return "other", {}
    except Exception as e:
        return "error", {"error": f"{type(e).__name__}: {e}"}


# ── Verification ────────────────────────────────────────────────────────────

def _tolerance(value):
    """Half a unit in the last place the value states: 0.417 -> 0.0005."""
    try:
        exp = Decimal(str(value)).normalize().as_tuple().exponent
    except (InvalidOperation, ValueError):
        return 0.0
    if not isinstance(exp, int):
        return 0.0
    return 0.5 * 10.0 ** exp if exp < 0 else 0.5


def _as_number(value):
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, str):
        nums = _numbers_in_text(value.replace(",", ""))
        return nums[0] if len(nums) == 1 else None
    return None


def value_in_source(value, numbers):
    """True if *value*, at its own stated precision, matches a number in the source.

    A bound such as "<0.001" holds if the source has a non-negative number
    below it (the p-value it stands for).
    """
    if isinstance(value, str) and value.strip()[:1] in ("<", "≤"):
        bound = _as_number(value.strip().lstrip("<≤= "))
        return bound is not None and any(0 <= n < bound for n in numbers)
    v = _as_number(value)
    if v is None:
        return False
    tol = _tolerance(value if not isinstance(value, str) else v) + 1e-12
    return any(abs(n - v) <= tol for n in numbers)


NUMERIC_FIELDS = ("value", "p_value", "n")


def verify_finding(finding, numbers):
    """(verified, problems). Every numeric field present must match the source."""
    problems = []
    if finding.get("value") is None:
        problems.append("no value")
    for field in NUMERIC_FIELDS:
        raw = finding.get(field)
        if raw is None or raw == "":
            continue
        if not value_in_source(raw, numbers):
            problems.append(f"{field}={raw!r} not found in source")
    return (not problems), problems


# ── Model extraction ────────────────────────────────────────────────────────

EXTRACT_SYSTEM = """You read one output file from a completed spatial analysis and record its findings.

Decide first whether the file holds RESULTS (model estimates, test statistics, fit measures, summary statistics, rankings) or DATA (one row per study unit or observation, a prepared input). A per-unit table is DATA even if it has few rows.

For RESULTS, record each reportable finding as one record:
- statement: one plain sentence saying what the number shows, naming the variable and model.
- statistic: the name of the quantity (e.g. "coefficient", "rho", "Moran's I", "R2", "AICc", "mean").
- value: the number, COPIED from the file. You may round it, but never transform it (no percentages, no differences, no exponentiation, no sign changes).
- p_value: the p-value copied from the same row, or null.
- n: the number of observations if the file states it, or null.
- where: the row and column the value came from (e.g. "row W_pm25_mean_2019, column estimate").

Record every coefficient of interest, every test statistic with its p-value, and model fit. Skip intercepts unless they matter, and skip values you would have to compute.

Return ONLY JSON:
{"kind": "results" | "data", "findings": [{"statement": str, "statistic": str, "value": number, "p_value": number | null, "n": number | null, "where": str}]}"""


def _extract_user_message(name, rec, payload, objective):
    obj_title = (objective or {}).get("title", "")
    hypothesis = (objective or {}).get("hypothesis", "")
    lines = [
        f"File: {name}",
        f"Objective: {rec.get('objective')} — {obj_title}",
    ]
    if hypothesis:
        lines.append(f"Hypothesis: {hypothesis}")
    lines.append(f"Step {rec.get('step')}: {rec.get('step_description', '')}")
    if rec.get("caption"):
        lines.append(f"Caption: {rec['caption']}")
    lines += ["", "Contents (complete):", payload["text"]]
    return "\n".join(lines)


def _parse_json(raw):
    raw = (raw or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:]
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in reply")
    return json.loads(raw[start:end + 1])


def _llm_extract(system, user):
    from langchain_core.messages import HumanMessage, SystemMessage
    from utils.agm_helper import GIBDChat
    from utils.llm_models import llm_model, llm_reasoning
    llm = GIBDChat(model_name=llm_model("result_analysis.digest"),
                   **llm_reasoning("result_analysis.digest"))
    resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    return _parse_json(resp.content if hasattr(resp, "content") else str(resp))


# ── Objective status ────────────────────────────────────────────────────────

def _objective_status(obj_key, plan_obj, executed):
    planned = [s for s in (plan_obj or {}).get("steps") or [] if isinstance(s, dict)]
    executed = [s for s in executed or [] if isinstance(s, dict)]
    done = [s for s in executed if s.get("status") == "completed"]
    ran = {str(s.get("step_index")) for s in executed}
    missing = []
    for s in executed:
        if s.get("status") != "completed":
            missing.append({
                "step": s.get("step_index"),
                "description": s.get("step_description", ""),
                "reason": f"step {s.get('status', 'did not complete')}"
                          + (f": {s['error_message']}" if s.get("error_message") else ""),
            })
    for s in planned:
        num = s.get("step_number")
        if num is not None and str(num) not in ran:
            missing.append({
                "step": num,
                "description": s.get("description") or s.get("operation", ""),
                "reason": "planned but never run",
            })
    if not executed:
        status = "not_run"
    elif not done:
        status = "failed"
    elif missing:
        status = "partial"
    else:
        status = "completed"
    return {
        "status": status,
        "planned_steps": len(planned),
        "executed_steps": len(executed),
        "completed_steps": len(done),
        "missing": missing,
        "steps": [{"step": s.get("step_index"), "status": s.get("status"),
                   "description": s.get("step_description", "")} for s in executed],
    }


# ── Build ───────────────────────────────────────────────────────────────────

def source_fingerprint(ctx):
    """Hash of what the digest is built from, to tell when it is stale."""
    artifacts = ctx.get("artifacts") or {}
    plan = artifacts.get("research_plan_final") or {}
    payload = {
        "version": DIGEST_VERSION,
        "steps": artifacts.get("step_execution_results") or {},
        "objectives": plan.get("objectives") or [],
    }
    text = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_result_digest(ctx, *, extract=None, log=None):
    """Build, save and return the result digest for this run.

    ``extract(system, user) -> dict`` reads one file; defaults to the
    configured LLM. ``log(message)`` receives progress lines.
    """
    extract = extract or _llm_extract
    log = log or (lambda _m: None)
    artifacts = ctx.setdefault("artifacts", {})
    plan_objs = _plan_objectives(ctx)
    executed = artifacts.get("step_execution_results") or {}

    files = _inventory(ctx)
    read = {name: _classify_and_read(name, rec) for name, rec in files.items()}
    to_extract = [n for n, (cat, _p) in read.items() if cat in ("result_table", "result_json")]
    log(f"Result digest: {len(files)} output file(s); reading {len(to_extract)} result file(s) whole.")

    def _one(name):
        rec, (_cat, payload) = files[name], read[name]
        try:
            reply = extract(EXTRACT_SYSTEM, _extract_user_message(
                name, rec, payload, plan_objs.get(rec.get("objective"))))
            return name, reply, None
        except Exception as e:
            return name, None, f"{type(e).__name__}: {e}"

    replies = {}
    if to_extract:
        with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(to_extract))) as pool:
            for name, reply, err in pool.map(_one, to_extract):
                replies[name] = (reply, err)

    objective_keys = list(dict.fromkeys(list(plan_objs) + list(executed)))
    objectives = {}
    for key in objective_keys:
        plan_obj = plan_objs.get(key, {})
        objectives[key] = {
            "key": key,
            "title": plan_obj.get("title") or key,
            "hypothesis": plan_obj.get("hypothesis") or "",
            **_objective_status(key, plan_obj, executed.get(key)),
            "findings": [], "unverified": [],
            "result_files": [], "data_layers": [], "figures": [], "audit_files": [],
        }

    def _bucket(rec):
        key = rec.get("objective")
        if key not in objectives:
            objectives[key] = {"key": key, "title": key, "hypothesis": "", "status": "completed",
                               "planned_steps": 0, "executed_steps": 0, "completed_steps": 0,
                               "missing": [], "steps": [], "findings": [], "unverified": [],
                               "result_files": [], "data_layers": [], "figures": [], "audit_files": []}
        return objectives[key]

    result_files, data_layers, other = {}, {}, {}
    for name, rec in files.items():
        cat, payload = read[name]
        obj = _bucket(rec)
        info = {"objective": rec.get("objective"), "step": rec.get("step"),
                "caption": rec.get("caption", "")}
        if cat in ("result_table", "result_json"):
            reply, err = replies.get(name, (None, "not read"))
            kind = (reply or {}).get("kind")
            if err:
                result_files[name] = {**info, "status": "error", "error": err}
                obj["result_files"].append(name)
                continue
            if kind == "data":
                data_layers[name] = {**info, **(payload.get("summary") or {})}
                obj["data_layers"].append(name)
                continue
            kept = 0
            for f in (reply or {}).get("findings") or []:
                if not isinstance(f, dict):
                    continue
                finding = {k: f.get(k) for k in ("statement", "statistic", "value",
                                                  "p_value", "n", "where")}
                finding.update(source=name, step=rec.get("step"))
                ok, problems = verify_finding(finding, payload["numbers"])
                if ok:
                    obj["findings"].append(finding)
                    kept += 1
                else:
                    obj["unverified"].append({**finding, "problems": problems})
            result_files[name] = {**info, "status": "read", "findings": kept,
                                  "rows": payload.get("rows")}
            obj["result_files"].append(name)
        elif cat == "data_layer":
            data_layers[name] = {**info, **payload}
            obj["data_layers"].append(name)
        elif cat == "figure":
            obj["figures"].append(name)
        elif cat == "audit":
            obj["audit_files"].append(name)
        else:
            other[name] = {**info, "category": cat, **payload}

    for obj in objectives.values():
        if obj["status"] in ("completed", "partial") and not obj["findings"]:
            obj["note"] = "No verified findings: no result table from this objective yielded checkable numbers."

    digest = {
        "version": DIGEST_VERSION,
        "source_fingerprint": source_fingerprint(ctx),
        "research_question": ((artifacts.get("research_plan_final") or {}).get("research_question")
                              or ctx.get("rq", "")),
        "objectives": list(objectives.values()),
        "result_files": result_files,
        "data_layers": data_layers,
        "other_files": other,
        "counts": {
            "files": len(files),
            "result_files_read": sum(1 for r in result_files.values() if r.get("status") == "read"),
            "findings": sum(len(o["findings"]) for o in objectives.values()),
            "unverified": sum(len(o["unverified"]) for o in objectives.values()),
        },
    }
    artifacts["result_digest"] = digest
    out_dir = ctx.get("output_dir")
    if out_dir and os.path.isdir(out_dir):
        try:
            with open(os.path.join(out_dir, DIGEST_FILE), "w", encoding="utf-8") as f:
                json.dump(digest, f, indent=2, default=str)
        except OSError as e:
            log(f"Result digest: could not save {DIGEST_FILE}: {e}")
    c = digest["counts"]
    log(f"Result digest: {c['findings']} verified finding(s), {c['unverified']} unverified, "
        f"from {c['result_files_read']} result file(s).")
    return digest


def ensure_result_digest(ctx, **kwargs):
    """The run's digest, rebuilt if missing or built from different results."""
    digest = (ctx.get("artifacts") or {}).get("result_digest")
    if digest and digest.get("source_fingerprint") == source_fingerprint(ctx):
        return digest
    return build_result_digest(ctx, **kwargs)


# ── Rendering for writers ───────────────────────────────────────────────────

_STATUS_TEXT = {
    "completed": "COMPLETED",
    "partial": "PARTIAL — some planned results were not obtained",
    "failed": "FAILED — no step completed",
    "not_run": "NOT RUN — no step was executed",
}


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def render_result_digest(digest, *, include_layers=True, max_chars=30_000):
    """Markdown for the section writers: verified findings and objective status."""
    if not digest:
        return ""
    lines = []
    objectives = digest.get("objectives") or []
    if not any(o.get("executed_steps") for o in objectives):
        lines += ["NO RESULTS: no analysis step was executed in this run. Do not report "
                  "findings; state that the analysis was not carried out.", ""]
    for obj in objectives:
        lines.append(f"#### {obj.get('key')}: {obj.get('title')}")
        lines.append(f"Status: {_STATUS_TEXT.get(obj.get('status'), obj.get('status'))} "
                     f"({obj.get('completed_steps', 0)} of {obj.get('executed_steps', 0)} executed "
                     f"step(s) completed; {obj.get('planned_steps', 0)} planned)")
        if obj.get("hypothesis"):
            lines.append(f"Hypothesis: {obj['hypothesis']}")
        if obj.get("findings"):
            lines.append("Verified findings:")
            for f in obj["findings"]:
                extra = []
                if f.get("p_value") not in (None, ""):
                    extra.append(f"p = {_fmt(f['p_value'])}")
                if f.get("n") not in (None, ""):
                    extra.append(f"n = {_fmt(f['n'])}")
                tail = f" ({', '.join(extra)})" if extra else ""
                lines.append(f"- {f.get('statement')} — {f.get('statistic')} = {_fmt(f.get('value'))}"
                             f"{tail} [source: {f.get('source')}; {f.get('where')}]")
        if obj.get("note"):
            lines.append(obj["note"])
        if obj.get("missing"):
            lines.append("Results NOT obtained (report as missing; never describe as done):")
            for m in obj["missing"]:
                lines.append(f"- Step {m.get('step')}: {m.get('description')} — {m.get('reason')}")
        if include_layers and obj.get("data_layers"):
            lines.append("Data layers (code-computed summaries):")
            for name in obj["data_layers"]:
                lines.append(f"- {_render_layer(name, (digest.get('data_layers') or {}).get(name, {}))}")
        if obj.get("figures"):
            lines.append(f"Figures produced: {', '.join(obj['figures'])}")
        lines.append("")
    text = "\n".join(lines).rstrip() + "\n"
    if len(text) > max_chars:
        text = text[:max_chars].rsplit("\n", 1)[0] + "\n... [digest truncated]\n"
    return text


def _render_layer(name, s):
    parts = [f"{name}: {s.get('rows', '?')} rows"]
    if s.get("crs"):
        parts.append(f"CRS {s['crs']}")
    numeric = s.get("numeric") or {}
    if numeric:
        ranges = "; ".join(f"{c} {_fmt(v['min'])}–{_fmt(v['max'])} (median {_fmt(v['median'])})"
                           for c, v in list(numeric.items())[:8])
        parts.append(ranges)
    if s.get("note"):
        parts.append(s["note"])
    return ", ".join(parts)
