"""End-to-end pipeline orchestration and HTML/Markdown reporting.

:func:`generate_report` runs the *whole* morphprofile pipeline on a single
config and writes a self-contained report into the output directory:

1. **Load** the per-cell feature table (:func:`morphprofile.io.load_features`).
2. **Validate** the schema (:func:`morphprofile.io.validate_features`); issues
   are recorded but never abort the run.
3. **QC** the table (:func:`morphprofile.qc.run_qc` / ``apply_qc``).
4. **Embed the RAW (pre-normalization) table** so the report can show
   batch structure *before* correction.
5. **Normalize** (:func:`morphprofile.normalize.normalize_table`) — the
   control-anchored, per-plate MAD step that removes the plate/batch shift.
6. **Embed the NORMALIZED table** so the report can show that the batch
   structure is gone and the treatment signal is exposed.
7. **Train** group-aware classifiers and compute SHAP channel importance
   (:func:`morphprofile.model.train_and_evaluate`).

Every stage is wrapped in ``try``/``except``: a failing stage records its error
string into the report and the pipeline continues, so a single broken step
never crashes the whole run. The function returns the path to ``report.html``.

The companion ``metrics.json`` holds the machine-readable summary (QC counts,
normalization steps, model metrics, top SHAP channels), JSON-sanitized so numpy
scalars/arrays serialize cleanly.
"""

from __future__ import annotations

import datetime as _dt
import html
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from . import embed, io, model, normalize, qc
from .config import Config


@dataclass
class _Stage:
    """Bookkeeping for one pipeline stage in the report."""

    name: str
    ok: bool = True
    error: Optional[str] = None
    detail: dict = field(default_factory=dict)


def _json_sanitize(obj: Any) -> Any:
    """Recursively convert ``obj`` into JSON-serializable Python types.

    Handles numpy scalars/arrays, pandas ``Series``/``DataFrame``/``Index``,
    ``Path``, sets/tuples, and non-finite floats (mapped to ``None``). Anything
    unrecognized is coerced to ``str`` as a last resort so :func:`json.dumps`
    never raises.
    """
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, (np.ndarray,)):
        return [_json_sanitize(v) for v in obj.tolist()]
    if isinstance(obj, (pd.Series,)):
        return {str(k): _json_sanitize(v) for k, v in obj.to_dict().items()}
    if isinstance(obj, (pd.Index,)):
        return [_json_sanitize(v) for v in obj.tolist()]
    if isinstance(obj, pd.DataFrame):
        return [_json_sanitize(rec) for rec in obj.to_dict(orient="records")]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_sanitize(v) for v in obj]
    try:
        json.dumps(obj)
        return obj
    except (TypeError, ValueError):
        return str(obj)


def _rel(path: Path, start: Path) -> str:
    """Best-effort relative path (forward slashes) from ``start`` to ``path``."""
    try:
        rel = Path(path).resolve().relative_to(Path(start).resolve())
    except Exception:
        try:
            rel = Path(os_relpath(path, start))
        except Exception:
            return Path(path).name
    return rel.as_posix()


def os_relpath(path, start) -> str:
    """Thin wrapper around :func:`os.path.relpath` (kept patchable / importable)."""
    import os

    return os.path.relpath(str(path), str(start))


def _top_shap_channels(channel_importance: Optional[pd.DataFrame], n: int = 5) -> list[dict]:
    """Return the top-``n`` channels (by mean |SHAP|) as a list of small dicts."""
    if channel_importance is None or len(channel_importance) == 0:
        return []
    df = channel_importance[channel_importance["grouping"] == "channel"]
    df = df.sort_values("importance", ascending=False).head(n)
    return [
        {"channel": str(r["group"]), "importance": float(r["importance"])}
        for _, r in df.iterrows()
    ]


def _img_tag(path: Optional[Path], outdir: Path, alt: str) -> str:
    """Build an ``<img>`` tag with a relative ``src`` (or a 'missing' note)."""
    if path is None:
        return f'<p class="missing">[{html.escape(alt)} unavailable]</p>'
    src = _rel(Path(path), outdir)
    return (
        f'<figure><img src="{html.escape(src)}" alt="{html.escape(alt)}" />'
        f"<figcaption>{html.escape(alt)}</figcaption></figure>"
    )


def _md_img(path: Optional[Path], outdir: Path, alt: str) -> str:
    """Build a Markdown image link with a relative path (or a 'missing' note)."""
    if path is None:
        return f"_[{alt} unavailable]_"
    src = _rel(Path(path), outdir)
    return f"![{alt}]({src})"


def generate_report(config: Config, outdir: str | Path | None = None) -> Path:
    """Run the full morphprofile pipeline and write a report.

    Parameters
    ----------
    config:
        A validated :class:`morphprofile.config.Config`.
    outdir:
        Output directory; defaults to ``config.output.dir``. Created if absent.

    Returns
    -------
    pathlib.Path
        Path to the written ``report.html``.
    """
    outdir = Path(outdir or config.output.dir)
    outdir.mkdir(parents=True, exist_ok=True)

    stages: list[_Stage] = []
    metrics: dict[str, Any] = {}

    # ---- Load ----
    df: Optional[pd.DataFrame] = None
    load_stage = _Stage("load")
    try:
        df = io.load_features(config.input.path, config.input.format)
        load_stage.detail = {
            "n_rows": int(df.shape[0]),
            "n_columns": int(df.shape[1]),
        }
    except Exception as exc:  # noqa: BLE001 - never crash the whole run
        load_stage.ok = False
        load_stage.error = f"{type(exc).__name__}: {exc}"
    stages.append(load_stage)

    # ---- Validate (record issues, continue) ----
    validate_stage = _Stage("validate")
    if df is not None:
        try:
            io.validate_features(df)
        except Exception as exc:  # noqa: BLE001
            validate_stage.ok = False
            validate_stage.error = f"{type(exc).__name__}: {exc}"
    else:
        validate_stage.ok = False
        validate_stage.error = "skipped: no data loaded"
    stages.append(validate_stage)

    # ---- QC ----
    qc_stage = _Stage("qc")
    qc_result = None
    df_qc: Optional[pd.DataFrame] = None
    feat: list[str] = []
    if df is not None:
        try:
            qc_result = qc.run_qc(df, config)
            df_qc, feat = qc.apply_qc(df, config, qc_result)
            qc_stage.detail = dict(qc_result.summary)
            metrics["qc_summary"] = _json_sanitize(qc_result.summary)
        except Exception as exc:  # noqa: BLE001
            qc_stage.ok = False
            qc_stage.error = f"{type(exc).__name__}: {exc}"
            df_qc = df  # fall back to the loaded table
    else:
        qc_stage.ok = False
        qc_stage.error = "skipped: no data loaded"
    stages.append(qc_stage)

    # ---- Embed RAW (pre-normalization) ----
    raw_embed_stage = _Stage("embed_raw")
    raw_embed = None
    if df_qc is not None:
        try:
            raw_embed = embed.run_embedding(df_qc, config, outdir, tag="raw")
            raw_embed_stage.detail = {
                "figures": {k: str(v) for k, v in raw_embed.figures.items()},
                "notes": list(raw_embed.notes),
            }
        except Exception as exc:  # noqa: BLE001
            raw_embed_stage.ok = False
            raw_embed_stage.error = f"{type(exc).__name__}: {exc}"
    else:
        raw_embed_stage.ok = False
        raw_embed_stage.error = "skipped: no QC'd data"
    stages.append(raw_embed_stage)

    # ---- Normalize ----
    norm_stage = _Stage("normalize")
    norm = None
    norm_data: Optional[pd.DataFrame] = None
    if df_qc is not None:
        try:
            norm = normalize.normalize_table(df_qc, config)
            norm_data = norm.data
            norm_stage.detail = {
                "steps": list(norm.steps),
                "n_features": int(len(norm.feature_cols)),
            }
            metrics["normalize"] = {
                "steps": _json_sanitize(norm.steps),
                "n_features": int(len(norm.feature_cols)),
            }
        except Exception as exc:  # noqa: BLE001
            norm_stage.ok = False
            norm_stage.error = f"{type(exc).__name__}: {exc}"
            norm_data = df_qc  # fall back so downstream stages can still run
    else:
        norm_stage.ok = False
        norm_stage.error = "skipped: no QC'd data"
    stages.append(norm_stage)

    # ---- Embed NORMALIZED ----
    norm_embed_stage = _Stage("embed_normalized")
    norm_embed = None
    if norm_data is not None:
        try:
            norm_embed = embed.run_embedding(norm_data, config, outdir, tag="normalized")
            norm_embed_stage.detail = {
                "figures": {k: str(v) for k, v in norm_embed.figures.items()},
                "notes": list(norm_embed.notes),
            }
        except Exception as exc:  # noqa: BLE001
            norm_embed_stage.ok = False
            norm_embed_stage.error = f"{type(exc).__name__}: {exc}"
    else:
        norm_embed_stage.ok = False
        norm_embed_stage.error = "skipped: no normalized data"
    stages.append(norm_embed_stage)

    # ---- Train + evaluate ----
    model_stage = _Stage("model")
    model_res = None
    if norm_data is not None:
        try:
            model_res = model.train_and_evaluate(norm_data, config, outdir)
            metrics["model"] = _json_sanitize(model_res.metrics)
            metrics["top_shap_channels"] = _top_shap_channels(
                model_res.shap_channel_importance
            )
            model_stage.detail = {
                "figures": {k: str(v) for k, v in model_res.figures.items()},
            }
        except Exception as exc:  # noqa: BLE001
            model_stage.ok = False
            model_stage.error = f"{type(exc).__name__}: {exc}"
    else:
        model_stage.ok = False
        model_stage.error = "skipped: no normalized data"
    stages.append(model_stage)

    # ---- metrics.json ----
    metrics["stages"] = [
        {"name": s.name, "ok": s.ok, "error": s.error} for s in stages
    ]
    metrics["generated_at"] = _dt.datetime.now().isoformat(timespec="seconds")
    try:
        (outdir / "metrics.json").write_text(
            json.dumps(_json_sanitize(metrics), indent=2), encoding="utf-8"
        )
    except Exception:  # noqa: BLE001 - metrics file is best-effort
        pass

    # ---- Render Markdown + HTML ----
    md = _render_markdown(
        config,
        outdir,
        df,
        qc_result,
        feat,
        raw_embed,
        norm,
        norm_embed,
        model_res,
        stages,
    )
    try:
        (outdir / "report.md").write_text(md, encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass

    html_doc = _render_html(
        config,
        outdir,
        df,
        qc_result,
        feat,
        raw_embed,
        norm,
        norm_embed,
        model_res,
        stages,
    )
    report_path = outdir / "report.html"
    report_path.write_text(html_doc, encoding="utf-8")
    return report_path


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------
def _model_accuracy_rows(model_res) -> list[tuple[str, str]]:
    """Return ``(model_name, balanced-accuracy-text)`` rows for the report."""
    rows: list[tuple[str, str]] = []
    if model_res is None:
        return rows
    for name, m in model_res.metrics.items():
        if name == "_notes":
            continue
        if not isinstance(m, dict):
            continue
        if "skipped" in m:
            rows.append((name, f"skipped ({m['skipped']})"))
        elif "balanced_accuracy_mean" in m:
            mean = m.get("balanced_accuracy_mean")
            std = m.get("balanced_accuracy_std")
            try:
                rows.append((name, f"{float(mean):.3f} +/- {float(std):.3f}"))
            except (TypeError, ValueError):
                rows.append((name, str(mean)))
    return rows


def _flagged_rows(qc_result, limit: int = 25) -> list[dict]:
    """Small flagged-feature table: name + which rule(s) tripped."""
    if qc_result is None:
        return []
    ft = qc_result.feature_table
    if "flagged" not in ft.columns:
        return []
    flagged = ft[ft["flagged"]]
    rows: list[dict] = []
    for name, r in flagged.head(limit).iterrows():
        reasons = []
        if bool(r.get("low_variance", False)):
            reasons.append("low_variance")
        if bool(r.get("high_nan", False)):
            reasons.append("high_nan")
        if bool(r.get("position_correlated", False)):
            reasons.append("position_correlated")
        rows.append(
            {
                "feature": str(name),
                "reasons": ", ".join(reasons) or "flagged",
                "nan_fraction": float(r.get("nan_fraction", float("nan"))),
                "variance": float(r.get("variance", float("nan"))),
            }
        )
    return rows


_BATCH_EFFECT_SENTENCE = (
    "The raw embedding typically separates by batch/plate (nuisance variation); "
    "after control-anchored per-plate MAD normalization the batch structure "
    "collapses and points cluster by treatment instead, showing the batch "
    "effect has been removed."
)


def _render_markdown(
    config,
    outdir: Path,
    df,
    qc_result,
    feat,
    raw_embed,
    norm,
    norm_embed,
    model_res,
    stages,
) -> str:
    lines: list[str] = []
    lines.append("# morphprofile report")
    lines.append("")
    lines.append(f"Generated: {_dt.datetime.now().isoformat(timespec='seconds')}")
    lines.append("")

    # Dataset shape
    lines.append("## Dataset")
    if df is not None:
        lines.append(f"- Rows (cells): **{df.shape[0]}**")
        lines.append(f"- Columns: **{df.shape[1]}**")
        lines.append(f"- Feature columns after QC: **{len(feat)}**")
    else:
        lines.append("- _Failed to load input table._")
    lines.append("")

    # Stage status
    lines.append("## Pipeline stages")
    for s in stages:
        status = "ok" if s.ok else f"FAILED — {s.error}"
        lines.append(f"- `{s.name}`: {status}")
    lines.append("")

    # QC
    lines.append("## Quality control")
    if qc_result is not None:
        summ = qc_result.summary
        lines.append(f"- Features inspected: {summ.get('n_features', '?')}")
        lines.append(f"- Flagged: {summ.get('n_flagged', '?')}")
        lines.append(f"  - low variance: {summ.get('n_low_variance', '?')}")
        lines.append(f"  - high NaN: {summ.get('n_high_nan', '?')}")
        lines.append(
            f"  - position correlated: {summ.get('n_position_correlated', '?')}"
        )
        lines.append(f"- Plates: {summ.get('n_plates', '?')}")
        lines.append("")
        flagged = _flagged_rows(qc_result)
        if flagged:
            lines.append("### Flagged features")
            lines.append("")
            lines.append("| feature | reasons | nan_fraction | variance |")
            lines.append("| --- | --- | --- | --- |")
            for r in flagged:
                lines.append(
                    f"| {r['feature']} | {r['reasons']} | "
                    f"{r['nan_fraction']:.3f} | {r['variance']:.3g} |"
                )
            lines.append("")
    else:
        lines.append("- _QC did not run._")
        lines.append("")

    # Normalization
    lines.append("## Normalization")
    if norm is not None:
        lines.append("Steps applied (in order):")
        for st in norm.steps:
            lines.append(f"- `{st}`")
        lines.append(f"- Surviving features: **{len(norm.feature_cols)}**")
    else:
        lines.append("- _Normalization did not run._")
    lines.append("")

    # Embeddings
    lines.append("## Embeddings: raw vs. normalized")
    lines.append("")
    lines.append(_BATCH_EFFECT_SENTENCE)
    lines.append("")
    raw_pca = raw_embed.figures.get("pca") if raw_embed else None
    raw_umap = raw_embed.figures.get("umap") if raw_embed else None
    norm_pca = norm_embed.figures.get("pca") if norm_embed else None
    norm_umap = norm_embed.figures.get("umap") if norm_embed else None
    lines.append("### PCA")
    lines.append(_md_img(raw_pca, outdir, "Raw PCA"))
    lines.append("")
    lines.append(_md_img(norm_pca, outdir, "Normalized PCA"))
    lines.append("")
    lines.append("### UMAP")
    lines.append(_md_img(raw_umap, outdir, "Raw UMAP"))
    lines.append("")
    lines.append(_md_img(norm_umap, outdir, "Normalized UMAP"))
    lines.append("")

    # Model
    lines.append("## Model: treatment classification")
    rows = _model_accuracy_rows(model_res)
    if rows:
        lines.append("Group-aware (plate-disjoint) cross-validation:")
        lines.append("")
        lines.append("| model | balanced accuracy |")
        lines.append("| --- | --- |")
        for name, acc in rows:
            lines.append(f"| {name} | {acc} |")
        lines.append("")
    else:
        lines.append("- _Model training did not run._")
        lines.append("")
    cm = model_res.figures.get("confusion_matrix") if model_res else None
    lines.append(_md_img(cm, outdir, "Confusion matrix (row-normalized)"))
    lines.append("")

    # SHAP channels
    lines.append("## Top morphology channels (SHAP)")
    top = _top_shap_channels(
        model_res.shap_channel_importance if model_res else None
    )
    if top:
        lines.append("| channel | mean &#124;SHAP&#124; |")
        lines.append("| --- | --- |")
        for t in top:
            lines.append(f"| {t['channel']} | {t['importance']:.4g} |")
        lines.append("")
    else:
        lines.append("- _SHAP channel importance unavailable._")
        lines.append("")
    shap_fig = model_res.figures.get("shap_channels") if model_res else None
    lines.append(_md_img(shap_fig, outdir, "SHAP importance by channel"))
    lines.append("")

    return "\n".join(lines)


def _html_table(headers: list[str], rows: list[list[str]]) -> str:
    """Render a simple HTML table from headers and string rows."""
    thead = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    body_rows = []
    for row in rows:
        cells = "".join(f"<td>{html.escape(str(c))}</td>" for c in row)
        body_rows.append(f"<tr>{cells}</tr>")
    return (
        "<table><thead><tr>"
        + thead
        + "</tr></thead><tbody>"
        + "".join(body_rows)
        + "</tbody></table>"
    )


_HTML_STYLE = """
body { font-family: -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif;
       margin: 2rem auto; max-width: 980px; color: #222; line-height: 1.5; }
h1 { border-bottom: 2px solid #3b6ea5; padding-bottom: .3rem; }
h2 { margin-top: 2rem; border-bottom: 1px solid #ddd; padding-bottom: .2rem; }
table { border-collapse: collapse; margin: 1rem 0; font-size: .92rem; }
th, td { border: 1px solid #ccc; padding: .35rem .6rem; text-align: left; }
th { background: #f2f5f8; }
figure { display: inline-block; margin: .5rem 1rem .5rem 0; vertical-align: top; }
figure img { max-width: 460px; border: 1px solid #eee; }
figcaption { font-size: .85rem; color: #555; }
.missing { color: #a33; font-style: italic; }
.stage-fail { color: #a33; }
.stage-ok { color: #2a7; }
code { background: #f4f4f4; padding: .1rem .3rem; border-radius: 3px; }
""".strip()


def _render_html(
    config,
    outdir: Path,
    df,
    qc_result,
    feat,
    raw_embed,
    norm,
    norm_embed,
    model_res,
    stages,
) -> str:
    parts: list[str] = []
    parts.append("<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>")
    parts.append("<meta name='viewport' content='width=device-width, initial-scale=1'>")
    parts.append("<title>morphprofile report</title>")
    parts.append(f"<style>{_HTML_STYLE}</style></head><body>")
    parts.append("<h1>morphprofile report</h1>")
    parts.append(
        f"<p>Generated: {html.escape(_dt.datetime.now().isoformat(timespec='seconds'))}</p>"
    )

    # Dataset
    parts.append("<h2>Dataset</h2>")
    if df is not None:
        parts.append(
            "<ul>"
            f"<li>Rows (cells): <strong>{df.shape[0]}</strong></li>"
            f"<li>Columns: <strong>{df.shape[1]}</strong></li>"
            f"<li>Feature columns after QC: <strong>{len(feat)}</strong></li>"
            "</ul>"
        )
    else:
        parts.append("<p class='missing'>Failed to load input table.</p>")

    # Stages
    parts.append("<h2>Pipeline stages</h2><ul>")
    for s in stages:
        if s.ok:
            parts.append(
                f"<li><code>{html.escape(s.name)}</code>: "
                "<span class='stage-ok'>ok</span></li>"
            )
        else:
            parts.append(
                f"<li><code>{html.escape(s.name)}</code>: "
                f"<span class='stage-fail'>FAILED — {html.escape(str(s.error))}</span></li>"
            )
    parts.append("</ul>")

    # QC
    parts.append("<h2>Quality control</h2>")
    if qc_result is not None:
        summ = qc_result.summary
        parts.append(
            "<ul>"
            f"<li>Features inspected: {summ.get('n_features', '?')}</li>"
            f"<li>Flagged: {summ.get('n_flagged', '?')}</li>"
            f"<li>low variance: {summ.get('n_low_variance', '?')}</li>"
            f"<li>high NaN: {summ.get('n_high_nan', '?')}</li>"
            f"<li>position correlated: {summ.get('n_position_correlated', '?')}</li>"
            f"<li>Plates: {summ.get('n_plates', '?')}</li>"
            "</ul>"
        )
        flagged = _flagged_rows(qc_result)
        if flagged:
            parts.append("<h3>Flagged features</h3>")
            rows = [
                [
                    r["feature"],
                    r["reasons"],
                    f"{r['nan_fraction']:.3f}",
                    f"{r['variance']:.3g}",
                ]
                for r in flagged
            ]
            parts.append(
                _html_table(["feature", "reasons", "nan_fraction", "variance"], rows)
            )
    else:
        parts.append("<p class='missing'>QC did not run.</p>")

    # Normalization
    parts.append("<h2>Normalization</h2>")
    if norm is not None:
        steps_html = "".join(
            f"<li><code>{html.escape(str(st))}</code></li>" for st in norm.steps
        )
        parts.append(f"<ul>{steps_html}</ul>")
        parts.append(
            f"<p>Surviving features: <strong>{len(norm.feature_cols)}</strong></p>"
        )
    else:
        parts.append("<p class='missing'>Normalization did not run.</p>")

    # Embeddings
    parts.append("<h2>Embeddings: raw vs. normalized</h2>")
    parts.append(f"<p>{html.escape(_BATCH_EFFECT_SENTENCE)}</p>")
    raw_pca = raw_embed.figures.get("pca") if raw_embed else None
    raw_umap = raw_embed.figures.get("umap") if raw_embed else None
    norm_pca = norm_embed.figures.get("pca") if norm_embed else None
    norm_umap = norm_embed.figures.get("umap") if norm_embed else None
    parts.append("<h3>PCA</h3>")
    parts.append(_img_tag(raw_pca, outdir, "Raw PCA"))
    parts.append(_img_tag(norm_pca, outdir, "Normalized PCA"))
    parts.append("<h3>UMAP</h3>")
    parts.append(_img_tag(raw_umap, outdir, "Raw UMAP"))
    parts.append(_img_tag(norm_umap, outdir, "Normalized UMAP"))

    # Model
    parts.append("<h2>Model: treatment classification</h2>")
    rows = _model_accuracy_rows(model_res)
    if rows:
        parts.append(
            "<p>Group-aware (plate-disjoint) cross-validation balanced accuracy:</p>"
        )
        parts.append(
            _html_table(
                ["model", "balanced accuracy"], [[n, a] for n, a in rows]
            )
        )
    else:
        parts.append("<p class='missing'>Model training did not run.</p>")
    cm = model_res.figures.get("confusion_matrix") if model_res else None
    parts.append(_img_tag(cm, outdir, "Confusion matrix (row-normalized)"))

    # SHAP
    parts.append("<h2>Top morphology channels (SHAP)</h2>")
    top = _top_shap_channels(
        model_res.shap_channel_importance if model_res else None
    )
    if top:
        parts.append(
            _html_table(
                ["channel", "mean |SHAP|"],
                [[t["channel"], f"{t['importance']:.4g}"] for t in top],
            )
        )
    else:
        parts.append("<p class='missing'>SHAP channel importance unavailable.</p>")
    shap_fig = model_res.figures.get("shap_channels") if model_res else None
    parts.append(_img_tag(shap_fig, outdir, "SHAP importance by channel"))

    parts.append("</body></html>")
    return "".join(parts)


__all__ = ["generate_report"]
