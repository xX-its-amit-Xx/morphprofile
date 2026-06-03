# morphprofile &harr; pycytominer integration

[pycytominer](https://github.com/cytomining/pycytominer) is the de-facto toolkit
for processing Cell Painting profiles. morphprofile is designed to **compose**
with it rather than replace it: both use the `Metadata_` column convention and
both follow the `normalize -> feature_select` workflow, so profiles flow between
the two tools with no reshaping.

`pycytominer` is an **optional** dependency of morphprofile (it lives in the
`full` extra and is *not* required). Install it to run the live examples:

```bash
pip install pycytominer
```

The companion script `pycytominer_integration.py` runs all three demos below;
every pycytominer call is lazily imported and guarded, so the script also runs
(printing the equivalent pycytominer code) when pycytominer is absent.

---

## (a) Consume a pycytominer-normalized profile directly

A profile produced by `pycytominer.normalize(...)` is already `Metadata_`-
prefixed, which is exactly what morphprofile expects. No conversion is needed —
hand it straight to `morphprofile.io`:

```python
import pycytominer
from morphprofile import io

normalized = pycytominer.normalize(
    profiles=profile,
    features=features,
    meta_features="infer",
    samples="Metadata_Treatment == 'DMSO'",   # anchor to negative controls
    method="mad_robustize",
)

feature_cols, meta_cols = io.split_columns(normalized)   # auto-detect Metadata_
io.validate_features(normalized, feature_columns=feature_cols, metadata_columns=meta_cols)
```

From here every morphprofile entrypoint (`qc.run_qc`, `embed.run_embedding`,
`model.train_and_evaluate`) accepts `normalized` as-is.

---

## (b) Map `normalize_table` onto pycytominer, side by side

morphprofile's `normalize.normalize_table` *is* the pycytominer
`normalize -> feature_select` workflow with a pure numpy/sklearn fallback. The
two are interchangeable:

| morphprofile | pycytominer |
| ------------ | ----------- |
| `config.normalize.method = "mad_robustize"` | `pycytominer.normalize(..., method="mad_robustize")` |
| `config.normalize.use_negative_controls = True` | `samples="Metadata_Treatment == 'DMSO'"` |
| `config.normalize.groupby = "Metadata_Plate"` | per-plate normalization |
| `config.normalize.feature_select.operations` | `pycytominer.feature_select(..., operation=[...])` |

```python
# morphprofile
from morphprofile.normalize import normalize_table
result = normalize_table(profile, config)        # result.data, result.feature_cols, result.steps

# pycytominer equivalent
pcm = pycytominer.normalize(profile, features, samples="Metadata_Treatment == 'DMSO'",
                            method="mad_robustize")
pcm = pycytominer.feature_select(pcm, features,
                                 operation=["variance_threshold",
                                            "correlation_threshold",
                                            "drop_na_columns"])
```

In fact, when `config.normalize.use_pycytominer` is `true` **and** pycytominer is
installed, `normalize_table` delegates to pycytominer internally (inside a
guarded `try/except`), and otherwise runs the equivalent numpy fallback — so you
get identical results whether or not pycytominer is present.

---

## (c) Hand QC-filtered features back to pycytominer

Use morphprofile's QC to curate a feature list, then continue in pycytominer:

```python
from morphprofile import qc

qc_result = qc.run_qc(profile, config)            # flag low-var / high-NaN / edge features
reduced, kept_features = qc.apply_qc(profile, config, qc_result)   # config.qc.drop_flagged = True

pcm = pycytominer.normalize(
    profiles=reduced,
    features=kept_features,                        # the QC-curated feature list
    meta_features="infer",
    samples="Metadata_Treatment == 'DMSO'",
    method="standardize",
)
```

This lets you use morphprofile's QC flagging (variance, NaN, and
position/edge-correlation rules) as a pre-filter in an otherwise
pycytominer-based pipeline.

---

## Run it

```bash
python cookbook/integration/pycytominer_integration.py
```

With pycytominer installed you'll see the real pycytominer outputs; without it,
the script prints the equivalent pycytominer code and the install command.
