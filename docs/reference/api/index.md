# API reference

Every name `polspec` exports, rendered from its own docstrings. A page here
cannot describe a signature the code does not have.

| Name | Page |
| --- | --- |
| [`ColSpec`][polspec.ColSpec] | [Columns](columns.md) |
| [`Bound`][polspec.Bound] | [Columns](columns.md) |
| [`ColRule`][polspec.ColRule] | [Columns](columns.md) |
| [`Check`][polspec.Check] | [Columns](columns.md) |
| [`check`][polspec.check] | [Columns](columns.md) |
| [`col`][polspec.col] | [Predicates](predicates.md) |
| [`lit`][polspec.lit] | [Predicates](predicates.md) |
| [`Pred`][polspec.Pred] | [Predicates](predicates.md) |
| [`TableSpec`][polspec.TableSpec] | [Specs](specs.md) |
| [`FrameSpec`][polspec.FrameSpec] | [Specs](specs.md) |
| [`ForeignKey`][polspec.ForeignKey] | [Specs](specs.md) |
| [`PolymorphicKey`][polspec.PolymorphicKey] | [Specs](specs.md) |
| [`Hierarchy`][polspec.Hierarchy] | [Specs](specs.md) |
| [`Registry`][polspec.Registry] | [Registry](registry.md) |
| [`CatSpec`][polspec.CatSpec] | [Registry](registry.md) |
| [`generate`][polspec.generate] | [Generation](generation.md) |
| [`generate_batches`][polspec.generate_batches] | [Generation](generation.md) |
| [`scan`][polspec.scan] | [Generation](generation.md) |
| [`estimated_size`][polspec.estimated_size] | [Generation](generation.md) |
| [`sink_parquet`][polspec.sink_parquet] | [Generation](generation.md) |
| [`sink_ipc`][polspec.sink_ipc] | [Generation](generation.md) |
| [`sink_csv`][polspec.sink_csv] | [Generation](generation.md) |
| [`sink_ndjson`][polspec.sink_ndjson] | [Generation](generation.md) |
| [`to_yaml`][polspec.to_yaml] | [Files and documents](files.md) |
| [`to_dict`][polspec.to_dict] | [Files and documents](files.md) |
| [`from_dict`][polspec.from_dict] | [Files and documents](files.md) |
| [`FORMAT_VERSION`][polspec.FORMAT_VERSION] | [Files and documents](files.md) |
| [`from_yaml`][polspec.from_yaml] | [Files and documents](files.md) |
| [`to_python`][polspec.to_python] | [Files and documents](files.md) |
| [`to_markdown`][polspec.to_markdown] | [Files and documents](files.md) |
| [`to_mermaid`][polspec.to_mermaid] | [Files and documents](files.md) |
| [`read`][polspec.read] | [Validation](validation.md) |
| [`inspect`][polspec.inspect] | [Validation](validation.md) |
| [`validate`][polspec.validate] | [Validation](validation.md) |
| [`ValidationOptions`][polspec.ValidationOptions] | [Validation](validation.md) |
| [`ValidationReport`][polspec.ValidationReport] | [Validation](validation.md) |
| [`Finding`][polspec.Finding] | [Validation](validation.md) |
| [`FindingCode`][polspec.FindingCode] | [Validation](validation.md) |
| [`FINDING_COLUMN`][polspec.FINDING_COLUMN] | [Validation](validation.md) |
| [`assert_valid`][polspec.assert_valid] | [Testing](testing.md) |
| [`check_pipeline`][polspec.check_pipeline] | [Testing](testing.md) |
| [`strategy`][polspec.strategy] | [Testing](testing.md) |
| [`DriftOptions`][polspec.DriftOptions] | [Drift](drift.md) |
| [`DriftReport`][polspec.DriftReport] | [Drift](drift.md) |
| [`diff`][polspec.diff] | [Drift](drift.md) |
| [`drift`][polspec.drift] | [Drift](drift.md) |
| [`DriftCode`][polspec.DriftCode] | [Drift](drift.md) |
| [`Severity`][polspec.Severity] | [Drift](drift.md) |
| [`DriftFinding`][polspec.DriftFinding] | [Drift](drift.md) |
| [`synthesize`][polspec.synthesize] | [Profiling](profiling.md) |
| [`profile`][polspec.profile] | [Profiling](profiling.md) |
| [`profile_all`][polspec.profile_all] | [Profiling](profiling.md) |
| [`synthesize_all`][polspec.synthesize_all] | [Profiling](profiling.md) |
| [`formats`][polspec.formats] | [Columns](columns.md) |
| [`ProfileOptions`][polspec.ProfileOptions] | [Profiling](profiling.md) |
| [`PolspecError`][polspec.PolspecError] | [Errors](errors.md) |
| [`SpecError`][polspec.SpecError] | [Errors](errors.md) |
| [`GenerationError`][polspec.GenerationError] | [Errors](errors.md) |
| [`ValidationError`][polspec.ValidationError] | [Errors](errors.md) |
| [`MultiValidationError`][polspec.MultiValidationError] | [Errors](errors.md) |
| [`SerializationError`][polspec.SerializationError] | [Errors](errors.md) |
| [`RegistryError`][polspec.RegistryError] | [Errors](errors.md) |

Anything not listed here is internal: it can change in a patch release without
a changelog entry.
