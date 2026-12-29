# Contributing to BaoIAD

## How to Add a New Method

1. Register the detector in `MODELS` and add its configuration files under `configs/<method>/`.

2. Add a `MethodEntry` to [the core inventory](../../../baoiad/method_inventory.py) or to `ADAPTER_METHODS` in the [deployment catalog](../../../baoiad/deploy/catalog.py). Include the identifier, display name, family, configuration paths and README path.

3. Link every configuration from `configs/<method>/README.md`. Cite the paper where applicable and the implementation you use. For adapters, link the Anomalib source at the revision in `pyproject.toml`. Describe inputs, required weights, training or fitting, and how to interpret the outputs.

4. Update the [English](../model_zoo.md) and [Chinese](../../zh_cn/model_zoo.md) model indexes in the same order. Link the method name to its README and list the core inventory configurations or all adapter configurations. When adding a method, update the expected counts and run `python -S tools/check_method_inventory.py`.

5. Add tests for the detector's forward pass, loss or fitting procedure, and custom components.

## Code Style and Conventions

BaoIAD follows the **MMEngine** framework conventions:

- **Registry pattern**: All models, datasets, transforms, metrics, and hooks must be registered using the scoped registries in [`baoiad/registry.py`](../../../baoiad/registry.py) (scope `'baoiad'`).
- **Config-driven**: Every experiment is defined by an MMEngine config file. Use `_base_` inheritance from `configs/_base_/` where possible.
- **Detector interface**: Derive detectors from `BaseADModel` in `baoiad.models.base_ad_model` or the appropriate method family. Implement `forward` for the supported `loss`, `predict` and `tensor` modes.
- **Type annotations**: Use Python type hints for function signatures.
- **Imports**: Use absolute imports from `baoiad.*`.

## Testing

Run the test suite with:

```bash
python -m pip install -e ".[dev,adapters]"
pytest tests/
```

For a specific test file:

```bash
pytest tests/test_models/test_detectors/test_patchcore.py
```

Tests should cover at minimum:
- Forward pass with dummy input
- Loss computation (for methods that train)
- Memory bank construction (for feature-memory methods)
- Output shape and dtype correctness

## PR Submission Process

1. **Fork and branch**: Create a feature branch from `master`.
2. **Implement**: Follow the checklist above.
3. **Test locally**: Run `pytest tests/` and verify your method trains and evaluates without errors.
4. **Format**: Run `ruff check --fix baoiad/` to ensure code style compliance.
5. **Document**: Make sure all config READMEs and method entries are updated.
6. **Submit**: Open a pull request with a clear description of the method, its family, and any implementation differences.

### PR Review Criteria

- [ ] Detector registered under `baoiad.MODELS`
- [ ] Config files for MVTec AD (strict) and VisA
- [ ] Method inventory entry added
- [ ] Config README complete
- [ ] Reference implementation and any differences documented
- [ ] Tests passing (`pytest tests/`)
- [ ] No regressions in existing methods
