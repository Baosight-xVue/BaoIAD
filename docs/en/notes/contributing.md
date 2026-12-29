# Contributing to BaoIAD

## How to Add a New Method

Adding a new method to BaoIAD involves several steps. Follow this checklist to ensure completeness.

### Checklist

1. **Implement the detector** — Create a new detector module under `baoiad/models/detectors/` and register it with the `MODELS` registry in `baoiad/registry.py`.

2. **Create configs** — Add config files under `configs/<method>/`:
   - `configs/<method>/<method>_<backbone>_<resolution>_mvtec_strict.py` — MVTec AD strict config
   - `configs/<method>/<method>_<backbone>_<resolution>_visa.py` — VisA unified config
   - `configs/<method>/README.md` — Config README (see requirements below)

3. **Update `baoiad/method_inventory.py`** — Add a `MethodEntry` to the `METHODS` tuple with the correct slug, display name, family, config paths, and README path.

4. Document preprocessing, training and scoring in the method README.

5. **Add tests** — Add unit tests under `tests/` covering the new detector's forward pass, loss computation, and any custom components.

6. **Update documentation** — Update relevant docs pages (method zoo, FAQ, etc.) to reflect the new method.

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
