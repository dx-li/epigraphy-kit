# Contributing to epigraphy-kit

**English** | [简体中文](CONTRIBUTING.zh-CN.md)

Thank you for your interest in contributing to `epigraphy-kit`!

## Development Setup

We recommend [uv](https://docs.astral.sh/uv/) for fast, reproducible environments:

```bash
git clone https://github.com/dx-li/epigraphy-kit.git
cd epigraphy-kit
uv run --with pytest pytest
```

Or with standard `pip`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Guidelines

- **Keep tests self-contained and offline.** Unit tests must generate synthetic images or use mock HTTP openers rather than committing copyrighted scans, private artifact photos, or making live network requests.
- **Respect public archives.** When adding new corpus adapters, always support local disk caching, reasonable request delays, and an explicit `User-Agent`.
- **Type hints & docstrings.** All public functions and dataclasses should carry clear type annotations and concise docstrings explaining parameter scales and units.
- **Cross-platform paths and fonts.** Never hard-code OS-specific font paths without a fallback (use `epigraphy_kit.sheets.load_label_font`).

## Submitting Changes

1. Fork the repository and create a feature branch (`git checkout -b feat/my-feature`).
2. Add or update unit tests covering your changes.
3. Verify the full test suite passes (`pytest`).
4. Open a pull request with a concise description of the motivation and validation results.
