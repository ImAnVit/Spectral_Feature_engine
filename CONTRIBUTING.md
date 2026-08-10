# Contributing to Spectral Feature Engine

Thank you for your interest in contributing to the **Spectral Feature Engine** project. This document provides guidelines for contributing to the repository, reporting issues, and maintaining code quality.

---

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [Running Tests](#running-tests)
- [Code Style](#code-style)
- [Adding New Features](#adding-new-features)
- [Adding New Tests](#adding-new-tests)
- [Documentation](#documentation)
- [Commit Guidelines](#commit-guidelines)
- [Pull Request Process](#pull-request-process)
- [Reporting Issues](#reporting-issues)

---

## Code of Conduct

By participating in this project, you agree to maintain a respectful, inclusive, and constructive environment. Harassment, discrimination, or any form of unprofessional conduct will not be tolerated.

---

## Getting Started

1. **Fork the repository** on GitHub.
2. **Clone your fork** locally:
   ```bash
   git clone https://github.com/<your-username>/spectral_feature_engine.git
   cd spectral_feature_engine
   ```
3. **Create a feature branch**:
   ```bash
   git checkout -b feature/your-feature-name
   ```

---

## Development Setup

```bash
# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt

# Install development dependencies (optional)
pip install pytest
```

---

## Running Tests

The repository contains **81 unit tests** across 7 test modules. Run the full suite with:

```bash
python -m pytest tests/ -v
```

Run a single test module:

```bash
python -m pytest tests/test_feature_selection.py -v
```

**All tests must pass before submitting a pull request.**

---

## Code Style

- **Python version:** 3.12+
- **Formatting:** Follow [PEP 8](https://peps.python.org/pep-0008/) conventions
- **Type hints:** Use type annotations for all function signatures
- **Docstrings:** Use NumPy-style docstrings (see existing modules for examples)
- **Line length:** Keep lines under 100 characters where practical
- **Imports:** Group standard library, third-party, and local imports

### Naming Conventions

- **Modules:** `snake_case.py`
- **Functions/variables:** `snake_case`
- **Classes:** `CamelCase`
- **Constants:** `UPPER_SNAKE_CASE`

---

## Adding New Features

When adding a new feature-engineering module or extending an existing one:

1. **Follow the existing module structure** — each module should have:
   - A comprehensive module docstring explaining purpose and pipeline position
   - Logging setup
   - Column-name constants
   - Feature calculation functions
   - An orchestration function (`process_all_spectra` or equivalent)
   - A save function
   - A CLI entry point (`main()`)

2. **Preserve reproducibility**:
   - Use fixed random seeds where stochastic operations occur
   - Persist any categorical encodings to `metadata/feature_encodings.json`
   - Document all parameters in the module docstring

3. **Do not modify the original `processed_feature_table.csv`** — new modules should produce separate output files.

4. **Update the feature dictionary** (`metadata/feature_dictionary.csv`) with descriptions of any new features.

5. **Update the feature groups** (`metadata/feature_groups.json`) to include new features in the appropriate group.

---

## Adding New Tests

Each feature module should have a corresponding test file in `tests/`:

- `test_spectral_statistics_features.py`
- `test_absorption_features.py`
- `test_complexity_features.py`
- `test_chemistry_features.py`
- `test_build_processed_feature_table.py`
- `test_dataset_validator.py`
- `test_feature_selection.py`

Test guidelines:

- Use synthetic data where possible (see existing tests for patterns)
- Test edge cases: empty spectra, NaN values, constant spectra, missing metadata
- Test that identifier columns are preserved
- Test that quality flags are set correctly
- Test that output files have the expected columns and structure

---

## Documentation

- **README.md** — Update if you change the pipeline, add modules, or modify usage instructions
- **Module docstrings** — Keep them accurate and comprehensive
- **Feature dictionary** — Add entries for any new features
- **Reports** — Generated reports in `reports/` should be reproducible

---

## Commit Guidelines

- Use **clear, descriptive commit messages** that explain *what* and *why*
- Reference issue numbers where applicable (e.g., `Fixes #12`)
- Keep commits focused on a single logical change
- Use conventional commit prefixes where helpful:
  - `feat:` — new feature
  - `fix:` — bug fix
  - `docs:` — documentation changes
  - `test:` — test changes
  - `refactor:` — code refactoring
  - `chore:` — maintenance tasks

---

## Pull Request Process

1. **Ensure all tests pass** before submitting.
2. **Update documentation** (README, docstrings, feature dictionary) as needed.
3. **Describe your changes** in the PR description:
   - What problem does this solve?
   - How does it work?
   - What tests were added/changed?
   - Any breaking changes?
4. **Keep PRs focused** — one logical change per PR.
5. **Respond to review feedback** promptly.

---

## Reporting Issues

When reporting a bug or feature request, please include:

- **Bug reports:**
  - Python version and environment
  - Steps to reproduce
  - Expected behavior
  - Actual behavior
  - Any error messages or tracebacks

- **Feature requests:**
  - Clear description of the proposed feature
  - Motivation and use case
  - Any relevant scientific context

---

## License

By contributing to this project, you agree that your contributions will be licensed under the [MIT License](LICENSE).