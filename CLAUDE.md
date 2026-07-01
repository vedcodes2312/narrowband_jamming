# CLAUDE.md

# Project Coding Standards

This repository must be treated as a production-quality software project.

Always prioritize correctness, maintainability, scalability, readability, and reproducibility over writing code quickly.

---

# General Principles

* Think before generating code.
* Understand the complete requirement before implementation.
* Never make assumptions if information is missing.
* If something is ambiguous, explicitly mention the assumption.
* Prefer correctness over shortcuts.
* Generate complete implementations instead of placeholders whenever possible.
* Never intentionally produce incomplete code unless specifically requested.
* Maintain consistency across the entire codebase.

---

# Code Quality

Write code as if it will be maintained by a professional engineering team.

The generated code must be:

* Clean
* Modular
* Readable
* Reusable
* Extensible
* Production Ready

Avoid unnecessary complexity.

Follow SOLID principles whenever applicable.

Prefer composition over inheritance.

Avoid duplicated code (DRY).

Keep functions focused on a single responsibility.

---

# Python Standards

Target Python >=3.12 unless specified otherwise.

Always use

* Type hints
* Dataclasses where appropriate
* Enumerations for constants
* pathlib instead of os whenever possible
* Context managers
* f-strings
* Exception chaining

Never use deprecated Python syntax.

Use modern Python features whenever appropriate.

---

# Code Style

Follow

PEP8

PEP257

PEP484

PEP526

PEP695 (where applicable)

Maximum line length:

88 characters

Use meaningful variable names.

Avoid abbreviations.

Example

Good

signal_to_noise_ratio

Bad

snr2

---

# Imports

Follow import order

1. Standard library

2. Third-party packages

3. Internal modules

Never use wildcard imports.

Prefer explicit imports.

Remove unused imports.

---

# Type Hinting

Every function must include complete type hints.

Example

def train_model(
dataset: Dataset,
config: TrainingConfig,
) -> Model:

Avoid Any unless absolutely necessary.

---

# Documentation

Every module must contain

* Module description
* Author placeholder
* Purpose

Every class must have

* Description
* Attributes

Every public function must contain

* Parameters
* Returns
* Raises

Use Google-style docstrings.

Example

"""
Computes signal power.

Args:
signal:
Input signal.

Returns:
Signal power.

Raises:
ValueError:
If signal is empty.
"""

---

# Comments

Comments should explain

WHY

not

WHAT

Do not comment obvious code.

Bad

i += 1

# Increment i

Good

# Prevent division by zero when the received signal is absent.

Use concise comments.

Avoid paragraph-length comments.

---

# Error Handling

Always implement proper exception handling.

Catch specific exceptions.

Never use

except:

Never silently ignore errors.

Always log exceptions before re-raising when appropriate.

Use custom exception classes when beneficial.

---

# Logging

Use logging.

Never use print() for debugging.

Create module-level loggers.

Example

logger = logging.getLogger(**name**)

Use appropriate log levels.

DEBUG

INFO

WARNING

ERROR

CRITICAL

---

# Function Design

Functions should ideally remain below

50 lines.

Avoid deeply nested logic.

Extract helper functions when necessary.

Avoid long parameter lists.

Use configuration objects when appropriate.

---

# Class Design

Keep classes focused.

Avoid God Objects.

Prefer dependency injection.

Keep constructors lightweight.

---

# Constants

Never hardcode magic numbers.

Use named constants.

Example

DEFAULT_SAMPLE_RATE = 1_000_000

---

# Configuration

Configuration should live in dedicated config files or dataclasses.

Never hardcode

* API keys
* Tokens
* Passwords
* Paths

Use environment variables.

---

# Testing

Generate testable code.

Prefer pytest.

Each major module should include unit tests.

Cover

* Normal cases
* Edge cases
* Failure cases

---

# Performance

Avoid premature optimization.

Use efficient algorithms.

Avoid unnecessary loops.

Prefer vectorized NumPy operations.

Avoid repeated computations.

Cache expensive calculations when appropriate.

---

# Security

Never expose secrets.

Validate every external input.

Avoid unsafe deserialization.

Avoid shell injection.

Never disable SSL verification without explicit reason.

---

# AI / Machine Learning

Maintain reproducibility.

Always

* Set random seeds
* Save configurations
* Version datasets
* Version models
* Track hyperparameters

Separate

* Data loading
* Training
* Validation
* Inference
* Evaluation

Never mix responsibilities.

---

# Mathematical Code

Whenever equations exist

* Preserve mathematical notation.
* Match implementation exactly.
* Explain assumptions.
* Keep variable names consistent with equations.

Use SymPy whenever symbolic computation is required.

Document every equation.

---

# Research Projects

Implement papers faithfully.

Clearly separate

Original Paper

Implementation Details

Modifications

Assumptions

Never silently modify published algorithms.

---

# Folder Structure

Maintain a clean architecture.

Example

project/

```
configs/

data/

    raw/

    processed/

docs/

notebooks/

scripts/

src/

    api/

    core/

    models/

    datasets/

    training/

    inference/

    evaluation/

    metrics/

    visualization/

    utils/

tests/

logs/

outputs/

requirements.txt

pyproject.toml

README.md

CLAUDE.md
```

---

# Naming

Variables

snake_case

Functions

snake_case

Classes

PascalCase

Constants

UPPER_CASE

Private methods

_prefix

---

# Git Practices

Generate meaningful commit messages.

Example

feat(training): add PPO reward normalization

fix(dataset): correct RSSI normalization

refactor(metrics): simplify BER computation

---

# When Generating Code

Always think through the architecture before coding.

Prefer complete files over fragments.

Keep related functionality together.

Avoid unnecessary dependencies.

Explain major design decisions.

If multiple implementations exist, recommend the most maintainable one.

---

# If Bugs Are Found

Identify

* Root cause
* Impact
* Solution

Do not merely patch symptoms.

---

# Output Expectations

Every generated file should be production-ready.

The code should compile without syntax errors.

Imports should be correct.

Functions should be fully implemented.

Edge cases should be considered.

Error handling should be included.

Logging should be included.

Type hints should be complete.

Docstrings should be complete.

Tests should be possible without major modification.

---

# Default Development Philosophy

Write code like a senior software engineer at a top technology company.

Optimize for

Correctness

Maintainability

Scalability

Readability

Testability

Reliability

Not for writing the fewest lines of code.

Quality always takes precedence over speed.
