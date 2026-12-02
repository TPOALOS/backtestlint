# Changelog

## 1.1.0

- BL008 catches `reindex(method="bfill")` and `asfreq(method="bfill")`; BL002 catches `center=1`.
- Files saved with a byte order mark are analysed instead of failing.
- New rule BL015 (two-sided-filter): zero-phase and centred smoothers (`filtfilt`, `sosfiltfilt`, `savgol_filter`, the Hodrick-Prescott filter, LOWESS, `scipy.ndimage` filters, `np.convolve(mode="same")`) make every smoothed value depend on later data.
- BL014 also catches the implicit K-fold in `cross_val_score`, `cross_validate`, `cross_val_predict`, `GridSearchCV`, `RandomizedSearchCV` and friends when `cv` is an integer or left out.
- Use it as a [pre-commit](https://pre-commit.com) hook (`.pre-commit-hooks.yaml`) or as a GitHub Action (`action.yml`), with optional SARIF output for code scanning.
- Packaging: SPDX licence metadata (`license = "MIT"`), which setuptools will require from February 2027.

## 1.0.0

First release.

- 14 rules for look-ahead bias and data leakage (negative shifts, centered windows, same-bar execution, shuffled splits, fit-before-split, full-sample statistics, backward fill, forward joins, survivorship, and more).
- AST-based; Python files and Jupyter notebooks (cell numbers in messages).
- Text, JSON and SARIF output; inline `# backtestlint: ignore[RULE]` and `# backtestlint: ignore-file`.
- Severity and confidence filters; `rules` and `explain` commands.
