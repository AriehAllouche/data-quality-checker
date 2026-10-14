---
name: Pandas string dtype compatibility
description: Preserve text analysis when pandas infers CSV strings using its dedicated string dtype.
---

**Rule:** Use `pandas.api.types.is_string_dtype` rather than checking only `dtype == object` when identifying text columns.

**Why:** The imported app runs with pandas 3, which infers CSV text as `str`; object-only checks silently skipped whitespace, date-format, and case analysis.

**How to apply:** When changing analysis or cleaning code, test both inferred string columns and explicit object columns. The date parser uses `format="mixed"`, so keep pandas 2.0 or newer.
