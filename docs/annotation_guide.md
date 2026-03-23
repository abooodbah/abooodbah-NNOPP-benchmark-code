# Annotation Guide

The public code bundle assumes annotation inputs that cite stable evidence IDs, preserve paper-level separation, and exclude blinded focal labels from any train or validation surface.

Public annotation exports should:

- reference paper packets and evidence cards by public-safe IDs or repo-relative paths
- record criterion-level evidence IDs and missing-data states
- omit annotator identities, timestamps, and other annotator metadata
- keep hidden comparison history and blinded focal labels out of released files

The judge-adapter utilities in `tools/` expect annotation-derived labels that already satisfy those boundaries.
