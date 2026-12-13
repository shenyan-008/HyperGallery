# PURPOSE: 1d selective re-run — pick the exact file set to (re)process for a dimension + scope (spec §3.2).
# WHEN: read/extend when wiring the "选范围 → 开始" flow or adding a dimension.
# MAINTAIN: scopes = stale | stale_missing(default) | all; orphan signature rows (file no longer in the
#           universe) are excluded; `all`/force-clear is gated by explicit user approval per data_protection §11.
# DO NOT: bulk-clear any database/ here — selective re-run is ADDITIVE (regenerate stale/missing only).
"""Convergence: scope → file ids to process."""
from services import signature_store

SCOPES = ("stale", "stale_missing", "all")


def files_to_process(dimension: str, current_sig: str, universe_ids, scope: str,
                     dep_stale_ids=None, ordered=True) -> list:
    """Return the file_ids to (re)process for `dimension` under `scope`.

    - stale:         files whose stored signature != current (need redo).
    - stale_missing: stale ∪ files with no signature row yet (default convergence target, spec §3.1).
    - all:           the whole universe (force; clearing is gated separately by user approval).
    Orphan rows (a signature for a file not in `universe_ids`) are never returned.

    dep_stale_ids: file_ids whose DEPENDENCY is stale (e.g. for tags, the files whose thumbnail is
    not current). Such a file is treated as stale for THIS dimension too — even if its own signature
    matches — because its artifact was built on an out-of-date input. Only files that already HAVE a
    row for this dimension are added (a file with no row is 'missing', not 'stale').
    """
    if scope not in SCOPES:
        raise ValueError(f"unknown scope {scope!r}; expected one of {SCOPES}")
    universe = set(universe_ids)
    if scope == "all":
        return sorted(universe) if ordered else universe
    stale = set(signature_store.stale_file_ids(dimension, current_sig)) & universe
    if dep_stale_ids:
        present = signature_store.present_file_ids(dimension)
        stale |= (set(dep_stale_ids) & universe & present)
    if scope == "stale":
        return sorted(stale) if ordered else stale
    missing = universe - signature_store.present_file_ids(dimension)
    target = stale | missing
    return sorted(target) if ordered else target  # stale_missing
