"""Trusted integrity pins for locked totals research model VERSIONS (hash comparison only; no configuration overrides).

``TRUSTED_VERSIONS`` maps an exact model version to the SHA256 of all three of its artifact files. The pins are
version-controlled and reviewed; nothing at runtime - no environment variable, database field or recorded hash - can
add to, change or override them. For a pinned version:

    * ``TotalsPredictor`` refuses to load (and therefore to predict or record) unless ALL three files match;
      ``verify()`` re-checks them before every recorded row;
    * the confidence engine trusts a prediction of that version only if the hashes recorded with it and the files on
      disk match ALL three pins - a recorded hash never overrides a pin, and editing several files together cannot
      turn a pinned version into an unpinned one (the pin is keyed by the version name, not by file contents).

Versions that are not listed are unpinned: they rely on the hashes recorded with each of their predictions.

t002 hashes: taken read-only from the locked artifact files on 2026-11-17 and cross-checked against (a) the baseline
recorded on 2026-11-16 before the totals tracking work and (b) the model and hold-out hashes stored with the eight live
t002 research predictions (identical in all three sources).
"""

from __future__ import annotations

from pathlib import Path

PIN_FIELDS = ("holdout_sha256", "metadata_sha256", "model_sha256")

TRUSTED_VERSIONS: dict[str, dict[str, str]] = {
    "t002_20261116-111426": {
        "holdout_sha256": "e1cbe8b7bf30d43afe9ea05c785c2423483b6856884ae7bee11db6b9f4ff4af5",
        "metadata_sha256": "a3226a286e079a04c4d4e45ff41c95d3556f9c305cc7966ae1b1360f0af959e2",
        "model_sha256": "5f292dd4dff59acd49cd7591a12a599686c917ffa97513f89f4464f693832ec7",
    },
}


class ModelVersionError(FileNotFoundError):
    """The requested totals model version does not name an existing model folder EXACTLY."""


def exact_version_folder(root: Path, version) -> str:
    """``version`` itself if it is exactly the name of an existing folder in ``root``. Windows resolves case variants
    and names with trailing dots or spaces to the same folder; such spellings - and anything that is not a plain
    folder name (empty, path separators, '..') - are refused, never silently canonicalised."""
    root = Path(root)
    names = {p.name for p in root.iterdir() if p.is_dir()} if root.is_dir() else set()
    if not isinstance(version, str) or version not in names:
        raise ModelVersionError(f"totals model version {version!r} does not exactly match an existing model folder in "
                                f"{root}; case variants and trailing dots or spaces are not accepted")
    return version


class PinIntegrityError(RuntimeError):
    """A model version name or the pin registry cannot be trusted (alias of a pinned name, ambiguous registry,
    or pinned files that do not match). Nothing is loaded, predicted or recorded."""


def canonical_key(version: str) -> str:
    """Comparison key that is safe against Windows path aliases: case-insensitive, trailing spaces and dots removed
    (Windows resolves 'T002_x', 't002_x.' and 't002_x ' to the same folder as 't002_x')."""
    return str(version).casefold().rstrip(" .")


def _canonical_index() -> dict[str, str]:
    """canonical key -> exact pinned name. Two pins that collide under canonicalisation make the registry ambiguous
    and are refused outright (never resolved to either)."""
    index: dict[str, str] = {}
    for name in TRUSTED_VERSIONS:
        key = canonical_key(name)
        if key in index:
            raise PinIntegrityError(f"ambiguous pin registry: {index[key]!r} and {name!r} are the same version under "
                                    "case/trailing-character canonicalisation")
        index[key] = name
    return index


def version_pin(version: str | None) -> dict[str, str] | None:
    """The trusted hashes of a pinned model version, or None if the version is genuinely unpinned.

    A name that canonicalises to a pinned version but is not its exact name (e.g. 'T002_20261116-111426' or
    't002_20261116-111426.') is an alias: it raises ``PinIntegrityError`` - it is never treated as unpinned."""
    if not version:
        return None
    exact = _canonical_index().get(canonical_key(version))
    if exact is None:
        return None
    if exact != version:
        raise PinIntegrityError(f"model version {version!r} is an alias of pinned version {exact!r}; only the exact "
                                "pinned name is accepted")
    return TRUSTED_VERSIONS[exact]


def pin_mismatches(version: str | None, holdout_sha256: str | None, metadata_sha256: str | None,
                   model_sha256: str | None) -> list[str]:
    """Names of the pinned files whose hash differs from the pin (empty if the version is unpinned or all match).
    A missing (None) hash counts as a mismatch for a pinned version."""
    pin = version_pin(version)
    if not pin:
        return []
    got = {"holdout_sha256": holdout_sha256, "metadata_sha256": metadata_sha256, "model_sha256": model_sha256}
    return [f for f in PIN_FIELDS if got[f] != pin[f]]
