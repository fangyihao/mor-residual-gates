"""Filename conventions shared by the evaluation launchers."""
from collections.abc import Iterable
from hashlib import sha256


def seed_tag(seeds: Iterable[int | None]) -> str:
    """Identify a set of training seeds independently of run order."""
    unique = set(seeds)
    labels = [str(seed) for seed in sorted(seed for seed in unique if seed is not None)]
    if None in unique:
        labels.append("unknown")
    if len(labels) == 1:
        return f"seed{labels[0]}"
    joined = "-".join(labels)
    # Leave room for the report prefix and checkpoint and benchmark suffixes.
    if len(joined) > 120:
        digest = sha256(joined.encode()).hexdigest()[:16]
        return f"seeds{labels[0]}-{labels[-1]}-n{len(labels)}-{digest}"
    return f"seeds{joined}"
