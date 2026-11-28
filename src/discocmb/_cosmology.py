"""Cosmologies as DISCO-EB model instances: checking a batch and keying the grid caches."""

from __future__ import annotations

import discoeb as eb


def as_cosmologies(cosmologies, what: str = "cosmologies") -> list[eb.Model]:
    """Return one DISCO-EB cosmology or a sequence of one model's as a list, else raise ``TypeError``."""

    items = [cosmologies] if isinstance(cosmologies, eb.Model) else cosmologies
    if not isinstance(items, (list, tuple)) or not items:
        items = None
    if items is None or not all(isinstance(c, eb.Model) for c in items):
        raise TypeError(
            f"{what} must be a DISCO-EB cosmology, such as discoeb.LCDM(omega_b=..., ...), "
            f"or a non-empty list of them, not {type(cosmologies).__name__}"
        )
    if len({type(c) for c in items}) > 1:
        raise TypeError(f"{what} must share one model")
    return list(items)


def fiducial(cosmology) -> tuple:
    """Return ``(hashable parameters, model)`` of one cosmology, ``discoeb.LCDM(omega_b=..., ...)``.

    The parameters are the cosmology's as a sorted tuple of ``(name,
    float)``, which the grid caches key on, and the model is its class.
    """

    items = as_cosmologies(cosmology, "the fiducial cosmology")
    if len(items) != 1:
        raise ValueError(
            f"the fiducial cosmology must be one cosmology, got {len(items)}. "
            "Pass cosmologies[0]"
        )
    parameters = tuple(sorted((k, float(v)) for k, v in items[0].to_dict().items()))
    return parameters, type(items[0])


def cosmology_of(parameters, model) -> eb.Model:
    """Return the cosmology of :func:`fiducial`'s ``(parameters, model)``."""

    return model(**dict(parameters))
