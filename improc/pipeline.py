"""Chain several operations into a pipeline.

Pipeline syntax::

    gray,blur(ksize=9),canny(low=80,high=160)

Steps are separated by commas outside parentheses; parameters inside the
parentheses use ``name=value`` pairs, again separated by commas. Values may
be wrapped in single or double quotes when they contain special characters.
"""

import time

from . import ops


def _split_top_level(text):
    """Split on commas that are not inside parentheses or quotes."""
    parts = []
    current = []
    depth = 0
    quote = None
    for character in str(text):
        if quote:
            current.append(character)
            if character == quote:
                quote = None
            continue
        if character in ("'", '"'):
            quote = character
            current.append(character)
            continue
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
            if depth < 0:
                raise ValueError(f"unbalanced ')' in {text!r}")
        if character == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
            continue
        current.append(character)
    if quote:
        raise ValueError(f"unterminated quote in {text!r}")
    if depth != 0:
        raise ValueError(f"unbalanced '(' in {text!r}")
    parts.append("".join(current).strip())
    return parts


def _unquote(value):
    value = str(value).strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    return value


def parse_kwargs(text):
    """Parse ``"ksize=9, sigma=2"`` into ``{"ksize": "9", "sigma": "2"}``."""
    result = {}
    if text is None or not str(text).strip():
        return result
    for item in _split_top_level(text):
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"expected name=value, got {item!r}")
        key, value = item.split("=", 1)
        key = key.strip().replace("-", "_")
        if not key:
            raise ValueError(f"missing parameter name in {item!r}")
        result[key] = _unquote(value)
    return result


def parse_pipeline(text):
    """Parse a pipeline string into ``[(operation, {param: raw_value}), ...]``."""
    if not str(text).strip():
        raise ValueError("empty pipeline")
    steps = []
    for chunk in _split_top_level(text):
        if not chunk:
            continue
        if "(" in chunk:
            name, rest = chunk.split("(", 1)
            if not rest.endswith(")"):
                raise ValueError(f"unbalanced '(' in step {chunk!r}")
            name = name.strip()
            inner = rest[:-1].strip()
            params = parse_kwargs(inner)
        else:
            if ")" in chunk:
                raise ValueError(f"unexpected ')' in step {chunk!r}")
            name = chunk.strip()
            params = {}
        name = name.replace("_", "-")
        if not name:
            raise ValueError(f"missing operation name in step {chunk!r}")
        steps.append((name, params))
    if not steps:
        raise ValueError("empty pipeline")
    return steps


def validate_pipeline(text):
    """Check operation names, parameter names and required parameters."""
    steps = parse_pipeline(text)
    for name, params in steps:
        if name not in ops.OPERATIONS:
            raise ValueError(
                f"unknown operation {name!r} in pipeline (run --ops to see the list)"
            )
        op = ops.OPERATIONS[name]
        try:
            ops.resolve_params(op.params, params)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from None
    return steps


def pipeline_names(text):
    return [name for name, _ in parse_pipeline(text)]


def describe_pipeline(text):
    return " -> ".join(pipeline_names(text))


def run_pipeline(text, image, source=None, overrides=None):
    """Run every step in order.

    Steps that only report information (``stats``, ``metrics``, ...) leave the
    image unchanged so the pipeline can continue. ``overrides`` (for example
    CLI flags) are applied to every step that declares that parameter.
    Returns ``(result, report)`` where ``report`` is a list of dicts with
    ``step``, ``summary`` and ``seconds`` keys.
    """
    steps = parse_pipeline(text)
    overrides = dict(overrides or {})
    current = image
    report = []
    for name, raw_params in steps:
        params = dict(raw_params)
        op = ops.OPERATIONS.get(name)
        if overrides and op is not None:
            allowed = {param.name for param in op.params}
            for key, value in overrides.items():
                if key in allowed:
                    params[key] = value
        started = time.perf_counter()
        try:
            result, summary = ops.run_named(
                name, current, params, source=source, strict=True
            )
        except ValueError as exc:
            message = str(exc)
            if name in message:
                raise
            raise ValueError(f"{name}: {message}") from None
        elapsed = time.perf_counter() - started
        report.append(
            {"step": name, "summary": summary or "", "seconds": elapsed}
        )
        if result is not None:
            current = result
    return current, report
