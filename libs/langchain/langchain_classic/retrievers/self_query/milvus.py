"""Logic for converting internal query language to a valid Milvus boolean expression.

Milvus filters are plain-text boolean expressions, and the values and attribute
names placed into them may come from an LLM (and, through it, from end users).
Every value is therefore rendered as an escaped literal and every attribute is
validated, so that no input can close a string literal or append expression code.
"""

from __future__ import annotations

import math
import re
from typing import Any

from langchain_core.structured_query import (
    Comparator,
    Comparison,
    Operation,
    Operator,
    StructuredQuery,
    Visitor,
)

COMPARATOR_TO_BER = {
    Comparator.EQ: "==",
    Comparator.GT: ">",
    Comparator.GTE: ">=",
    Comparator.LT: "<",
    Comparator.LTE: "<=",
    Comparator.IN: "in",
    Comparator.LIKE: "like",
}

UNARY_OPERATORS = [Operator.NOT]

_RESERVED_WORDS = frozenset(
    {"and", "or", "not", "in", "like", "true", "false", "exists", "is", "null"}
)

# A field name, optionally followed by JSON / array subscripts such as
# `meta["key"]`, `meta['key']` or `arr[0]`. Subscript keys may not contain quotes,
# backslashes, brackets or control characters, so they cannot escape their quotes.
_ATTRIBUTE_RE = re.compile(
    r"""
    (?P<name>\$meta|[A-Za-z_][A-Za-z0-9_]*)
    (?P<subscripts>
        (?:\[(?:\d{1,9}|"[^"'\\\[\]\x00-\x1f\x7f]*"|'[^"'\\\[\]\x00-\x1f\x7f]*')\])*
    )
    """,
    re.VERBOSE,
)

_CONTROL_ESCAPES = {
    "\b": "\\b",
    "\f": "\\f",
    "\n": "\\n",
    "\r": "\\r",
    "\t": "\\t",
}


def _escape_string(value: str) -> str:
    """Escape a string so it can be placed inside a double-quoted Milvus literal."""
    out = []
    for char in value:
        if char in {"\\", '"'}:
            out.append("\\" + char)
        elif char in _CONTROL_ESCAPES:
            out.append(_CONTROL_ESCAPES[char])
        elif ord(char) < 0x20 or ord(char) == 0x7F:  # noqa: PLR2004
            out.append(f"\\u{ord(char):04x}")
        else:
            out.append(char)
    return '"' + "".join(out) + '"'


def _escape_like_prefix(value: str) -> str:
    """Escape `LIKE` wildcards so the value is matched as a literal prefix."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _format_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return _escape_string(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            msg = f"Non-finite float {value!r} is not a valid Milvus filter value."
            raise ValueError(msg)
        return repr(value)
    msg = (
        f"Unsupported value of type {type(value).__name__} for a Milvus filter: "
        f"{value!r}"
    )
    raise ValueError(msg)


def process_value(value: Any, comparator: Comparator) -> str:
    """Render a value as a safe Milvus expression literal.

    Strings are quoted and escaped, `LIKE` values become an escaped prefix pattern,
    and `IN` values become a list literal.

    Args:
        value: The value to convert.
        comparator: The comparator the value is used with.

    Returns:
        The value as a Milvus expression literal.

    Raises:
        ValueError: If the value cannot be represented safely.
    """
    if comparator is Comparator.IN:
        items = value if isinstance(value, (list, tuple)) else [value]
        return "[" + ", ".join(_format_scalar(item) for item in items) + "]"
    if comparator is Comparator.LIKE and isinstance(value, str):
        return _escape_string(_escape_like_prefix(value) + "%")
    return _format_scalar(value)


def _validate_attribute(attribute: str) -> str:
    match = _ATTRIBUTE_RE.fullmatch(attribute) if isinstance(attribute, str) else None
    if (
        match is None
        or attribute.lower() in _RESERVED_WORDS
        or (match.group("name") == "$meta" and not match.group("subscripts"))
    ):
        msg = f"Invalid attribute name for a Milvus filter: {attribute!r}"
        raise ValueError(msg)
    return attribute


class MilvusTranslator(Visitor):
    """Translate Milvus internal query language elements to valid filters."""

    allowed_operators = (Operator.AND, Operator.NOT, Operator.OR)
    """Subset of allowed logical operators."""

    allowed_comparators = (
        Comparator.EQ,
        Comparator.GT,
        Comparator.GTE,
        Comparator.LT,
        Comparator.LTE,
        Comparator.IN,
        Comparator.LIKE,
    )
    """Subset of allowed logical comparators."""

    def _format_func(self, func: Operator | Comparator) -> str:
        self._validate_func(func)
        if isinstance(func, Comparator):
            return COMPARATOR_TO_BER[func]
        return f"{func.value}"

    def visit_operation(self, operation: Operation) -> str:
        """Translate an `Operation`."""
        if operation.operator in UNARY_OPERATORS:
            if len(operation.arguments) != 1:
                msg = (
                    f'"{operation.operator.value}" can have only one argument in Milvus'
                )
                raise ValueError(msg)
            operator = self._format_func(operation.operator)
            return operator + "(" + operation.arguments[0].accept(self) + ")"
        if not operation.arguments:
            msg = f'"{operation.operator.value}" requires at least one argument.'
            raise ValueError(msg)
        operator = self._format_func(operation.operator)
        args = [arg.accept(self) for arg in operation.arguments]
        return "(" + (" " + operator + " ").join(args) + ")"

    def visit_comparison(self, comparison: Comparison) -> str:
        """Translate a `Comparison`."""
        comparator = self._format_func(comparison.comparator)
        attribute = _validate_attribute(comparison.attribute)
        processed_value = process_value(comparison.value, comparison.comparator)
        return "( " + attribute + " " + comparator + " " + processed_value + " )"

    def visit_structured_query(
        self, structured_query: StructuredQuery
    ) -> tuple[str, dict]:
        """Translate a `StructuredQuery`."""
        if structured_query.filter is None:
            kwargs = {}
        else:
            kwargs = {"expr": structured_query.filter.accept(self)}
        return structured_query.query, kwargs


__all__ = ["MilvusTranslator", "process_value"]
