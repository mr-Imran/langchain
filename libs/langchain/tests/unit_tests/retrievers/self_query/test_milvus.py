from typing import Any

import pytest
from langchain_core.structured_query import (
    Comparator,
    Comparison,
    FilterDirective,
    Operation,
    Operator,
    StructuredQuery,
)

from langchain_classic.retrievers.self_query.milvus import (
    MilvusTranslator,
    process_value,
)

DEFAULT_TRANSLATOR = MilvusTranslator()


@pytest.mark.parametrize(
    ("value", "comparator", "expected"),
    [
        ("foo", Comparator.EQ, '"foo"'),
        (1, Comparator.EQ, "1"),
        (1.5, Comparator.GT, "1.5"),
        (True, Comparator.EQ, "true"),
        (False, Comparator.EQ, "false"),
        ("ab", Comparator.LIKE, '"ab%"'),
        (["a", "b"], Comparator.IN, '["a", "b"]'),
        ((1, 2), Comparator.IN, "[1, 2]"),
        ("a", Comparator.IN, '["a"]'),
    ],
)
def test_process_value(value: Any, comparator: Comparator, expected: str) -> None:
    assert process_value(value, comparator) == expected


@pytest.mark.parametrize(
    ("value", "comparator", "expected"),
    [
        ('A" or tenant like "B', Comparator.EQ, r'"A\" or tenant like \"B"'),
        ('A" ) or ( tenant != "', Comparator.EQ, r'"A\" ) or ( tenant != \""'),
        ("A\\", Comparator.EQ, r'"A\\"'),
        ("a\nb\tc\x00", Comparator.EQ, r'"a\nb\tc\u0000"'),
        ("%", Comparator.LIKE, r'"\\%%"'),
        ("a_b", Comparator.LIKE, r'"a\\_b%"'),
        (['x"', "y\\"], Comparator.IN, r'["x\"", "y\\"]'),
    ],
)
def test_process_value_escapes(
    value: Any, comparator: Comparator, expected: str
) -> None:
    assert process_value(value, comparator) == expected


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), {"type": "date"}, object(), None]
)
def test_process_value_rejects_unsupported(value: Any) -> None:
    with pytest.raises(ValueError, match=r"Milvus filter value|Unsupported value"):
        process_value(value, Comparator.EQ)


def test_visit_comparison() -> None:
    comp = Comparison(comparator=Comparator.LT, attribute="foo", value=4)
    assert DEFAULT_TRANSLATOR.visit_comparison(comp) == "( foo < 4 )"


@pytest.mark.parametrize(
    "attribute",
    ["foo", "_foo1", 'meta["key"]', "meta['a b']", "arr[0]", '$meta["k"]["j"]'],
)
def test_valid_attributes(attribute: str) -> None:
    comp = Comparison(comparator=Comparator.EQ, attribute=attribute, value=1)
    assert DEFAULT_TRANSLATOR.visit_comparison(comp) == f"( {attribute} == 1 )"


@pytest.mark.parametrize(
    "attribute",
    [
        "",
        "1foo",
        "foo bar",
        "tenant == 'B' or tenant",
        'meta["a"] or meta["b"]',
        'meta["a\\"]',
        "meta['a\"']",
        "$meta",
        "true",
        "OR",
        "foo)",
    ],
)
def test_invalid_attributes(attribute: str) -> None:
    comp = Comparison(comparator=Comparator.EQ, attribute=attribute, value=1)
    with pytest.raises(ValueError, match="Invalid attribute name"):
        DEFAULT_TRANSLATOR.visit_comparison(comp)


def test_visit_operation() -> None:
    op = Operation(
        operator=Operator.AND,
        arguments=[
            Comparison(comparator=Comparator.LT, attribute="foo", value=2),
            Comparison(comparator=Comparator.EQ, attribute="bar", value="baz"),
        ],
    )
    assert (
        DEFAULT_TRANSLATOR.visit_operation(op) == '(( foo < 2 ) and ( bar == "baz" ))'
    )


def test_visit_operation_not() -> None:
    op = Operation(
        operator=Operator.NOT,
        arguments=[Comparison(comparator=Comparator.EQ, attribute="foo", value=2)],
    )
    assert DEFAULT_TRANSLATOR.visit_operation(op) == "not(( foo == 2 ))"


@pytest.mark.parametrize(
    ("operator", "n_args"), [(Operator.NOT, 0), (Operator.NOT, 2), (Operator.AND, 0)]
)
def test_visit_operation_rejects_bad_arity(operator: Operator, n_args: int) -> None:
    args: list[FilterDirective] = [
        Comparison(comparator=Comparator.EQ, attribute="foo", value=i)
        for i in range(n_args)
    ]
    with pytest.raises(ValueError, match="argument"):
        DEFAULT_TRANSLATOR.visit_operation(Operation(operator=operator, arguments=args))


def test_visit_structured_query() -> None:
    query = "What is the capital of France?"
    assert DEFAULT_TRANSLATOR.visit_structured_query(
        StructuredQuery(query=query, filter=None)
    ) == (query, {})

    comp = Comparison(comparator=Comparator.EQ, attribute="foo", value="1")
    assert DEFAULT_TRANSLATOR.visit_structured_query(
        StructuredQuery(query=query, filter=comp)
    ) == (query, {"expr": '( foo == "1" )'})


def test_and_merged_tenant_filter_cannot_be_bypassed() -> None:
    """Regression test for the cross-tenant breakout reported in #42263."""
    hard = Comparison(comparator=Comparator.EQ, attribute="tenant", value="A")
    llm = Comparison(
        comparator=Comparator.EQ, attribute="tenant", value='A" ) or ( tenant != "'
    )
    expr = DEFAULT_TRANSLATOR.visit_operation(
        Operation(operator=Operator.AND, arguments=[hard, llm])
    )
    assert expr == r'(( tenant == "A" ) and ( tenant == "A\" ) or ( tenant != \"" ))'
