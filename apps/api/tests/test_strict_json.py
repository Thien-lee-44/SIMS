import pytest

from incident_platform.contracts.strict_json import (
    MAX_JSON_DEPTH,
    MAX_SAFE_INTEGER,
    InvalidJsonError,
    find_json_value_problem,
    strict_json_loads,
)


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        ('{"a": 1, "a": 2}', "DUPLICATE_JSON_KEY"),
        ('{"outer": {"a": 1, "a": 1}}', "DUPLICATE_JSON_KEY"),
        ('{"a": NaN}', "NON_FINITE_NUMBER"),
        ('{"a": -Infinity}', "NON_FINITE_NUMBER"),
        ('{"a": 1e400}', "NON_FINITE_NUMBER"),
        ('{"a": 9007199254740992}', "UNSAFE_INTEGER"),
        ('{"a": -9007199254740992}', "UNSAFE_INTEGER"),
        ('{"a": 1e20}', "UNSAFE_INTEGER"),
        ('{"a": 9007199254740992.0}', "UNSAFE_INTEGER"),
        # Tokens past int()'s 4300-digit limit used to escape as a bare ValueError.
        pytest.param('{"a": ' + "9" * 5000 + "}", "UNSAFE_INTEGER", id="5000-digit-integer"),
        ('{"a": -' + "9" * 17 + "}", "UNSAFE_INTEGER"),
        ('{"a": 1,}', "INVALID_JSON"),
        (b'{"a": "\xff"}', "INVALID_JSON"),
        # Only UTF-8 without a byte order mark (RFC 8259 §8.1, I-JSON §2.1).
        ('{"a": 1}'.encode("utf-16"), "INVALID_JSON"),
        ('{"a": 1}'.encode("utf-16-le"), "INVALID_JSON"),
        ('{"a": 1}'.encode("utf-32"), "INVALID_JSON"),
        (b'\xef\xbb\xbf{"a": 1}', "INVALID_JSON"),
        ('\ufeff{"a": 1}', "INVALID_JSON"),
        ('{"a": "\\ud800"}', "INVALID_UNICODE"),
        ('{"a": ["ok", "\\udc00"]}', "INVALID_UNICODE"),
        ('{"\\ud800": 1}', "INVALID_UNICODE"),
        # Used to raise RecursionError from the standard decoder.
        pytest.param("[" * 100_000 + "]" * 100_000, "JSON_TOO_DEEP", id="100000-deep-array"),
        # Finite floats beyond ±(2^53−1) are integer-valued and already rounded; the
        # exponent forms never reach the integer parser.
        pytest.param('{"v": 9007199254740993.0}', "UNSAFE_INTEGER", id="rounded-decimal"),
        pytest.param('{"v": 1e20}', "UNSAFE_INTEGER", id="exponent"),
        pytest.param('{"v": -1E20}', "UNSAFE_INTEGER", id="negative-exponent-form"),
        pytest.param('{"v": 9.007199254740992e15}', "UNSAFE_INTEGER", id="just-past-the-limit"),
        pytest.param('{"v": 1.7e308}', "UNSAFE_INTEGER", id="largest-finite-range"),
        pytest.param('{"a": ' * (MAX_JSON_DEPTH + 1) + "1" + "}" * (MAX_JSON_DEPTH + 1),
                     "JSON_TOO_DEEP", id="one-object-level-too-deep"),
    ],
)
def test_rejects(raw: str | bytes, code: str) -> None:
    with pytest.raises(InvalidJsonError) as caught:
        strict_json_loads(raw)
    assert caught.value.code == code


@pytest.mark.parametrize(
    ("value", "problem"),
    [
        ({"a": [1, {"b": "ok"}], "c": None, "d": 1.5}, None),
        ({"a": [1, float("inf")]}, "number inf is not finite"),
        ({"a": 1e20}, "number is outside ±(2^53−1)"),
        ({"a": {1: "x"}}, "object key 1 is not a string"),
        ({"a": (1, 2)}, None),  # tuples are arrays, so frozen payloads validate again
        ({"a": -9007199254740992.0}, "number is outside ±(2^53−1)"),
        ({"a": 9007199254740991.0, "b": 0.5, "c": 1e-300}, None),
        # Used to raise ValueError while formatting the 5000-digit value.
        pytest.param({"a": 10**5000}, "integer is outside ±(2^53−1)", id="int-beyond-repr-limit"),
        ({"a": {1, 2}}, "set is not a JSON value"),
        ({"a": "\ud83d"}, "string '\\ud83d' contains a lone surrogate"),
    ],
)
def test_find_json_value_problem(value: object, problem: str | None) -> None:
    assert find_json_value_problem(value) == problem


def test_too_deep_python_value_is_a_problem_not_a_recursion_error() -> None:
    deep: object = 1
    for _ in range(100_000):
        deep = [deep]
    assert find_json_value_problem(deep) == f"nesting deeper than {MAX_JSON_DEPTH} levels"


def test_error_is_machine_readable() -> None:
    with pytest.raises(InvalidJsonError) as caught:
        strict_json_loads('{"a": NaN}')
    assert caught.value.to_dict() == {
        "code": "NON_FINITE_NUMBER",
        "message": "NaN is not a JSON number",
    }


def test_accepts_floats_inside_the_safe_range() -> None:
    value = strict_json_loads('{"max": 9007199254740991.0, "half": 0.5, "tiny": 1e-300}')
    assert value == {"max": 9007199254740991.0, "half": 0.5, "tiny": 1e-300}


def test_accepts_surrogate_pair_as_one_scalar_value() -> None:
    assert strict_json_loads('{"a": "\\ud83d\\ude00"}') == {"a": "\U0001f600"}


def test_accepts_utf8_bytes_with_non_ascii_text() -> None:
    assert strict_json_loads('{"room": "phòng 201"}'.encode()) == {"room": "phòng 201"}


def test_accepts_the_deepest_allowed_nesting() -> None:
    value = strict_json_loads("[" * MAX_JSON_DEPTH + "]" * MAX_JSON_DEPTH)
    for _ in range(MAX_JSON_DEPTH - 1):
        assert isinstance(value, list)
        value = value[0]
    assert value == []


def test_brackets_inside_strings_do_not_count_as_nesting() -> None:
    text = '{"text": "' + "[{" * 500 + '\\" ]}"}'
    assert strict_json_loads(text) == {"text": "[{" * 500 + '" ]}'}


def test_accepts_safe_boundaries_and_keeps_types() -> None:
    value = strict_json_loads('{"max": 9007199254740991, "f": 1.0, "i": 1, "b": true}')
    assert value == {"max": 9007199254740991, "f": 1.0, "i": 1, "b": True}
    assert isinstance(value, dict)
    assert type(value["f"]) is float
    assert type(value["i"]) is int
    assert strict_json_loads(f"[-{MAX_SAFE_INTEGER}, -0]") == [-MAX_SAFE_INTEGER, 0]


def _nested_arrays(levels: int, leaf: object) -> object:
    value = leaf
    for _ in range(levels):
        value = [value]
    return value


@pytest.mark.parametrize("leaf", ["0", '"x"', "true", "null", "{}"])
def test_deepest_allowed_nesting_accepts_any_leaf(leaf: str) -> None:
    # Regression: the value check counted the primitive leaf as a 65th level and
    # reported it as INVALID_UNICODE. An object leaf is itself the 64th container.
    levels = MAX_JSON_DEPTH - 1 if leaf == "{}" else MAX_JSON_DEPTH
    strict_json_loads("[" * levels + leaf + "]" * levels)


def test_one_container_too_many_is_json_too_deep() -> None:
    raw = "[" * (MAX_JSON_DEPTH + 1) + "0" + "]" * (MAX_JSON_DEPTH + 1)
    with pytest.raises(InvalidJsonError) as caught:
        strict_json_loads(raw)
    assert caught.value.code == "JSON_TOO_DEEP"


def test_python_values_use_the_same_depth_rule() -> None:
    assert find_json_value_problem(_nested_arrays(MAX_JSON_DEPTH, 0)) is None
    assert find_json_value_problem(_nested_arrays(MAX_JSON_DEPTH - 1, {"k": 0})) is None
    too_deep = f"nesting deeper than {MAX_JSON_DEPTH} levels"
    assert find_json_value_problem(_nested_arrays(MAX_JSON_DEPTH + 1, 0)) == too_deep
    assert find_json_value_problem(_nested_arrays(MAX_JSON_DEPTH, {"k": 0})) == too_deep
