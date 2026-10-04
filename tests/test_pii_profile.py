from __future__ import annotations

import pandas as pd
import pytest

from synth.pii import PATTERNS, Mocker, detect_column, luhn_ok, ner_available, scrub_text
from synth.profile import kind_of, profile


def test_patterns_match_real_shapes_and_not_lookalikes() -> None:
    assert PATTERNS["ssn"].fullmatch("123-45-6789") and not PATTERNS["ssn"].search("000-12-3456") and not PATTERNS["ssn"].search("987-65-4321")
    assert PATTERNS["email"].fullmatch("a.b+c@mail.example.org") and not PATTERNS["email"].search("not an email@")
    for phone in ("(813) 555-0142", "813-555-0142", "+1 813 555 0142", "8135550142"):
        assert PATTERNS["phone"].fullmatch(phone)
    assert not PATTERNS["phone"].search("order 12345678901234")
    assert luhn_ok("4111 1111 1111 1111") and not luhn_ok("4111 1111 1111 1112") and not luhn_ok("1234")
    assert PATTERNS["ip_address"].fullmatch("192.168.0.12") and not PATTERNS["ip_address"].fullmatch("999.1.1.1")


def test_columns_are_recognised_by_header_or_by_content(people: pd.DataFrame) -> None:
    assert detect_column("full_name", people["full_name"]) == "name"
    assert detect_column("col_7", people["ssn"]) == "ssn"                       # no hint in the header: content decides
    assert detect_column("contact", people["email"]) == "email"
    assert detect_column("mobile_phone", pd.Series(["x"])) == "phone"
    assert detect_column("cc", pd.Series(["4111 1111 1111 1111"] * 5)) == "credit_card"
    assert detect_column("job", people["job"]) is None and detect_column("city", people["city"]) is None
    assert detect_column("empty", pd.Series([None, None])) is None


@pytest.mark.skipif(not ner_available(), reason="spaCy model not installed")
def test_names_found_by_ner_when_the_header_says_nothing(people: pd.DataFrame) -> None:
    assert detect_column("field_3", people["full_name"]) == "name"
    text, counts = scrub_text("Maria Gonzalez moved to Chicago and joined Initech.", Mocker(1))
    assert "Maria Gonzalez" not in text and "Chicago" not in text and counts["name"] == 1 and counts["place"] == 1


def test_scrub_text_replaces_every_identifier_consistently() -> None:
    raw = ("Customer John Carter (SSN 123-45-6789, john.carter@gmail.com, (813) 555-0142) paid with 4111 1111 1111 1111 "
           "from 10.2.3.4. Ship to 42 Maple Street. Second mail: john.carter@gmail.com. Order 4111 1111 1111 1112 is not a card.")
    text, counts = scrub_text(raw, Mocker(5))
    for secret in ("123-45-6789", "john.carter@gmail.com", "(813) 555-0142", "4111 1111 1111 1111", "10.2.3.4", "42 Maple Street"):
        assert secret not in text
    assert counts["ssn"] == 1 and counts["email"] == 2 and counts["phone"] == 1 and counts["credit_card"] == 1 and counts["ip_address"] == 1
    mock_mail = [w.strip(".,()") for w in text.split() if "@example.com" in w]
    assert len(mock_mail) == 2 and mock_mail[0] == mock_mail[1]                 # same original -> same replacement
    assert "900-" in text and "555-01" in text and "192.0.2." in text and "0000-0000-0000-0000" in text
    assert "4111 1111 1111 1112" in text                                          # fails the card checksum: left alone
    assert scrub_text("Nothing personal here: totals are 42 and 17.", Mocker())[0].startswith("Nothing personal")


def test_mock_values_use_reserved_fake_ranges() -> None:
    m = Mocker(2)
    assert all(v.startswith("900-") for v in m.column("ssn", 20)) and all("555-01" in v for v in m.column("phone", 20))
    assert all(v.endswith("@example.com") for v in m.column("email", 20))
    assert m.replace("name", "Ann Lee") == m.replace("name", " ann lee ") != m.replace("name", "Bob Ray")
    assert {m.new(k) != "" for k in ("address", "place", "organization", "credit_card", "ip_address")} == {True}


def test_profile_finds_types_nulls_keys_and_dependencies(people: pd.DataFrame) -> None:
    p = profile(people)
    col = {c["name"]: c for c in p["columns"]}
    assert p["rows"] == 2000
    assert [col[c]["kind"] for c in ("customer_id", "job", "grade", "salary", "age", "city")] == ["id", "categorical", "integer", "float", "integer", "categorical"]
    assert [col[c]["suggested_role"] for c in ("customer_id", "full_name", "ssn", "email", "job", "salary")] == ["id", "pii", "pii", "pii", "model", "model"]
    assert 0.02 < col["city"]["null_rate"] < 0.05 and col["job"]["distinct"] == 5 and col["job"]["top"][0][0] == "analyst"
    assert col["age"]["min"] == 21 and col["age"]["max"] == 64 and col["salary"]["quantiles"][2] > 60_000
    kinds = {(c["type"], c.get("column") or f'{c["determinant"]}->{c["dependent"]}') for c in p["constraints"]}
    assert {("unique", "customer_id"), ("non_negative", "bonus"), ("functional_dependency", "job->grade"), ("functional_dependency", "job->senior")} <= kinds
    assert ("functional_dependency", "senior->job") not in kinds
    mi = p["mutual_information"]
    at = lambda a, b: mi["matrix"][mi["columns"].index(a)][mi["columns"].index(b)]  # noqa: E731
    assert at("job", "grade") > 0.99 and at("job", "salary") > 0.4 and at("age", "city") < 0.02
    pe = p["pearson"]
    assert pe["matrix"][pe["columns"].index("grade")][pe["columns"].index("salary")] > 0.7


def test_kind_of_edge_cases() -> None:
    assert kind_of(pd.Series([None, None])) == "categorical" and kind_of(pd.Series([True, False] * 20)) == "categorical"
    assert kind_of(pd.Series([f"A long free-text note number {i} about a delivery problem" for i in range(50)])) == "text"
    assert kind_of(pd.Series([f"K{i:05d}" for i in range(50)])) == "id" and kind_of(pd.Series([1.5, 2.5, 2.5])) == "float"
