"""Tests for mlkit.io"""

import json

import pytest

from mlkit.exceptions import EmptyInputError, InvalidInputError
from mlkit.io import load_csv, load_json, save_json


# load_csv


class TestLoadCsvHappyPath:
    def test_basic(self, tmp_path):
        f = tmp_path / "data.csv"
        f.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")

        assert load_csv(f) == [
            {"a": "1", "b": "2"},
            {"a": "3", "b": "4"},
        ]

    def test_single_row(self, tmp_path):
        f = tmp_path / "one.csv"
        f.write_text("x\n9\n", encoding="utf-8")

        assert load_csv(f) == [{"x": "9"}]

    def test_header_only_returns_empty_list(self, tmp_path):
        f = tmp_path / "h.csv"
        f.write_text("a,b,c\n", encoding="utf-8")

        assert load_csv(f) == []

    def test_accepts_str_path(self, tmp_path):
        f = tmp_path / "s.csv"
        f.write_text("a\n1\n", encoding="utf-8")

        assert load_csv(str(f)) == [{"a": "1"}]


class TestLoadCsvFailures:
    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="not found"):
            load_csv(tmp_path / "nope.csv")

    def test_empty_file(self, tmp_path):
        f = tmp_path / "empty.csv"
        f.write_text("", encoding="utf-8")

        with pytest.raises(EmptyInputError, match="no header row"):
            load_csv(f)

    def test_blank_header_row(self, tmp_path):
        f = tmp_path / "blank.csv"
        f.write_text("\n1,2\n", encoding="utf-8")

        with pytest.raises(EmptyInputError, match="blank header"):
            load_csv(f)

    def test_row_too_short(self, tmp_path):
        f = tmp_path / "short.csv"
        f.write_text("a,b\n1\n", encoding="utf-8")

        with pytest.raises(InvalidInputError, match="line 2: expected 2 cells, got 1"):
            load_csv(f)

    def test_row_too_long(self, tmp_path):
        f = tmp_path / "long.csv"
        f.write_text("a,b\n1,2,3\n", encoding="utf-8")

        with pytest.raises(InvalidInputError, match="line 2: expected 2 cells, got 3"):
            load_csv(f)


class TestLoadCsvEdgeCases:
    def test_quoted_field_with_comma(self, tmp_path):
        f = tmp_path / "q.csv"
        f.write_text('name,note\nann,"a, b"\n', encoding="utf-8")

        assert load_csv(f) == [{"name": "ann", "note": "a, b"}]

    def test_quoted_field_with_newline(self, tmp_path):
        f = tmp_path / "nl.csv"
        f.write_text('name,note\na,"first\nsecond"\n', encoding="utf-8", newline="")

        assert load_csv(f) == [{"name": "a", "note": "first\nsecond"}]

    def test_line_number_is_physical_not_row_index(self, tmp_path):
        # Row 2 ("b") sits on physical line 4 because the quoted
        # field above spans lines 2-3. "b" has one cell against a
        # two-cell header, so it is malformed.
        f = tmp_path / "phys.csv"
        f.write_text('name,note\na,"first\nsecond"\nb\n', encoding="utf-8", newline="")

        with pytest.raises(InvalidInputError, match="line 4: expected 2 cells, got 1"):
            load_csv(f)

    def test_utf8_characters(self, tmp_path):
        f = tmp_path / "utf8.csv"
        f.write_text("name,city\nJimin,Seoul\n", encoding="utf-8")

        assert load_csv(f) == [{"name": "Jimin", "city": "Seoul"}]


# save_json


class TestSaveJson:
    def test_dict_round_trip(self, tmp_path):
        f = tmp_path / "out.json"
        save_json({"a": 1, "b": [2, 3]}, f)

        assert json.loads(f.read_text(encoding="utf-8")) == {"a": 1, "b": [2, 3]}

    def test_creates_parent_directories(self, tmp_path):
        f = tmp_path / "deep" / "nested" / "out.json"
        save_json({"ok": True}, f)

        assert f.exists()

    def test_utf8_not_escaped(self, tmp_path):
        f = tmp_path / "kr.json"
        save_json({"name": "Jimin"}, f)

        assert "Jimin" in f.read_text(encoding="utf-8")

    def test_non_serialisable_raises(self, tmp_path):
        with pytest.raises(InvalidInputError, match="not JSON-serialisable"):
            save_json({"s": {1, 2, 3}}, tmp_path / "bad.json")

    def test_trailing_newline(self, tmp_path):
        f = tmp_path / "nl.json"
        save_json({}, f)

        assert f.read_text(encoding="utf-8").endswith("\n")


# load_json


class TestLoadJson:
    def test_valid_file(self, tmp_path):
        f = tmp_path / "in.json"
        f.write_text('{"x": [1, 2]}', encoding="utf-8")

        assert load_json(f) == {"x": [1, 2]}

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="not found"):
            load_json(tmp_path / "nope.json")

    def test_malformed_json(self, tmp_path):
        f = tmp_path / "bad.json"
        f.write_text("{not json", encoding="utf-8")

        with pytest.raises(InvalidInputError, match="not valid JSON"):
            load_json(f)

    def test_round_trip_with_save(self, tmp_path):
        f = tmp_path / "rt.json"
        original = {"a": [1, 2, {"b": None}], "c": True}
        save_json(original, f)

        assert load_json(f) == original
