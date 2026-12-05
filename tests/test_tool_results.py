"""Tests for saving and paginating large tool results."""

import json

from desk import tool_calling


def test_large_result_is_saved_and_replaced_with_reference(tmp_path, monkeypatch):
    monkeypatch.setattr(tool_calling, "TOOL_RESULT_DIR", tmp_path)

    original = json.dumps({"records": ["customer"] * 2000})
    saved_reference = json.loads(
        tool_calling._save_large_tool_result(original)
    )

    assert saved_reference["saved"] is True
    assert saved_reference["total_characters"] == len(original)
    assert len(saved_reference["preview"]) <= tool_calling.TOOL_RESULT_PREVIEW
    assert (tmp_path / f'{saved_reference["result_id"]}.json').read_text(
        encoding="utf-8"
    ) == original


def test_saved_result_can_be_retrieved_in_pages(tmp_path, monkeypatch):
    monkeypatch.setattr(tool_calling, "TOOL_RESULT_DIR", tmp_path)

    original = "0123456789ABCDEFGHIJ"
    reference = json.loads(tool_calling._save_large_tool_result(original))

    first_page = tool_calling._read_saved_tool_result({
        "result_id": reference["result_id"],
        "page": 1,
        "page_size": 10,
    })
    second_page = tool_calling._read_saved_tool_result({
        "result_id": reference["result_id"],
        "page": 2,
        "page_size": 10,
    })

    assert first_page["content"] == "0123456789"
    assert second_page["content"] == "ABCDEFGHIJ"
    assert first_page["total_pages"] == 2


def test_saved_result_rejects_invalid_id():
    result = tool_calling._read_saved_tool_result({
        "result_id": "../../etc/passwd"
    })

    assert "error" in result


def test_saved_result_rejects_invalid_pagination(tmp_path, monkeypatch):
    monkeypatch.setattr(tool_calling, "TOOL_RESULT_DIR", tmp_path)

    reference = json.loads(tool_calling._save_large_tool_result("some data"))

    result = tool_calling._read_saved_tool_result({
        "result_id": reference["result_id"],
        "page": 0,
        "page_size": 10,
    })

    assert "error" in result
