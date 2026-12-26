from rulebreak.io import append_jsonl, read_jsonl


def test_resume_after_a_cut_off_line(tmp_path):
    p = tmp_path / "x.jsonl"
    append_jsonl(p, [{"a": 1}, {"a": 2}])
    with p.open("a") as f:
        f.write('{"a": 3, "b')
    assert read_jsonl(p) == [{"a": 1}, {"a": 2}]
    append_jsonl(p, [{"a": 4}])
    append_jsonl(p, [{"a": 5}])
    assert read_jsonl(p) == [{"a": 1}, {"a": 2}, {"a": 4}, {"a": 5}]


def test_read_ignores_blank_and_missing(tmp_path):
    assert read_jsonl(tmp_path / "none.jsonl") == []
    (tmp_path / "e.jsonl").write_text("\n")
    assert read_jsonl(tmp_path / "e.jsonl") == []
