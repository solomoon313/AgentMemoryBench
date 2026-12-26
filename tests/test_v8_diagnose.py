from judge_v8.diagnose import describe


def test_unexecuted_tool():
    bad = dict(type="tool_use", name="mcp__amb__bad", id="x")
    good = dict(type="tool_use", name="mcp__amb__run", id="y", input={"arg": "private"})
    receipt = dict(type="tool_result", tool_use_id="x", is_error=True)
    fn = dict(name="run", arguments='{"arg":"private"}')
    turn = dict(action=dict(tool_calls=[dict(function=fn)]), response=dict(finish=True))
    trace = dict(
        worker=dict(turns=[turn]),
        turns=[
            dict(
                action=dict(content=[bad, good]), response=dict(messages=[dict(content=[receipt])])
            )
        ],
    )
    d = describe(trace)
    assert d["missing_input"] == [1] and d["mismatch"]["error_receipt"]
    assert d["after_error_filter_exact"] and not d["same_multiset"]
    assert "private" not in str(d)


def test_old_text_exit():
    d = describe(
        dict(
            status="agent stopped early",
            reward=0,
            cli=dict(result=" private "),
            turns=[dict(action=dict(content="private"), response=dict(finish=False))],
        )
    )
    assert d["old_text_matches"] and not d["finish"]
    assert "private" not in str(d)
