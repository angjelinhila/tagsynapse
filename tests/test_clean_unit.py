from tagsynapse.clean import clean_unit, deep_clean, is_bot_author


def test_dead_bodies_with_and_without_brackets():
    for b in ("[deleted]", "[removed]", "deleted", "removed", ""):
        assert clean_unit(b, "someone")[2] == "dead"


def test_bot_authors_demoted_but_display_kept():
    disp, clean, why = clean_unit("Here's a sneak peek of r/Automate...", "sneakpeekbot")
    assert why == "bot_author" and disp.startswith("Here") and clean == ""
    assert is_bot_author("WikiTextBot") and is_bot_author("some_bot") and not is_bot_author("Abbott")


def test_floor_is_25_chars_or_4_words():
    assert clean_unit("Yep.", "u")[2] == "too_short"
    assert clean_unit("What about neuroplasticity?", "u")[2] == "too_few_words"
    assert clean_unit("I suggest you read The Book of Why by Pearl.", "u")[2] is None


def test_deep_clean_strips_quotes_urls_markdown_keeps_display_links():
    raw = "&gt; parent said this\n\nI **disagree**, see [the paper](https://arxiv.org/abs/1234) and http://x.y/z ok."
    disp, clean, why = clean_unit(raw, "u")
    assert why is None
    assert "https://arxiv.org" in disp and "> parent said this" in disp
    assert "parent said" not in clean and "http" not in clean and "**" not in clean
    assert "the paper" in clean


def test_repeated_runs_are_collapsed_not_stubbed():
    t = "This is sooooooooooooooo important for alignment research, honestly."
    disp, clean, why = clean_unit(t, "u")
    assert why is None and "sooo " in clean


def test_submissions_not_judged_on_length():
    assert clean_unit("Short title", "u", unit_type="submission")[2] is None
