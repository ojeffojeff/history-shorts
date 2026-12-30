from shorts.index import EmbeddingCache, embed_texts
from shorts.ingest import (find_repeated_lines, fix_hyphenation, pdf_page_paragraphs,
                           printed_page_number, strip_gutenberg_boilerplate)
from conftest import fake_embed

GUTENBERG = """The Project Gutenberg eBook of Something
License blah
*** START OF THE PROJECT GUTENBERG EBOOK SOMETHING ***

Real text here.

*** END OF THE PROJECT GUTENBERG EBOOK SOMETHING ***
More license text.
"""


def test_strip_gutenberg_boilerplate():
    assert strip_gutenberg_boilerplate(GUTENBERG) == "Real text here."


def test_fix_hyphenation():
    assert fix_hyphenation("civil-\nisation grew") == "civilisation grew"
    assert fix_hyphenation("north-\nWest") == "north-\nWest"  # capitalised: keep, it's a real hyphen


def test_pdf_paragraphs_use_trailing_space_signal():
    # pypdf keeps a trailing space on wrapped lines; a line without one ends a paragraph/heading
    raw = [
        "65 ",
        "The lion capital",
        "The lions that we see on our notes and coins ",
        "have a long his-",
        "tory. They were carved in stone.",
        "Chapter 7-8.indd   65 22 April 2022   02:36:28",
        "Rationalised 2023-24",
    ]
    paras = pdf_page_paragraphs(raw, drop=set())
    assert paras == [
        ("The lion capital", True),
        ("The lions that we see on our notes and coins have a long history. They were carved in stone.", False),
    ]


def test_running_headers_are_detected():
    pages = [["from a kingdom to an", "empire", f"body line {i}", "another line"] for i in range(5)]
    drop = find_repeated_lines(pages)
    assert "from a kingdom to an" in drop and "body line" in drop  # digits ignored in the key
    assert find_repeated_lines(pages[:2]) == set()


def test_printed_page_number():
    assert printed_page_number(["65", "text"]) == 65
    assert printed_page_number(["text", "Chapter 7-8.indd   62 22 April"]) == 62
    assert printed_page_number(["no numbers"]) is None


def test_embedding_cache_only_pays_for_new_text(tmp_path):
    calls = []

    def counting_embed(batch):
        calls.append(list(batch))
        return fake_embed(batch)

    cache = EmbeddingCache(tmp_path / "c.sqlite")
    a = embed_texts(["alpha one", "beta two"], embed_fn=counting_embed, model="m", cache=cache)
    b = embed_texts(["beta two", "gamma three", "alpha one"], embed_fn=counting_embed, model="m", cache=cache)
    assert calls == [["alpha one", "beta two"], ["gamma three"]]
    assert (a[0] == b[2]).all()
    embed_texts(["alpha one"], embed_fn=counting_embed, model="other-model", cache=cache)
    assert len(calls) == 3  # key includes the model name
