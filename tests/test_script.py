from conftest import make_chunk
from shorts.retrieve import Hit
from shorts.script import (Script, Sentence, description_text, extract_citations, format_citation,
                           generate_script, numbered_passages, parse_script, sources_list,
                           strip_citations)

BOOKS = {
    "ncert": {"id": "ncert", "type": "pdf", "short": "NCERT, Our Pasts – I", "title": "Our Pasts – I",
              "author": "NCERT", "year": "2006"},
    "wells": {"id": "wells", "type": "gutenberg", "short": "H. G. Wells, A Short History of the World",
              "title": "A Short History of the World", "author": "H. G. Wells", "year": "1922"},
}


def test_format_citation_pdf_with_page_range():
    c = make_chunk(0, "x", book="ncert", chapter="7", title="From a Kingdom to an Empire", pages=(62, 63))
    assert format_citation(c, BOOKS) == 'NCERT, Our Pasts – I, ch. 7 "From a Kingdom to an Empire", pp. 62–63'


def test_format_citation_single_page_and_gutenberg():
    c = make_chunk(0, "x", book="ncert", chapter="3", title="In the Earliest Cities", pages=(23, 23))
    assert format_citation(c, BOOKS).endswith("p. 23")
    w = make_chunk(1, "x", book="wells", chapter="XXIX", title="King Asoka")
    assert format_citation(w, BOOKS) == 'H. G. Wells, A Short History of the World (1922), ch. XXIX "King Asoka"'


def test_strip_and_extract_citations():
    s = "Ashoka gave up war [1][3]. He followed dhamma [2, 4]."
    assert extract_citations(s) == [1, 3, 2, 4]
    assert strip_citations(s) == "Ashoka gave up war. He followed dhamma."


def test_parse_script_validates_citations():
    data = {"sentences": [
        {"text": "What makes a king give up war?", "citations": []},     # question: allowed uncited
        {"text": "Ashoka conquered Kalinga.", "citations": [1]},
        {"text": "He was horrified by the killing [2].", "citations": []},  # inline citation counts
        {"text": "He then ruled for 90 years.", "citations": []},         # uncited claim: dropped
        {"text": "His pillars still stand.", "citations": [9]},           # out of range only: dropped
    ]}
    s = parse_script(data, "Ashoka", n_passages=3)
    assert [x.text for x in s.sentences] == ["What makes a king give up war?", "Ashoka conquered Kalinga.",
                                             "He was horrified by the killing."]
    assert [x.citations for x in s.sentences] == [[], [1], [2]]
    assert s.dropped == ["He then ruled for 90 years.", "His pillars still stand."]
    assert "[" not in s.narration
    assert s.cited_text.startswith("What makes a king give up war? Ashoka conquered Kalinga. [1]")


def test_parse_script_trims_to_word_budget():
    data = {"sentences": [{"text": " ".join(["word"] * 50) + ".", "citations": [1]} for _ in range(5)]}
    s = parse_script(data, "t", n_passages=1, max_words=140)
    assert len(s.sentences) == 2


def test_general_knowledge_mode_keeps_uncited_sentences():
    s = parse_script({"sentences": [{"text": "The crisis lasted 13 days.", "citations": []}]}, "t", 0,
                     grounded=False)
    assert s.sentences[0].text == "The crisis lasted 13 days." and not s.grounded


def test_numbered_passages_and_generate_with_fake_llm():
    hits = [Hit(make_chunk(0, "Ashoka fought at Kalinga.", book="ncert", pages=(65, 65)), 1.0),
            Hit(make_chunk(1, "Asoka renounced war.", book="wells", chapter="XXIX", title="King Asoka"), 0.9)]
    prompt = numbered_passages(hits)
    assert prompt.startswith("[1] Source:") and "\n\n[2] Source:" in prompt

    seen = {}

    def fake_chat_json(system, user, **kw):
        seen["user"] = user
        return {"sentences": [{"text": "Ashoka fought at Kalinga.", "citations": [1]},
                              {"text": "Then he gave up war.", "citations": [2]}]}

    s = generate_script("Ashoka", hits, chat_json=fake_chat_json)
    assert "Passages:" in seen["user"] and "Asoka renounced war." in seen["user"]
    src = sources_list(s, hits)
    assert [x["n"] for x in src] == [1, 2]
    assert src[0]["pages"] == "p. 65" and src[1]["chapter"] == "XXIX"
    assert src[1]["sentences"] == [1]


def test_sources_list_only_includes_cited_passages():
    hits = [Hit(make_chunk(i, f"text {i}"), 1.0) for i in range(4)]
    s = Script("t", [Sentence("a", [3]), Sentence("b", [1, 3])])
    assert [x["n"] for x in sources_list(s, hits)] == [1, 3]


def test_description_flags_general_knowledge():
    s = Script("t", [Sentence("x")], grounded=False)
    text = description_text({"title": "T", "description": "D"}, s, [], [], None)
    assert "NOT backed by cited sources" in text
    assert "computer-generated" in text
