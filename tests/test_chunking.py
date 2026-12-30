from shorts.chunking import Block, chunk_blocks, count_tokens, split_sentences


def para(n_words: int, word: str = "word", end: str = ".") -> str:
    return " ".join(f"{word}{i}" for i in range(n_words)) + end


def blocks(paragraphs, chapter="1", page=None):
    return [Block(text=p, book="b", chapter=chapter, chapter_title="T", page=page) for p in paragraphs]


def test_count_tokens_estimate():
    assert count_tokens("") == 0
    assert count_tokens(" ".join(["w"] * 300)) == 400  # words * 4/3


def test_chunks_respect_size_limits():
    paras = [para(60, f"p{i}_") for i in range(40)]  # 40 paragraphs x 80 tokens
    chunks = chunk_blocks(blocks(paras), target_tokens=500, max_tokens=600, overlap=0.15)
    assert len(chunks) > 3
    assert all(c.tokens <= 600 for c in chunks)
    assert all(c.tokens >= 400 for c in chunks[:-1])  # only the tail chunk may be short


def test_paragraphs_are_never_split_when_they_fit():
    paras = [para(60, f"p{i}_") for i in range(20)]
    for c in chunk_blocks(blocks(paras)):
        for piece in c.text.split("\n\n"):
            assert piece in paras


def test_overlap_is_about_15_percent():
    paras = [para(30, f"p{i}_") for i in range(60)]  # 40-token paragraphs
    chunks = chunk_blocks(blocks(paras), target_tokens=500, max_tokens=600, overlap=0.15)
    for a, b in zip(chunks, chunks[1:]):
        shared = set(a.text.split("\n\n")) & set(b.text.split("\n\n"))
        shared_tokens = sum(count_tokens(p) for p in shared)
        assert 40 <= shared_tokens <= 75  # ~15% of 500, whole paragraphs only


def test_all_text_is_covered():
    paras = [para(50, f"p{i}_") for i in range(30)]
    chunks = chunk_blocks(blocks(paras))
    covered = {p for c in chunks for p in c.text.split("\n\n")}
    assert covered == set(paras)


def test_chunks_never_cross_chapters():
    b = blocks([para(200, "a")], chapter="1") + blocks([para(200, "b")], chapter="2")
    chunks = chunk_blocks(b)
    assert [c.chapter for c in chunks] == ["1", "2"]
    assert all(("a0" in c.text) != ("b0" in c.text) for c in chunks)


def test_long_paragraph_is_split_by_sentence():
    sentences = [f"Sentence number {i} talks about the empire and its king." for i in range(120)]
    chunks = chunk_blocks(blocks([" ".join(sentences)]), target_tokens=500, max_tokens=600)
    assert len(chunks) >= 2
    assert all(c.tokens <= 600 for c in chunks)
    for c in chunks:  # splits happen at sentence ends
        assert c.text.rstrip().endswith(".")


def test_page_range_metadata():
    b = [Block(text=para(150, f"x{i}_"), book="b", chapter="7", chapter_title="T", page=60 + i)
         for i in range(6)]
    chunks = chunk_blocks(b)
    assert chunks[0].page_start == 60
    assert all(c.page_start <= c.page_end for c in chunks)
    assert chunks[-1].page_end == 65


def test_split_sentences_handles_quotes():
    s = 'He said, "Stop the war." Then he left. Did it work? Yes.'
    assert split_sentences(s) == ['He said, "Stop the war."', "Then he left.", "Did it work?", "Yes."]
