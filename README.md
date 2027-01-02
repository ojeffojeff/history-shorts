

https://github.com/user-attachments/assets/c48bd447-e15d-469a-b06e-f4b033223a23

# history-shorts

You give it a history topic, it makes a ~60 second vertical video (1080x1920) about it, and the
narration is backed by actual books instead of whatever the LLM feels like saying. It looks the
topic up in three books (NCERT's Class 6 history textbook *Our Pasts – I*, H. G. Wells' *A Short
History of the World* from 1922, and van Loon's *The Story of Mankind* from 1921), writes a script
where every fact has to point at a passage, reads it out with text-to-speech and puts karaoke-style
subtitles on top. Pictures come from Wikimedia Commons, music is picked by mood. Every video also
gets a description and a `sources.json` with the book, chapter and page for each fact. If the books
don't cover the topic, it refuses instead of making stuff up.

It costs nothing to run: Gemini's free API tier does the script writing and embeddings, and the
voice is the Mac's built-in `say` command. (OpenAI still works if you want to pay for it.)

```bash
python -m shorts "Ashoka and the Kalinga war"
# makes output/ashoka-and-the-kalinga-war.mp4 + .description.txt + .sources.json
```

Demo video: https://github.com/user-attachments/assets/c48bd447-e15d-469a-b06e-f4b033223a23


First built in 2024 for a college LLM course. Updated in 2026.

## How it works

```mermaid
flowchart LR
    T[Topic] --> QR[LLM query rewrite]
    T --> R
    QR --> R[Hybrid retrieval<br/>BM25 + embeddings<br/>RRF + MMR, top 6]
    IDX[(Local index<br/>792 chunks)] --> R
    R -->|best cosine < 0.60| X[Refuse, or --allow-general<br/>flagged as unsourced]
    R --> S[Script with citations<br/>Gemini Flash-Lite, JSON]
    S --> V[Voice-over<br/>macOS say, per sentence]
    V --> W[Word timings<br/>speech span per sentence]
    W --> SUB[Karaoke subtitles]
    S --> IMG[Image search terms<br/>Wikimedia Commons, free licences]
    S --> M[Mood: somber / upbeat / intriguing]
    IMG --> A[MoviePy assembly<br/>zoom, crossfades,<br/>vignette, music]
    SUB --> A
    M --> A
    V --> A
    A --> OUT[mp4 + description + sources.json]
```

Each step saves its output in `cache/<topic>/`, so if something breaks halfway you don't redo
(or re-pay for) the earlier steps. `--fresh` throws the cache away.

### Ingest and chunking

`python -m shorts.ingest` reads the books and builds the index (`shorts/ingest.py`,
`shorts/chunking.py`).

The NCERT PDFs needed a lot of cleanup: printer file names, "Rationalised 2023-24" stamps, page
numbers and running headers (short lines that repeat on 3+ pages of a chapter) all get removed.
Hyphenated words are joined back together and paragraphs are rebuilt. I keep the printed page
number and section heading for each paragraph so citations can say "pp. 65–66".

The Gutenberg books lose the licence header/footer, front and back matter, and the picture
captions that are mixed into the text. Chapters are found with a different rule per book (Roman
numerals in Wells, ALL CAPS in van Loon).

Chunks are whole paragraphs packed up to ~500 tokens (600 max) with ~15% overlap from the previous
chunk, and they never cross a chapter. I estimate tokens as words × 4/3 instead of pulling in a
tokenizer. That gives 792 chunks (73 NCERT, 338 Wells, 381 van Loon), ~368k tokens total.

Embeddings are `gemini-embedding-001` through Gemini's OpenAI-compatible endpoint, so the exact
same `openai` code works with either provider. They're cached in SQLite by hash of model + text
and saved after every batch. That mattered because the free tier only allows 100 texts a minute
and the first runs kept hitting the limit. The index is just `chunks.jsonl` + `embeddings.npy`,
no vector database.

### Retrieval

In `shorts/retrieve.py`:

- BM25 over lowercased, stopword-removed, lightly stemmed words (chapter title included)
- cosine similarity over the embeddings
- the two rankings are merged with reciprocal rank fusion, `sum of 1/(60 + rank)`. For videos the
  LLM also rewrites the topic into a search query (names, places, old spellings like "Asoka") and
  that counts as a second query
- MMR (λ = 0.7) picks the final 6 out of the top 30 so the script doesn't get 3 copies of the
  same passage
- if the best passage scores under 0.60 cosine the topic gets refused. `--allow-general` makes the
  video anyway but marks it as unsourced in the description

### Script

`shorts/script.py` gives the model the passages numbered `[1]`, `[2]`… with their source, and it
has to cite `[n]` after every fact and reply in JSON. After that the code checks the citations
itself: bad numbers get removed and any factual sentence left without a citation gets dropped.
Questions are allowed without one (as a hook). The script is cut to 140 words to fit in a minute.

### Voice and subtitles

`say` reads one sentence at a time. Since I already know the text, I don't need speech-to-text
for the timings: I find where the speech starts and stops in each sentence's audio and split that
time between the words by length (commas and numbers get a bit extra). With `SHORTS_VOICE=openai`
it uses OpenAI TTS + Whisper timestamps instead.

## Evaluation

`python -m shorts.eval [--guard] [--faithfulness]`, code in `shorts/eval.py`, data in `eval/`.

The test set has 30 questions from the books (14 NCERT, 7 Wells, 9 van Loon). Each one has a short phrase
copied from the passage that answers it, and a search counts as a hit if one of the top results
contains that phrase. That way the test doesn't depend on how the text was chunked.

Retrieval, `gemini-embedding-001`, 30 questions:

| Retriever | recall@1 | recall@5 | MRR@5 |
|---|---|---|---|
| BM25 only | 80.0% | 93.3% (28/30) | 0.858 |
| Vector only | 70.0% | 96.7% (29/30) | 0.819 |
| Hybrid (RRF) | 83.3% | 93.3% (28/30) | 0.883 |
| Hybrid + MMR (used for videos) | 83.3% | 93.3% (28/30) | 0.878 |

Hybrid gets the right passage at #1 most often, vector-only finds the most answers somewhere in the
top 5. BM25 already does well because the questions name specific people and places.

Faithfulness: I generated scripts for 8 topics (57 sentences) and had an LLM judge check each
sentence against the passages it cites. 56/57 were supported (98.2%). The one fail was an uncited
opening question that snuck a fact in ("...with thirty-seven fighting elephants?"), so letting
questions skip citations is a loophole. Caveat: the judge is the same small model that wrote the
scripts and it's pretty lenient, so take this number with some salt.

Refusing topics: the 30 real questions all scored at least 0.631 (median 0.701), and 10 topics the
books can't cover (Cuban Missile Crisis, moon landing, etc.) scored 0.547–0.581. A 0.60 cutoff
passes 30/30 and refuses 10/10. I picked the cutoff by looking at these same scores though, and the
gap is small, so it's not a proper held-out result.

## Running it

Python 3.11+ (I used 3.13) and ffmpeg.

```bash
brew install ffmpeg
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # put a free Gemini key in it, from aistudio.google.com/apikey
```

The Gutenberg books are in the repo. The NCERT PDFs aren't (copyright), see
[data/books/ncert](data/books/ncert/README.md) for where to get them. Music is optional, see
[assets/music](assets/music/README.md).

```bash
python -m shorts.ingest                 # build the index
python -m shorts.eval --guard           # retrieval + refusal numbers
python -m shorts.eval --faithfulness    # + the LLM judge
python -m shorts "Hannibal crosses the Alps"
python -m shorts --list-models          # if a default model got retired, pick another in .env
pytest                                  # 55 tests, no API key needed
```

Cost: $0 with the defaults. The first ingest takes ~10 minutes because of the free tier's rate
limit. Heads up that on the free tier Google can use what you send to improve their models (here
it's just history book text). If you're not on a Mac, set `SHORTS_VOICE=openai` (paid). With
OpenAI for everything it's about a cent to ingest and 2–3 cents per video.

## Files

```
shorts/
  ingest.py     reading + cleaning the PDFs and Gutenberg texts, builds the index
  chunking.py   paragraph chunker with overlap
  index.py      saving/loading the index, embedding cache
  retrieve.py   BM25, cosine, RRF, MMR, query rewrite
  script.py     prompt, citation checks, sources list
  voice.py      macOS voice + word timings (or OpenAI TTS + Whisper)
  subtitles.py  karaoke subtitles
  visuals.py    Wikimedia Commons search, crop, zoom
  music.py      mood -> track
  assemble.py   puts the video together (MoviePy)
  pipeline.py   the cached steps; cli.py is `python -m shorts`
  eval.py       `python -m shorts.eval`
eval/           questions, topics, results
tests/          pytest, uses fake embeddings
```

## Changes from the 2024 version

- The 2024 version used one book, NCERT's Class 6 history textbook. It trained Word2Vec on it and
  pasted word-similarity scores into the chat prompt, but the script step never got any actual
  passages. Now it searches three books, pulls real passages and cites them.
- The voice used unofficial TikTok TTS endpoints, now it's the macOS voice (or OpenAI).
- Images used to be scraped from web search with no idea about rights. Now they're from Wikimedia
  Commons with the licence and author saved.
- Fixed bugs: `length` used before it was set when there was only one image, a `restrip` typo
  hidden by a bare `except`, and subtitles matched to the transcript by position, so one misheard
  word shifted everything after it. Removed dead code (`VideoStringer.py`, unreachable branches),
  hardcoded file names, and the 2 GB of installers and videos that were in the repo. Keys now go
  in `.env`.

## Credits

- NCERT, *Our Pasts – I*, Class VI history textbook (2023-24). © NCERT, only used locally, not
  included here.
- H. G. Wells, *A Short History of the World* (1922), Project Gutenberg #35461, public domain in
  the US.
- Hendrik Willem van Loon, *The Story of Mankind* (1921), Project Gutenberg #754, public domain in
  the US.
- Images: Wikimedia Commons (public domain, CC0, CC BY, CC BY-SA only). Each video's description
  lists them.
- Music: royalty-free tracks from Pixabay, not included.
- The narration is computer-generated and the video descriptions say so.
