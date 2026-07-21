# Vector Search Lite

A tiny, dependency-free **lexical** search engine in pure Python. It builds TF-IDF
vectors from your documents and ranks them against a query using cosine
similarity. Cosine ranking is the same scoring layer used by many vector stores;
this demo uses classical TF-IDF weights instead of learned embeddings, with zero
external dependencies.

- Pure standard library (no `numpy`, no external services)
- TF-IDF vectorizer with smoothed inverse document frequency
- Cosine similarity ranking with top-k results
- Simple in-memory index: `add()` documents, then `search()`
- Fully unit tested with `pytest`

## How it works

```mermaid
flowchart LR
    subgraph Indexing
        A[Documents] --> B[Tokenize]
        B --> C[TF-IDF vectors]
        C --> D[(In-memory index)]
    end
    subgraph Query
        E[Query text] --> F[TF-IDF vector]
    end
    F --> G[Cosine similarity vs. index]
    D --> G
    G --> H[Top-k ranked hits]
```

TF-IDF weights each term by how often it appears in a document (term frequency)
scaled down by how common it is across the whole corpus (inverse document
frequency). Cosine similarity then measures the angle between the query vector
and each document vector, so ranking is independent of document length.

## Installation

```bash
git clone https://github.com/Dedmoo/vector-search-lite.git
cd vector-search-lite
pip install -r requirements-dev.txt   # only needed to run the tests
```

## Usage

```python
from vector_search_lite import VectorIndex

index = VectorIndex()
index.add("d1", "Python is a popular language for data science")
index.add("d2", "Machine learning models are trained on large datasets")
index.add("d3", "The Mediterranean diet includes olive oil and vegetables")

for hit in index.search("training ml on datasets", k=2):
    print(f"{hit.doc_id}  {hit.score:.3f}  {hit.text}")
# d2 ranks first

index.remove("d3")
assert not index.contains("d3")
```

## CLI usage

```bash
python -m vector_search_lite.cli "machine learning" \
  -d "d1=Machine learning models are trained on datasets" \
  -d "d2=Olive oil and vegetables" -k 2
```

You can also use the vectorizer on its own:

```python
from vector_search_lite import TfidfVectorizer

vec = TfidfVectorizer().fit(["the cat sat", "the dog ran"])
print(vec.transform("a fast cat"))   # sparse {term: weight} dict
```

## Domain model

Class-level view of the main types and how they relate (fields, operations and dependencies).

```mermaid
classDiagram
    direction TB
    class SearchHit {
        <<dataclass>>
        +doc_id: str
        +score: float
        +text: str
    }
    class TfidfVectorizer {
        +vocabulary_: dict
        +idf_: dict
        +fit(documents) TfidfVectorizer
        +transform(text) dict
        +fit_transform(documents) list
    }
    class VectorIndex {
        -_docs: dict
        -_vectorizer: TfidfVectorizer
        -_vectors: dict
        +add(doc_id, text)
        +remove(doc_id) bool
        +contains(doc_id) bool
        +search(query, k) list~SearchHit~
    }
    class tfidf {
        <<module>>
        +tokenize(text) list
    }
    class index {
        <<module>>
        +cosine_similarity(a, b) float
    }
    class cli {
        <<module>>
        +main(argv) int
    }
    VectorIndex *-- TfidfVectorizer
    VectorIndex ..> SearchHit
    TfidfVectorizer ..> tfidf
    VectorIndex ..> index
    cli ..> VectorIndex
```

## Running the tests

```bash
python -m pytest -q
```

## Project layout

```
vector-search-lite/
├── vector_search_lite/
│   ├── tfidf.py    # TF-IDF vectorizer
│   └── index.py    # cosine-similarity search index
├── tests/
└── pyproject.toml
```

## Notes and limitations

- TF-IDF is lexical: it matches shared words, not paraphrases. For true semantic
  matching you would swap in learned embeddings, the index/cosine layer stays the same.
- The index refits when documents change, which is ideal for small in-memory
  corpora rather than millions of documents.

## License

Released under the [MIT License](LICENSE).
