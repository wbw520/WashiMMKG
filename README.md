# WashiMMKG and WikiWalk

Code for *Enhancing Washi Reasoning in MLLMs via Multimodal Knowledge Graphs and Agentic
Retrieval-Augmented Generation*.

The repository holds two things: the pipeline that builds **WashiMMKG**, a multimodal
knowledge graph of Japanese handmade paper, and **WikiWalk**, the agentic retrieval method
evaluated on it. The graph and the benchmark are distributed separately (see *Data*
below) because they are large and because the source material has its own terms of use.

## Layout

| Path | What it is |
|---|---|
| `washi_kg/` | Graph construction: Extractor → Filter → Detector → Creator |
| `wikirag/` | Retrieval and evaluation: the walk, the baselines, the judge |
| `bench/` | Benchmark construction (templates, verbalisation, validation, split) |
| `tools/` | Cleaning, figures, table filling, number checking, supplement |
| `build_kg.py` | Entry point for construction and export |
| `config.yaml` | Thresholds, model names and paths — nothing is hard-coded |

`wikirag/` is the part a reader of the paper most likely wants:

- `page.py` renders an entity as the page the navigator observes
- `walker.py` does root initialisation, the cite/follow split and chain verification
- `pipeline.py` merges the chains and calls the answerer
- `baselines.py` holds Direct, Know, Know⁺, FMT-RAG, GraphRAG and ReAct, and the three
  baselines added in revision: a hybrid text retriever (BM25 and a dense sentence encoder
  over the triple sentences, combined by reciprocal-rank fusion), a one-hop
  entity-neighbourhood retriever in the manner of MuseKG, and the multi-agent retriever of
  our earlier paper (Wang et al., ICCV 2025)
- `evaluate.py` runs any method over a split and writes one result file, with the tokens
  the server counted for it

Every prompt is in the repository: graph construction in `washi_kg/prompts.py`, question
verbalisation in `bench/prompts.py`, closed-book answering in `bench/validate.py`,
retrieval, answering, ReAct and the added baselines in `wikirag/prompts.py`, and answer
grading in `wikirag/evaluate.py` (`JUDGE_SYSTEM`).

## Reproducing the paper

Serve a backbone with an OpenAI-compatible endpoint (vLLM is what we used), then:

```bash
# the reported configuration
python -m wikirag.evaluate --method wikiwalk --split test \
  --no-captions --hide-answer-captions --beam 5 --max-depth 4 --budget 16 \
  --base-url http://127.0.0.1:8100/v1 --model gemma-4-31b-it \
  --clip-device cuda:0 --out results/wikiwalk.test.json

# a baseline, same evidence budget
python -m wikirag.evaluate --method react --split test \
  --no-captions --hide-answer-captions --budget 16 \
  --base-url http://127.0.0.1:8100/v1 --model gemma-4-31b-it \
  --clip-device cuda:0 --out results/react.test.json

# the baselines added in revision: text (hybrid text retrieval), onehop, mar
python -m wikirag.evaluate --method text --split test \
  --no-captions --hide-answer-captions --budget 16 \
  --base-url http://127.0.0.1:8100/v1 --model gemma-4-31b-it \
  --clip-device cuda:0 --out results/text-hybrid.json

# WikiWalk at about ReAct's number of calls: one query walker, no chain verification
python -m wikirag.evaluate --method wikiwalk --split test \
  --no-captions --hide-answer-captions --beam 5 --max-depth 4 --budget 16 \
  --subqueries 1 --no-verify \
  --base-url http://127.0.0.1:8100/v1 --model gemma-4-31b-it \
  --clip-device cuda:0 --out results/wikiwalk-lite.json

# matched evidence: answer again from WikiWalk's stored evidence, cut for each question
# to the number of triples ReAct passed
python -m wikirag.evaluate --method replay --split test \
  --no-captions --hide-answer-captions --budget 16 \
  --evidence-from results/wikiwalk.test.json --match-count-to results/react.test.json \
  --base-url http://127.0.0.1:8100/v1 --model gemma-4-31b-it \
  --out results/replay-wikiwalk-at-react.json

# image queries with the query image itself left out of the image index
python -m wikirag.evaluate --method wikiwalk --split test --type multimodal \
  --holdout-query-image --no-captions --hide-answer-captions --beam 5 --max-depth 4 \
  --budget 16 --base-url http://127.0.0.1:8100/v1 --model gemma-4-31b-it \
  --clip-device cuda:0 --out results/holdout-wikiwalk.json

# one fixed judge re-grades a finished run without re-running retrieval
python tools/rejudge.py --url http://127.0.0.1:8100/v1 --model gemma-4-31b-it \
  --only 'react.test.*.json' --workers 16
```

`tools/fill_paper.py` writes measured numbers into the manuscript, and
`tools/check_paper_numbers.py` verifies that every number in the tables still matches the
result file it came from. `tools/make_supplement.py` regenerates the supplementary tables
(the sections added in revision are in `tools/make_supplement_revision.py`).
`tools/graph_audit.py make` writes the self-contained page on which the graph was audited
against its sources, and `tools/graph_audit.py score` reads the exported labels.

## Evaluation protocol

Two settings decide what a run means and are worth stating explicitly:

- `--no-captions` blanks every image caption, in the graph and in the benchmark records.
  All reported results use it. Showing every caption raises accuracy by 0.0120 by leaking
  the answer on multimodal-chain questions, where accuracy goes from 0.268 to 0.490; it is
  reported as a bound on leakage, not as a variant of the method.
- `--budget K` is the number of triples handed to the answerer, and is the same for every
  retrieval method so the comparison isolates *which* evidence a method finds rather than
  how much it may show.

Grading uses one fixed judge (Gemma-4-31B) for every backbone. Letting each backbone grade
its own answers mixes self-preference with the weaker models' grading ability, and the two
cannot be separated afterwards.

## Data

The graph, the benchmark, the 92 questions written independently of the graph and the
images that we are entitled to pass on are at
<https://huggingface.co/datasets/wbw520wbw520/WashiMMKG>, available to anyone who accepts
the data use agreement. Request access on that page: the form shows the agreement in full
and asks for your name, institution, project and intended use, and the corresponding author
then grants access. The agreement ([DATA_USE_AGREEMENT.md](DATA_USE_AGREEMENT.md)) permits
non-commercial research and teaching, which includes reproducing the results of the paper
and evaluating other methods on the benchmark, and it does not permit commercial use.

The dataset holds every text component in full and 255 of the graph's 610 images (213
recorded by the authors or provided by their collaborators, 42 from Wikimedia Commons).
Images that we cannot redistribute are listed in its manifest with their source, and a
recovered file address where one exists. With the dataset downloaded,

```bash
python tools/place_images.py --data ../WashiMMKG
```

puts all of them where the graph expects: it unpacks the supplied ones and downloads the
rest, verifying each against the checksum recorded when the image was first collected.
Text-only reproduction does not need them; the multimodal and multimodal-chain templates
do. Point the code at the graph and the benchmark by setting the paths in `config.yaml`;
`WASHI_RESULTS` selects which results directory the reporting tools read.

To run the independent questions, copy the dataset's `independent_questions/` folder to
`bench/independent/` and pass `--qa bench/independent/questions.json --split all` to
`wikirag.evaluate`. They have no reference triples, so only answer accuracy is reported.

## License

The code is released under the Apache License 2.0; see `LICENSE`. The graph, the benchmark,
the independent questions and the images are available separately under the data use
agreement described above.

## Citation

Please cite the paper. A BibTeX entry will be added here on publication.
