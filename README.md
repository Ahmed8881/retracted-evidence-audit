# Do medical search benchmarks contain retracted papers, and do search systems rank them lower?

Medical search and question-answering systems are often tested on fixed collections of papers. Papers can be retracted after a collection is built, or before. This project counts the retracted papers in four public collections (six splits) and asks whether three common retrievers treat them differently from similar papers that still stand.

## Answer

**The papers are there, and almost none are marked.** Matching by DOI or PubMed ID finds 504 retracted entries, about 1 per 1,000. Of these, 491 carry no retraction marker in the text that was read. For the 370 PubMedQA entries that text was only the question. In the three collections where titles and abstracts were read, 121 of 134 carry no marker.

| benchmark | documents | retracted | per 1,000 | no marker | no marker and retracted before release | title-only matches, unchecked |
|---|---|---|---|---|---|---|
| TREC-COVID | 171,332 | 122 | 0.71 | 109 | 52 | 59 |
| SciFact | 5,183 | 9 | 1.74 | 9 | 7 | 1 |
| NFCorpus | 3,633 | 3 | 0.83 | 3 | 0 | 2 |
| PubMedQA labeled | 1,000 | 1 | 1.00 | 1 | 1 | 0 |
| PubMedQA unlabeled | 61,249 | 44 | 0.72 | 44 | 21 | 2 |
| PubMedQA artificial | 211,269 | 325 | 1.54 | 325 | 180 | 0 |

These are full counts, not samples, so they have no sampling interval. Their error comes from matching. Title-only matches are not in the counts.

**No sign that the retrievers rank them differently.** In TREC-COVID, each retracted paper was compared with papers judged for the same topic, with the same relevance grade and year and a similar length. The table gives the chance that the retracted paper gets the higher score. A value of 0.5 means no difference.

| retriever | chance of outscoring a matched paper | 95% interval over topics |
|---|---|---|
| BM25 (word matching) | 0.449 | 0.375 to 0.521 |
| MiniLM (small general encoder) | 0.520 | 0.438 to 0.601 |
| MedCPT (biomedical encoder) | 0.504 | 0.428 to 0.580 |

This rests on 79 topic-paper pairs from 32 papers and 37 topics. The intervals are wide: a difference of about 10 points in either direction could be missed. For the 31 pairs judged relevant, the values are 0.398 (0.303 to 0.507) for BM25, 0.445 (0.332 to 0.567) for MiniLM and 0.465 (0.350 to 0.593) for MedCPT. All three are below 0.5 and all three intervals include it, so this group is too small to settle the question.

![Retracted papers per benchmark, and how they rank against matched papers](results/figure.png)

**A "RETRACTED:" title prefix moves a paper only a little.** The effect is measured against a neutral "ARTICLE:" prefix, in candidate lists with a median of 72 papers. With MedCPT the paper drops 3.1 more places on average (95% interval 1.4 to 4.7). With MiniLM the drop is 0.7 places (-0.2 to 1.6). With BM25 there is no difference.

**Benchmark scores do not change in the standard setup.** When the encoders rerank the top 50 BM25 results, nDCG@10 is the same whether or not retracted papers count as relevant, because none reaches a top 10. Only one retracted paper is in any BM25 top 50. As a stress test, all 122 retracted papers were added to every topic's list. Two things then happen:

- Adding them lowers nDCG@10 by 0.028 for MiniLM (0.016 to 0.043), from 0.728 to 0.700. For MedCPT the change is -0.003 (-0.008 to 0.001), from 0.718 to 0.715. MedCPT now ranks above MiniLM. Only 79 of the 6,100 added topic-paper pairs have a relevance judgement, and the metric counts the rest as not relevant. No control papers were added for comparison, so this drop cannot be blamed on retraction.
- Counting the retracted papers as not relevant then changes the score by a further -0.008 for MiniLM (-0.020 to 0.000) and -0.002 for MedCPT (-0.006 to 0.000). This step does not change the order of the systems.

## Run it

Python 3.12.

```
python -m venv .venv
.venv/Scripts/activate          # Linux and macOS: source .venv/bin/activate
pip install -r requirements.txt
python run.py                   # download, audit, ranking test, figure, main tables
python -m pytest
```

A run with the downloads and most embeddings already saved took 8 minutes on a busy 12-thread laptop with 4 threads and no GPU. The saved embeddings had taken about 60 minutes more, mostly for MedCPT, so expect over an hour the first time, plus about 1.4 GB of downloads. Embeddings are saved as they are made, so a stopped run continues.

## How it works

1. **Match.** Each document is looked up in the Retraction Watch release of 2026-12-24 by DOI, then PubMed ID. Reinstated papers, corrections and retraction notices are left out. If the identifier matches but the title clearly does not, the match goes to the list to check.
2. **Cross-check.** PubMed was asked about the matches that have a PubMed ID. It also lists 445 of the 504 as retracted, does not for 27, and could not be asked or gave no answer for 32.
3. **Set uncertain matches aside.** The 64 title-only matches and 2 title conflicts are in [results/matches_to_check.csv](results/matches_to_check.csv), with empty columns for a person to fill in. Nobody has checked them yet.
4. **Compare ranks.** Each retracted paper gets up to 10 controls. BM25 is computed over the whole collection. The encoders score only the BM25 top 50 per topic, the retracted papers and the controls.
5. **Intervals.** The bootstrap resamples whole topics, since pairs from one topic are related. Resampling papers instead gives similar intervals, in [results/ranking.json](results/ranking.json).

Matched identifiers are in [results/retracted_exact.csv](results/retracted_exact.csv). No abstracts, titles or author names are included.

## What this does not show

- It does not say the benchmark authors made a mistake. Many of these papers were retracted after release.
- A retraction does not always mean the findings are wrong. For 26 of the 504, the listed reasons include an administrative one, such as a publisher printing a paper twice or replacing it with a corrected version.
- The counts are probably low. In TREC-COVID, 33,012 documents have no DOI or PubMed ID, so only their titles could be compared.
- For PubMedQA only the question, which comes from the paper's title, was read, so a marker inside an abstract would be missed.
- The release date is the TREC-COVID corpus release, and the publication date of the dataset paper for the others. The papers were collected earlier than that.
- "No sign of a difference" is not proof that there is none. 48 of the 79 pairs are papers judged not relevant, and only 31 are relevant ones.
- The encoders did not search the full collection. The stress test favours retracted papers on purpose and is not a realistic score.
- No answers were generated, so nothing here says how a chatbot would use these papers.

## Related work

- Voorhees et al. [TREC-COVID: Constructing a Pandemic Information Retrieval Test Collection](https://arxiv.org/abs/2005.04474). Source of the topics and judgements.
- Jin et al. [PubMedQA: A Dataset for Biomedical Research Question Answering](https://arxiv.org/abs/1909.06146). One of the audited datasets.
- Thakur et al. [BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models](https://arxiv.org/abs/2104.08663). The versions of TREC-COVID, SciFact and NFCorpus used here.
- Jin et al. [MedCPT: Contrastive Pre-trained Transformers with Large-scale PubMed Search Logs for Zero-shot Biomedical Information Retrieval](https://arxiv.org/abs/2307.00589). The biomedical encoder.
- Javadi et al. [Contradictions in Context: Challenges for Retrieval-Augmented Generation in Healthcare](https://arxiv.org/abs/2511.06668). Shows that contradictory abstracts lower the quality of generated medical answers.
- Chen et al. [Pub-Guard-LLM: Detecting Retracted Biomedical Articles with Reliable Explanations](https://arxiv.org/abs/2502.15429). Predicts retraction risk from an article.
- [Automated Detection of Retracted and Outdated Sources in Clinical Retrieval Corpora](https://osf.io/2zcy7), a study plan registered in November 2026. It compares ways to detect retracted papers in a test corpus.

A few web searches and arXiv queries in December 2026, combining retraction with retrieval, benchmarks and retrieval-augmented generation, turned up no earlier audit of these collections. That is a short search, not a full review.

Data: [Retraction Watch data from Crossref](https://gitlab.com/crossref/retraction-watch-data). The source files are downloaded, not copied here.

## Next question

If a retracted paper is retrieved, does a visible retraction notice in its text change the answer a language model writes?

MIT license for the code.
