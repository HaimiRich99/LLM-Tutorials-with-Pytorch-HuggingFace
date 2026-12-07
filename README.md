# RAG from scratch with PyTorch and BERT: learning notebook

A learning notebook that builds a minimal retrieval step with raw PyTorch and `transformers`: BERT embeddings, then dot-product and cosine similarity search, with no vector database or framework.

## What this is

The notebook is adapted from an IBM Skills Network lab (the original authors are credited at the end). The scenario: decide whether songs are suitable for children without running an LLM on every song. Instead, each song is embedded and matched against a fixed bank of pre-written content-safety answers.

> **Content note.** To test the classifier, the lab uses the full lyrics of real songs, including explicit ones (for example *Straight Outta Compton*) that contain profanity and a racial slur. They are kept unchanged because an explicit example is exactly what the classifier must catch. They are not my words or views, and the lyrics belong to their rights holders.

| File | Contents |
|---|---|
| `RAG_with_Pytorch.ipynb` | The worked notebook, with outputs from a CPU run on Colab |
| `RAG_with_Pytorch Exercise.ipynb` | The same notebook without the first utility cell (kept as an exercise copy) |

## How it works

1. **Tokenise** with `BertTokenizer` (`bert-base-uncased`). The notebook inspects `input_ids`, `token_type_ids` and attention masks, and decodes them back to text.
2. **Embed** with `BertModel`. Each text's embedding is the mean of its token embeddings, with padding positions removed using the attention mask (`aggregate_embeddings`, `text_to_emb`). Each text becomes a 768-dimensional vector.
3. **Build the knowledge base**: 8 content-safety questions (violence, explicit language, weapons, sexual content, educational value, and so on), each paired with a pre-written answer.
4. **Embed the queries**: lyrics of four songs, visualised with a 3D t-SNE plot.
5. **Retrieve**: rank the questions by dot product with the song embedding and print the answers for the top 3. A cosine-similarity version is added at the end.

## Results

Qualitative only. These are the top-3 retrieved answers printed in the notebook's saved outputs, not a measured accuracy:

| Song | Top-3 answers (dot product) |
|---|---|
| *Straight Outta Compton* | explicit language, violent themes, sexual content |
| *Sesame Street* theme | positive messages, educational value, explicit language |
| *Barney* theme | educational value, explicit language, positive messages |

For the two children's songs the top answers are the right ones, but "explicit language" still lands in the top 3. That shows the method's limit. Mean-pooled BERT embeddings without fine-tuning capture topic and register only loosely, and dot-product scores also grow with vector norm. With cosine similarity, the *Barney* top 3 no longer includes "explicit language", but it does include "not suitable for children".

## Run it

Open `RAG_with_Pytorch.ipynb` in Google Colab (File → Open notebook → GitHub) and run all cells. A CPU runtime is enough. The first code cells install pinned CPU builds of `torch` and `transformers`.

Locally:

```bash
git clone https://github.com/HaimiRich99/LLM-Tutorials-with-Pytorch-HuggingFace.git
cd LLM-Tutorials-with-Pytorch-HuggingFace
pip install jupyter torch transformers scikit-learn matplotlib tqdm
jupyter notebook RAG_with_Pytorch.ipynb
```

## Stack

Python, PyTorch, Hugging Face `transformers` (BERT), scikit-learn (t-SNE), matplotlib.

## What I learned / next steps

- How sentence embeddings are built from token embeddings: masking out padding before mean pooling changes the result.
- Why similarity choice matters: unnormalised dot product rewards long or high-norm inputs, while cosine similarity does not.
- Next: swap BERT mean pooling for a model trained for sentence similarity (e.g. `sentence-transformers`), add a small labelled set of songs to measure retrieval accuracy, and process long lyrics in chunks instead of truncating at 512 tokens.
