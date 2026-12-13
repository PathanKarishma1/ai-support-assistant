# AI Customer Support Assistant (RAG)

A Retrieval-Augmented Generation (RAG) chatbot that answers customer questions **only from a company's own documents**, shows which document and page each answer came from, and says "I couldn't find this, please contact human support" when the answer is not in the documents.

The demo knowledge base is a fictional online store called **ShopEase** (refund, shipping, warranty, account, offers and product-care policies, 6 short PDFs).

**Live demo:** https://ai-support-assistant-7upwpnezdtgbl6m4lszatn.streamlit.app/

![Chat demo](docs/chat.png)

## Features
- Answers grounded in the uploaded PDFs, with source file, page and similarity shown for every answer
- Refuses out-of-scope questions instead of making something up
- **Hybrid search**: semantic (vector) search plus keyword (BM25) search, merged with Reciprocal Rank Fusion
- **Conversation memory**: follow-ups like "and for electronics?" are rewritten into standalone questions
- Handles greetings and thanks without calling the LLM
- Friendly error messages for API problems (wrong model name, bad key, rate limit)
- A built-in evaluation harness that compares search methods on a test set

## How it works
```
PDF -> page text -> overlapping chunks (800 chars, 150 overlap)
    -> embeddings (all-MiniLM-L6-v2) -> ChromaDB (cosine)

Question -> [rewrite if it is a follow-up]
         -> vector search (top 20)  +  BM25 keyword search (top 20)
         -> Reciprocal Rank Fusion -> top 4 chunks
         -> Gemini with a "answer ONLY from this context" prompt
         -> answer + sources
```

## Evaluation
I wrote a 28-question test set (`eval_hard.json`) with paraphrased questions, questions that need two documents, reasoning questions, typos, and out-of-scope questions. `eval.py` scores retrieval (does the right document appear in the top chunks, and how high) and `--answers` scores the final answers.

| Setup | Retrieval hit rate | MRR | Answer accuracy |
|---|---|---|---|
| Original: vector search, similarity cutoff 0.30 | 88% | 0.83 | 79% |
| Vector search, cutoff 0.05 | 96% | 0.91 | 89% |
| **Hybrid search, cutoff 0.05 (current)** | **96%** | **0.93** | **93%** |
| Hybrid + cross-encoder reranker (rejected) | 96% | 0.88 | not measured |

Hit rate and MRR are measured on the 25 in-scope questions; answer accuracy covers all 28, where the 3 out-of-scope questions count as correct only if the bot refuses.

**Honest notes**
- The test set is small and written by me, so one question is about 3.6 percentage points and LLM answers vary slightly between runs. Treat the numbers as indicative, not as a benchmark.
- My first test set (26 questions worded close to the documents) scored 100% on answers, which showed it was too easy to tell the search methods apart. The harder set is what made the comparison meaningful.

## What I learned
- **The biggest gain came from a bug fix, not a fancier model.** Hybrid search and a reranker initially changed nothing. A diagnostic script (`diagnose.py`) showed the correct chunk was always retrieved, but my 0.30 similarity cutoff threw it away. No cutoff could separate answerable from unanswerable questions (out-of-scope questions scored up to 0.52 similarity), so I lowered the cutoff to a safety floor and let the prompt handle refusals.
- **A general-purpose reranker did not help here.** `cross-encoder/ms-marco-MiniLM-L-6-v2` lowered MRR (0.88 vs 0.93) on short, clean support documents, so it is off by default (`SEARCH_MODE=hybrid_rerank` turns it on).
- **Testing the live app found a bug the eval missed.** The follow-up rewriter changed a complete question ("wat is the refnd timline") after an unrelated earlier question. The fix is a rule for when to rewrite, plus `test_followups.py` so it cannot silently return.

## Known limitations
- One in-scope test question still fails: "Where can I see where my order is right now?" (the tracking chunk ranks fifth with vector search and the answer uses only the top four).
- The knowledge base is small and fictional. Real documents would need smarter chunking (by headings) and a larger evaluation set.
- Answers depend on a hosted LLM, so they can vary and the free tier has rate limits.

## Run it locally
```bash
git clone <your-repo-url>
cd <your-repo-folder>
python -m venv venv
venv\Scripts\activate            # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
copy env.example .env            # then paste your Gemini API key inside .env
streamlit run app.py
```
Get a free key at https://aistudio.google.com/apikey. On first start the app indexes the PDFs in `data/` automatically. You can also upload your own PDFs in the sidebar.

This installs the lightweight setup: embeddings run through ChromaDB's ONNX build of the same `all-MiniLM-L6-v2` model, so PyTorch is not needed. To use PyTorch embeddings and the reranker experiment, also run `pip install -r requirements-extra.txt`. The evaluation numbers above were measured with the PyTorch version.

## Deployment
Deployed on Streamlit Community Cloud from this repository. The Gemini API key is stored in the platform's Secrets setting, never in the code. The app indexes the sample PDFs in `data/` on first start, so the database is rebuilt on every restart.

## Run the evaluations
```bash
python eval.py --file eval_hard.json                           # compare all search modes (free, no API calls)
python eval.py --file eval_hard.json --answers --mode hybrid   # also score final answers (uses the Gemini API)
python diagnose.py eval_hard.json                              # show raw scores behind each decision
python test_followups.py                                       # conversation-memory regression test
```

## Project structure
```
app.py                Streamlit chat interface
rag.py                RAG pipeline: ingest, hybrid search, rewrite, generate
eval.py               Retrieval and answer evaluation, compares search modes
eval_hard.json        28-question test set (harder)
eval_questions.json   26-question test set (easy)
diagnose.py           Raw score diagnostics
test_followups.py     Conversation-memory tests
data/                 Sample ShopEase PDFs
```

## Tech stack
Python, Streamlit, ChromaDB, sentence-transformers (all-MiniLM-L6-v2), rank-bm25, Google Gemini API.
