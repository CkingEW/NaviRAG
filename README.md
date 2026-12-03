# NaviRAG: Navigation-Based Retrieval-Augmented Generation

**NaviRAG** is an advanced Retrieval-Augmented Generation (RAG) framework designed to tackle complex multi-hop reasoning tasks. By constructing a knowledge graph from your corpus and employing a Reinforcement Learning (RL) agent, NaviRAG learns to "navigate" from a query to the correct supporting documents, outperforming traditional dense retrieval methods.

![The framework of NaviRAG](./figures/framework.jpg)


### ✨ Key Features

**NaviRAG** reformulates retrieval as a dynamic graph navigation problem, offering a robust alternative to static retrieval methods.

* **🧠 Dynamic Graph Navigation via RL**
Unlike static probability diffusion (e.g., PPR) or vector similarity, NaviRAG employs a **Reinforcement Learning (RL)** agent to actively traverse the Knowledge Graph. It sequentially selects reasoning paths, allowing for explicit multi-hop reasoning chains that mimic human deduction.
* **🛡️ Robustness Against Popularity Bias**
Traditional graph retrieval often gets trapped by high-degree "super-nodes" (hubs). NaviRAG's policy network is trained to identify and prune irrelevant branches, effectively bypassing popular distractors (e.g., distinguishing between a *producer* and a *director* despite structural similarities) to locate precise long-tail knowledge.
* **bridge Structure-Aware Query Expansion**
Bridges the modality gap between unstructured natural language queries and structured graphs. NaviRAG utilizes an LLM to extract structural triples from queries, ensuring precise initialization (seed node selection) for the navigation agent.
* **⚖️ Multi-View Hybrid Reranking**
Combines the best of multiple worlds. The final retrieval score is a weighted aggregation of:
1. **Dynamic Reasoning Signal:** The agent's navigation confidence (Policy Score).
2. **Semantic Relevance:** Vector similarity between query and document.
3. **Global Structure:** Static structural importance (PPR Score).


This hybrid approach ensures high recall while maintaining reasoning precision.
* **🌐 Schema-less OpenIE Support**
Designed for flexibility, NaviRAG operates on **Schema-less Knowledge Graphs** constructed via Open Information Extraction (OpenIE). It does not require expensive, pre-defined ontologies, making it adaptable to any raw text corpus.
* **⚡ Sample-Efficient Training**
Utilizes **Target-Driven Reward Shaping** to provide dense supervision signals. The agent can be effectively trained with limited data to achieve state-of-the-art performance on complex multi-hop QA benchmarks.


## Installation

NaviRAG uses a CUDA-capable NVIDIA GPU for the embedding model and navigation policy.

```bash
git clone https://github.com/CkingEW/NaviRAG.git
cd NaviRAG
conda create -y -n navirag python=3.12
conda activate navirag
python -m pip install -r requirements.txt
```

## Quick Start

Run the following commands from the repository root. The included synthetic
`sample` dataset exercises indexing, training, retrieval, and question answering.
It is not a benchmark. The embedding model is downloaded on first use if not cached.

The example uses an NVIDIA API key and the paper's LLM. Use an OpenAI-compatible
endpoint and model available to your account; if you change either, use the same
settings for training and evaluation.

```bash
read -r -s -p 'LLM API key: ' OPENAI_API_KEY
printf '\n'
export OPENAI_API_KEY
export LLM_BASE_URL="https://integrate.api.nvidia.com/v1"
export LLM_MODEL="meta/llama-4-maverick-17b-128e-instruct"
export EMBEDDING_MODEL="Qwen/Qwen3-Embedding-4B"

python scripts/train.py --dataset sample --epochs 1 \
  --llm_base_url "$LLM_BASE_URL" --llm_name "$LLM_MODEL" \
  --embedding_name "$EMBEDDING_MODEL" --save_dir outputs

python scripts/main.py --dataset sample \
  --llm_base_url "$LLM_BASE_URL" --llm_name "$LLM_MODEL" \
  --embedding_name "$EMBEDDING_MODEL" --save_dir outputs
```

Training selects the best checkpoint by validation Recall@10 and saves it as
`best_policy_paper.pth` under `outputs/<dataset>/<llm>_<embedding>/`. Evaluation
loads that checkpoint, reports retrieval recall, and generates answers from the
first 10 retrieved passages.

## Benchmark or Custom Data

Create the following files before running training. The repository includes only
the sample data; the scripts load the supplied splits without modifying them.

```text
datasets/2wikimultihopqa/
├── 2wikimultihopqa_corpus.json
├── train.json
├── val.json
└── test.json
```

The corpus is a JSON array of objects with `title` and `text` strings. Each
split is a JSON array of questions with answers and evidence annotations. The
included [sample files](datasets/sample/) show the format. Evidence titles and
text must match entries in the corpus. All three splits must be nonempty and
must not share questions.

To use the benchmark scale described in the paper, prepare 1,000 training
questions, 1,000 test questions, and a separate validation set. In both commands
above, replace `--dataset sample` with `--dataset 2wikimultihopqa`, and set
`--epochs 30` for training. A custom dataset uses the same file layout under
`datasets/<name>/` and does not need to match the benchmark size.

## Training and Retrieval

NaviRAG uses a two-layer LSTM and trains with REINFORCE and AdamW. It updates
the policy after eight learning trajectories and updates with any remaining
trajectories at the end of the epoch. The default inference uses beam search
and combines policy confidence, semantic similarity, and PPR for reranking.
If graph search finds no passage, it returns the dense ranking directly.

### Retrieval Performance

NaviRAG caches graph neighbors and batches device-to-host transfers of policy and
cosine scores by default. This leaves the beam search, PPR, score weights, and
checkpoints unchanged. To compare against the unoptimized path, initialize NaviRAG
with `BaseConfig(navirag_optimize_retrieval=False, ...)`.

The offline regression tests compare paths, document order, and scores without
calling an LLM:

```bash
python -m unittest discover -s tests
```

## 🤝 Acknowledgements

We learn the Knowledge Graph construction methods from [OSU-NLP-Group/HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG). 


## 🤝 Contribution

Contributions are welcome! Please open an issue or submit a pull request for improvements.

---

## 📂 Project Structure

```text
NaviRAG/
├── navirag/                 # Core library package
│   ├── NaviRAG.py           # Main class integrating Graph and RL logic
│   ├── StandardRAG.py       # Baseline Dense Passage Retrieval implementation
│   ├── embedding_store.py   # Vector storage management
│   ├── llm/                 # LLM interface wrappers
│   └── ...
├── scripts/                 # Execution scripts
│   ├── main.py              # Evaluation script for NaviRAG
│   ├── train.py             # Training script for the RL Agent
│   ├── main_dpr.py          # Standard RAG baseline script
│   └── ...
├── datasets/                # Sample data and local benchmark datasets
│   └── sample/
│       ├── sample_corpus.json
│       ├── test.json
│       ├── train.json
│       └── val.json
├── outputs/                 # Directory for logs, indices, and saved RL models
├── requirements.txt         # Project dependencies
└── README.md

```
