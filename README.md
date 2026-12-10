# Galaxy Mining

**Neural frequent subgraph mining on Galaxy scientific workflow graphs with Neo4j Aura integration.**

Galaxy Mining models bioinformatics tool executions across user sessions as a weighted, directed co-occurrence graph and applies a pre-trained Graph Neural Network (**SPMiner / NeuroMatch**) to extract recurring multi-tool workflow motifs (3–8 tools). Discovered subgraph patterns are exported as Cypher parameters and mapped back into **Neo4j Aura** alongside sessions for interactive motif and co-occurrence exploration.

---

## Architecture & Pipeline

```mermaid
flowchart LR
    A["Galaxy Workflow Sessions<br/>(2,000 sessions / 13,139 jobs)"] --> B["Tool Co-Occurrence Graph<br/>(120 Tool nodes, 5,933 directed edges)"]
    B --> C["PyG / NetworkX Export & Labeling<br/>(aura_tool_graph_attr_weighted.pkl)"]
    C --> D["Neural Subgraph Miner (SPMiner)<br/>Pre-trained GNN + Greedy Decoder"]
    D --> E["Mined Subgraph Patterns<br/>(results/mined_patterns_fast.pkl)"]
    E --> F["Cypher Parameter Export<br/>(data/patterns_param.cypher.txt)"]
    F --> G["Neo4j AuraDB<br/>(:Pattern)-[:INCLUDES]->(:Tool)<br/>(:Pattern)-[:APPEARS_IN]->(:Session)"]
```

---

## Verified Dataset & Mining Results

All metrics below are measured directly from the repository artifacts (`data/aura_tool_graph_attr_weighted.pkl`, `data/sessions.json`, and `results/mined_patterns_fast.pkl`):

### 1. Tool Co-Occurrence Graph (`data/aura_tool_graph_attr_weighted.pkl`)

| Metric | Verified Value |
| --- | --- |
| Graph Type | Directed, weighted (`nx.DiGraph`) |
| Tool Nodes | **120** (45 named Galaxy tools + 75 synthetic `Tool_001`–`Tool_075`) |
| Directed `TOOL_CO_OCCURRENCE` Edges | **5,933** (density `0.4155`, includes `64` self-loops) |
| Total Transition Weight | **19,675** (min `1`, max `772`, mean `3.32`) |
| Directed Degree per Node | Mean in/out degree `49.44` (total degree range `70`–`170`) |
| Strongest Transition | `Samtools_Sort → Samtools_Index` (`weight = 772`) |
| Highest-Strength Hub Tool | `MultiQC` (`weighted degree = 2,382`; total degree `169`) |

<p align="center">
  <img src="docs/assets/tool_graph_overview.png" alt="Galaxy Tool Co-Occurrence Graph Overview" width="100%" />
</p>

### 2. Mined Subgraph Patterns (`results/mined_patterns_fast.pkl`)

Running `scripts/run_miner.py` under the `FAST` profile (`n_neighborhoods=400`, `n_trials=150`, `subgraph_sample_size=128`, `batch_size=32`, `out_batch_size=5`, `min_pattern_size=3`, `max_pattern_size=8`) extracted **28 directed subgraph patterns** containing **65 unique tools** (`26` named Galaxy tools and `39` `Tool_XXX` nodes):

| Motif Size (Nodes) | Patterns Mined | Directed Edges (Min–Max) | Mean Directed Edges |
| :---: | :---: | :---: | :---: |
| **3** | 3 | 4 – 4 | 4.00 |
| **4** | 5 | 6 – 7 | 6.60 |
| **5** | 5 | 9 – 10 | 9.60 |
| **6** | 5 | 14 – 17 | 15.20 |
| **7** | 5 | 19 – 21 | 20.60 |
| **8** | 5 | 26 – 29 | 27.00 |

- **Most frequent tools in mined patterns:** `Tool_074` (9 patterns), `Minimap2` (7), `Samtools_Sort` (6), `Rscript` (5), `Bedtools_intersect` (4), `MultiQC` (4), `featureCounts` (4).
- **Sample extracted motifs (`data/patterns_param.cypher.txt`):**
  - `P001` (3 nodes, 4 edges): `MAFFT`, `Diamond`, `Tool_055`
  - `P002` (3 nodes, 4 edges): `Bedtools_intersect`, `Minimap2`, `Tool_032`
  - `P008` (4 nodes, 7 edges): `Samtools_Sort`, `BWA-MEM`, `Tool_027`, `Tool_046`
  - `P010` (5 nodes, 10 edges): `featureCounts`, `DESeq2`, `Rscript`, `Tool_052`, `Tool_030`
- **Full profile (`MINER_PROFILE=FULL`):** <!-- TODO: add metric (run FULL profile with 2,000 neighborhoods / 1,000 trials and record pattern count and runtime for results/mined_patterns.pkl) -->

<p align="center">
  <img src="docs/assets/mined_patterns_summary.png" alt="SPMiner Mined Patterns Summary" width="100%" />
</p>

<!-- TODO: Visual — Add a Neo4j Aura Bloom / Browser screenshot here (`docs/assets/neo4j_aura_pattern_graph.png`) showing (:Pattern)-[:INCLUDES]->(:Tool) and (:Pattern)-[:APPEARS_IN]->(:Session) subgraphs -->

---

## Tech Stack

- **Core ML & Graph Processing:** Python 3.11 (`environment.yml`), PyTorch `2.3.1+cpu`, PyTorch Geometric `2.5.3`, DeepSNAP `0.2.1`, NetworkX `3.2.1`, NumPy `2.3.3`, SciPy `1.16.2`, scikit-learn `1.7.2`
- **Subgraph Mining Engine:** Integrated SNAP Neural Subgraph Learning (`neural-subgraph-matcher-miner/`, NeuroMatch + SPMiner) with pre-trained checkpoint `ckpt/model.pt`
- **Graph Database & Export:** Neo4j Python Driver `5.28.2`, Neo4j AuraDB Cypher scripts, `python-dotenv` `1.1.1`
- **Visualization & Inspection:** Matplotlib `3.10.6`, Pandas `2.3.3`

---

## Quickstart & Reproducibility

### 1. Environment Setup

```bash
git clone https://github.com/nathnael-desta/galaxy-mining.git
cd galaxy-mining

conda create -n galaxy311 python=3.11 -y
conda activate galaxy311
pip install -r requirements.txt
```

Verify imports and checkpoint availability (`neural-subgraph-matcher-miner/ckpt/model.pt`):

```bash
PYTHONPATH=neural-subgraph-matcher-miner python scripts/smoke_env.py
```

> **Note:** Several helper scripts resolve paths relative to `~/galaxy-mining` by default; clone into `~/galaxy-mining` or adjust `BASE`/`OUT_DIR` in the scripts if running from another directory.

### 2. Graph Preparation (Optional — Pre-built Graph Included)

The repository already ships `data/aura_tool_graph_attr_weighted.pkl` and `data/sessions.json`. To regenerate synthetic workflow data or pull from Neo4j Aura:

```bash
# Synthetic Galaxy workflow co-occurrence graph (120 tools, 7 embedded motifs, seed=42)
python scripts/generate_tool_cooc.py
python scripts/generate_sessions.py

# Or export an existing Neo4j Aura graph (requires NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD in .env)
python scripts/export_aura_to_pyg.py
python scripts/label_pickle.py
```

### 3. Run the Neural Subgraph Miner

```bash
# FAST profile (400 neighborhoods, 150 trials -> results/mined_patterns_fast.pkl)
PYTHONPATH=neural-subgraph-matcher-miner python scripts/run_miner.py

# FULL profile (2000 neighborhoods, 1000 trials -> results/mined_patterns.pkl)
MINER_PROFILE=FULL PYTHONPATH=neural-subgraph-matcher-miner python scripts/run_miner.py
```

`scripts/run_miner.py` automatically patches `common.models.SAGEConv.forward` (default `edge_weight=1`) and NumPy 2.x `VisibleDeprecationWarning` compatibility before invoking `subgraph_mining.decoder`.

### 4. Inspect Results & Export to Neo4j Aura

```bash
python scripts/results_checker.py
python scripts/export_patterns_for_aura.py   # writes data/patterns_param.cypher.txt
```

---

## Neo4j Aura Integration & Cypher Queries

1. **Create Tool nodes & co-occurrence edges:** Run `data/load_tools.cypher` and `data/load_tool_cooc.cypher` (and optionally `data/load_sessions.cypher` for the 2,000 sessions / 13,139 jobs).
2. **Load mined patterns:** Paste `data/patterns_param.cypher.txt` into Neo4j Browser to define `$patterns`, then execute:

```cypher
UNWIND $patterns AS pat
CREATE (p:Pattern {id: pat.pid, size: pat.size, edge_count: pat.edge_count})
WITH p, pat
UNWIND pat.nodes AS toolId
MATCH (t:Tool {id: toolId})
MERGE (p)-[:INCLUDES]->(t);
```

3. **Derive pattern-to-pattern co-occurrence (`CO_OCCURS_WITH`) across sessions:**

```cypher
MATCH (p1:Pattern)-[:APPEARS_IN]->(s:Session)<-[:APPEARS_IN]-(p2:Pattern)
WHERE p1 <> p2
MERGE (p1)-[r:CO_OCCURS_WITH]-(p2)
ON CREATE SET r.weight = 1
ON MATCH SET r.weight = r.weight + 1;
```

<details>
<summary>Example Exploration Queries (Patterns, Sessions, Tools, and Motif Co-Occurrence)</summary>

```cypher
// Inspect a specific mined pattern and its tools
MATCH (p:Pattern {id: "P005"})-[:INCLUDES]->(t:Tool)
RETURN p, t;

// Find all patterns that include FastQC
MATCH (t:Tool {id: "FastQC"})<-[:INCLUDES]-(p:Pattern)
RETURN t, p;

// Find all patterns appearing in a session
MATCH (s:Session {id: "S123"})<-[:APPEARS_IN]-(p:Pattern)
RETURN s, p;

// Find patterns that co-occur with P001 across sessions
MATCH (:Pattern {id: "P001"})-[:CO_OCCURS_WITH]-(p2:Pattern)
RETURN p2.id, p2.size, p2.edge_count, p2;
```

</details>

---

## Project Structure

```text
galaxy-mining/
├── data/
│   ├── aura_tool_graph_attr_weighted.pkl  # Weighted directed DiGraph fed into SPMiner
│   ├── aura_tool_graph.pt / .edgelist     # PyG tensor & TSV edgelist exports
│   ├── aura_tool_index.json               # tool2idx / idx2tool mappings (120 tools)
│   ├── sessions.json                      # 2,000 synthetic sessions (13,139 jobs)
│   ├── load_tools.cypher                  # Neo4j Tool node loader
│   ├── load_tool_cooc.cypher              # Neo4j TOOL_CO_OCCURRENCE edge loader
│   ├── load_sessions.cypher               # Neo4j Session/User/Job loader
│   └── patterns_param.cypher.txt          # :param $patterns payload for Aura Browser
├── docs/
│   └── assets/
│       ├── tool_graph_overview.png        # Top transitions & degree distribution chart
│       └── mined_patterns_summary.png     # Motif size & tool frequency chart
├── neural-subgraph-matcher-miner/         # SNAP NeuroMatch + SPMiner GNN codebase & ckpt/model.pt
├── results/
│   └── mined_patterns_fast.pkl            # 28 mined NetworkX DiGraph motifs (FAST profile)
├── scripts/
│   ├── run_miner.py                       # Main entry point (FAST / FULL profiles + runtime patches)
│   ├── generate_tool_cooc.py              # Synthetic Galaxy tool co-occurrence generator
│   ├── generate_sessions.py               # Random-walk session generator + Cypher emitter
│   ├── export_aura_to_pyg.py              # Neo4j Aura -> PyG & NetworkX exporter
│   ├── label_pickle.py                    # Adds node id/label & float edge_weight attributes
│   ├── export_patterns_for_aura.py        # Converts mined pickle -> Cypher :param file
│   ├── results_checker.py                 # Quick inspection of mined_patterns_fast.pkl
│   └── smoke_env.py                       # Environment & checkpoint verification
├── environment.yml
├── requirements.txt
└── LICENSE
```

---

## Credits & References

- **Galaxy Project** — Open-source scientific workflow platform ([galaxyproject.org](https://galaxyproject.org)).
- **Neural Subgraph Learning (NeuroMatch & SPMiner)** — Adapted from [snap-stanford/neural-subgraph-learning-GNN](https://github.com/snap-stanford/neural-subgraph-learning-GNN) (Ying et al., *Representation Learning for Frequent Subgraph Mining*).

## License

Released under the [MIT License](LICENSE).
