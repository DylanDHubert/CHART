# CHART

**Coarse-to-Fine Hierarchical Attention for Recursive Traversal**

CHART is a transformer-based model that traverses embedding space hierarchically using a tree structure. Unlike traditional vector search systems that navigate laterally across the embedding surface, CHART moves through hierarchical regions, learning relationships between semantically related embeddings.

## Overview

CHART addresses a fundamental limitation of embeddings: they only encode distances, not relationships. By combining embeddings (which contain semantic information) with transformers (which learn relationships), CHART learns to traverse embedding space in O(log N) time while maintaining a fixed-size attention window.

### Key Innovation

CHART organizes embeddings into a hierarchical tree where:
- Nodes are spherical clusters (cones) at multiple resolutions
- Parents contain centroid embeddings (mean of children)
- Traversal is coarse-to-fine, with the transformer deciding which regions to refine
- Sequence length stays bounded regardless of corpus size

## Architecture

### Model

The CHART model is a transformer encoder that:
- Processes sequences of node embeddings (centroids) with depth encodings
- Outputs per-node scores for expand/prune decisions
- Uses learnable depth embeddings to distinguish query (-1) from nodes (0-max_depth)
- Supports optional embedding normalization to keep embeddings on the hypersphere

### Traversal

CHART maintains a fixed-size active set:
1. Seed initial context with nodes from maximum depth that fit in sequence length
2. Run forward pass to get attention scores
3. Expand topK nodes (replace with children)
4. Prune lowest-attention nodes to maintain sequence length
5. Repeat for max_steps

This creates a bounded attention window that never exceeds seq_len, regardless of corpus size.

## Training

CHART uses a three-stage curriculum:

**Stage A: Localization**
- Descend hierarchy to locate a single document
- Single-target BCE loss
- Teaches basic tree geometry

**Stage B: Relational Localization**
- Find query and related documents
- Multi-target BCE with blended loss (union + separate)
- Teaches semantic routing and multi-path reasoning

**Stage C: Embedding Refinement** (not yet implemented)
- Reshape embedding space using InfoNCE loss
- Dynamic hierarchy maintenance

## Project Structure

```
avocado/
├── chart/              # Core CHART implementation
│   ├── model.py        # CHART model architecture
│   ├── dataset.py      # Data loading
│   ├── training.py     # Training and evaluation logic
│   └── traversal.py    # Seeding and expand/prune operations
│
├── scripts/            # Utility and analysis scripts
│   ├── analyze.py      # Main entry point for tree analysis
│   ├── analysis/       # Analysis modules (seeding, depth, leaves)
│   └── consolidate_tree.py  # Tree consolidation utility
│
├── tests/              # Test files
│   ├── training.py     # Quick training test
│   ├── backprop.py     # Backprop verification
│   └── sanity.py       # Sanity checks
│
├── train.py            # Main training entry point
├── data/               # Data files (tree, embeddings, samples)
└── chart.txt           # Design document
```

## Usage

### Training

```bash
python3 train.py
```

Training configuration is set in `train.py` main() function, including:
- Data split ratios (default: 70/15/15 train/val/test)
- Model hyperparameters
- Curriculum scheduling
- Checkpoint settings

### Analysis

```bash
# Analyze seeding strategy
python3 scripts/analyze.py seeding

# Analyze depth requirements
python3 scripts/analyze.py depth

# Analyze leaf distribution
python3 scripts/analyze.py leaves
```

### Testing

```bash
# Quick training test
python3 tests/training.py

# Backprop verification
python3 tests/backprop.py

# Sanity checks
python3 tests/sanity.py
```

## Data Format

The project expects:
- `data/tree.pkl`: Consolidated tree structure with nodes, parent_map, email mappings
- `data/samples.jsonl`: Training samples with query_id, target_leaf, ancestor_path, pos_ids
- `data/email_embeddings.npy`: Embedding matrix (N, 384)

## Key Features

- Fixed-size attention window: O(log N) traversal regardless of corpus size
- Full tree coverage: Seeding strategy guarantees all leaves are reachable
- Curriculum learning: Progressive training from localization to relational reasoning
- Validation and testing: Separate train/val/test splits with evaluation metrics
- Reproducible splits: Random seed ensures consistent data splits

## Current Status

- Stage A (Localization): Implemented
- Stage B (Relational): Implemented
- Stage C (Embedding Refinement): Not implemented
- Rotation augmentation: Not implemented

## References

See `chart.txt` for detailed design document and theoretical background.

# CHART
