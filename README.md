# Fast-Axolotl

[![CI](https://github.com/neul-labs/fast-axolotl/actions/workflows/ci.yml/badge.svg)](https://github.com/neul-labs/fast-axolotl/actions/workflows/ci.yml)
[![Compatibility](https://github.com/neul-labs/fast-axolotl/actions/workflows/compatibility-tests.yml/badge.svg)](https://github.com/neul-labs/fast-axolotl/actions/workflows/compatibility-tests.yml)
[![PyPI](https://img.shields.io/pypi/v/fast-axolotl.svg)](https://pypi.org/project/fast-axolotl/)
[![Python](https://img.shields.io/pypi/pyversions/fast-axolotl.svg)](https://pypi.org/project/fast-axolotl/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

**Rust extensions for [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) fine-tuning — streaming data loading, parallel hashing and sequence packing in Rust.** Fast, memory-efficient building blocks for Axolotl data pipelines.

> **Status:** fast-axolotl ships as a library of standalone functions you call from your data pipeline. The import-time shim does not yet hook into Axolotl's own code paths (checked against Axolotl 0.22), so importing it alone does not change Axolotl's behaviour ([#2](https://github.com/neul-labs/fast-axolotl/issues/2)).

**Links:** [Website](https://fast-axolotl.neullabs.com) · [Docs](https://docs.neullabs.com/fast-axolotl) · [GitHub](https://github.com/neul-labs/fast-axolotl)

## Highlights

- **Standalone Rust functions** - Call streaming, hashing, packing and padding directly from Python
- **Batched streaming reader** - Memory-efficient Rust data loading for Parquet, Arrow, JSON and CSV (benchmark being reworked: [#5](https://github.com/neul-labs/fast-axolotl/issues/5))
- **Parallel hashing** - Multi-threaded SHA256 for deduplication
- **Cross-platform** - Linux, macOS, Windows with Python 3.10-3.13

## Quick Start

```bash
uv add fast-axolotl
```

or

```bash
pip install fast-axolotl
```

```python
from fast_axolotl import deduplicate_indices

# Multi-threaded SHA256 deduplication of dataset rows
unique_indices, hashes = deduplicate_indices(rows)
```

## Benchmark Results

Tested on Linux x86_64, Python 3.11, 16 CPU cores:

| Operation | Data Size | Rust | Python | Speedup |
|-----------|-----------|------|--------|---------|
| Parallel Hashing (SHA256) | 100,000 rows | 0.027s | 0.052s | **1.9x** |
| Token Packing | 10,000 sequences | 0.079s | 0.033s | 0.4x* |
| Batch Padding | 10,000 sequences | 0.200s | 0.105s | 0.5x* |

*Token packing and batch padding show overhead for small datasets due to FFI costs.

The streaming benchmark is being reworked to compare batched iteration on both sides and to measure peak memory on large files ([#5](https://github.com/neul-labs/fast-axolotl/issues/5)).

See [BENCHMARK.md](BENCHMARK.md) for detailed results.

## Compatibility

Standalone features tested:

| Feature | Status |
|---------|--------|
| Rust Extension Loading | Tested |
| Module Shimming | Tested |
| Streaming (Parquet, JSON, CSV, Arrow) | Tested |
| Token Packing | Tested |
| Parallel Hashing | Tested |
| Batch Padding | Tested |
| Axolotl Integration | Not yet: Axolotl does not call the shim ([#2](https://github.com/neul-labs/fast-axolotl/issues/2)) |

See [COMPATIBILITY.md](COMPATIBILITY.md) for full test results.

## Features

### 1. Streaming Data Loading

Memory-efficient streaming for large datasets:

```python
from fast_axolotl import streaming_dataset_reader

for batch in streaming_dataset_reader(
    "/path/to/large_dataset.parquet",
    dataset_type="parquet",
    batch_size=1000,
    num_threads=4
):
    process(batch)
```

Supports: Parquet, Arrow, JSON, JSONL, CSV, Text (with ZSTD/Gzip compression)

Arrow `List`, `LargeList` and `FixedSizeList` values arrive as Python lists.
For example, a `LargeList<Int64>` column with a null row, an empty list and a
list containing a null element can yield `[None, [], [3, None]]`.

For JSON and JSONL records, each batch includes the fields seen in that batch.
A missing field gets `None` at that row's position, so values stay aligned across columns.

### 2. Token Packing

Replace inefficient `torch.cat()` loops:

```python
from fast_axolotl import pack_sequences

result = pack_sequences(
    sequences=[[1, 2, 3], [4, 5], [6, 7, 8, 9]],
    max_length=2048,
    pad_token_id=0,
    eos_token_id=2
)
# Returns: {'input_ids': [...], 'labels': [...], 'attention_mask': [...]}
```

Both packers keep sequences together when they fit in a row. Longer sequences
span multiple rows without losing tokens. `pack_sequences` adds one EOS per
sequence and a masked separator if EOS leaves room in the row.
`concatenate_and_pack` keeps the supplied labels and masks aligned with the tokens.

### 3. Parallel Hashing

Multi-threaded SHA256 for deduplication:

```python
from fast_axolotl import parallel_hash_rows, deduplicate_indices

hashes = parallel_hash_rows(rows, num_threads=0)  # 0 = auto

# Or get unique indices directly
unique_indices, new_hashes = deduplicate_indices(rows)
```

### 4. Batch Padding

Efficient sequence padding:

```python
from fast_axolotl import pad_sequences

padded = pad_sequences(
    [[1, 2, 3], [4, 5]],
    target_length=8,
    pad_value=0,
    padding_side="right"
)
```

## Installation

### From PyPI

```bash
uv pip install fast-axolotl
```

### From Source

```bash
git clone https://github.com/neul-labs/fast-axolotl
cd fast-axolotl

# Using uv (recommended)
uv pip install -e .

# Or with pip + maturin
pip install maturin
maturin develop --release
```

## Documentation

- [Installation Guide](docs/installation.md)
- [Usage Guide](docs/usage.md)
- [API Reference](docs/api.md)
- [Benchmarks](docs/benchmarks.md)
- [Compatibility](docs/compatibility.md)
- [Contributing](docs/contributing.md)

## Configuration

Axolotl config integration (for example a `dataset_use_rust_streaming` option, and parallel hashing for `dedupe`) is planned. Axolotl does not read these settings yet ([#2](https://github.com/neul-labs/fast-axolotl/issues/2)); call the functions above directly in the meantime.

## Development

```bash
git clone https://github.com/neul-labs/fast-axolotl
cd fast-axolotl

uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
maturin develop

# Run tests
pytest -v

# Run benchmarks
python scripts/benchmark.py

# Run compatibility tests
python scripts/compatibility_test.py
```

## Contributing

New contributors are welcome. Start with an issue labelled [`good first issue`](https://github.com/neul-labs/fast-axolotl/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22): each one names the files involved and says when it is done. Comment "I'd like to take this" to claim it, then see [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md) for setup and the checks CI runs. Questions go to [Discussions](https://github.com/neul-labs/fast-axolotl/discussions).

## Support

Questions or bugs? Reach out via:

- GitHub Issues: https://github.com/neul-labs/fast-axolotl/issues
- GitHub Discussions: https://github.com/neul-labs/fast-axolotl/discussions

## Maintainers

Fast-Axolotl is built and maintained by [Neul Labs](https://www.neullabs.com) (<contact@neullabs.com>).

## Part of the Neul Labs toolchain

Fast-Axolotl is part of the Neul Labs accelerators family. Explore the rest of the toolchain from [Neul Labs](https://www.neullabs.com):

| Project | What it does |
|---------|--------------|
| [fast-litellm](https://fast-litellm.neullabs.com) | Drop-in Rust acceleration for LiteLLM. |
| [fast-langgraph](https://fast-langgraph.neullabs.com) | Rust accelerators for LangGraph — Rust-backed checkpointing, state updates and caching. |
| [fast-crewai](https://fast-crewai.neullabs.com) | Drop-in Rust acceleration for CrewAI. |
| [fastagentic](https://fastagentic.neullabs.com) | Build agents with any framework; ship them with FastAgentic. |

## License

MIT
