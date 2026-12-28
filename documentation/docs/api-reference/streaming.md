# Streaming API

This page covers the streaming reader, the Hugging Face row adapter,
and the helper functions Axolotl uses to decide whether to switch streaming
on.

All names are importable from `fast_axolotl`.

---

## `streaming_dataset_reader`

```python
def streaming_dataset_reader(
    file_path: str,
    dataset_type: str,
    batch_size: int = 1000,
    num_threads: int = 4,
) -> Iterator[Dict[str, Any]]
```

Stream batches from a dataset file. Yields `Dict[str, List[Any]]` where the
keys are column names and the values are batch-sized columns.

| Parameter | Type | Default | Notes |
|---|---|---|---|
| `file_path` | `str` | required | file or directory path |
| `dataset_type` | `str` | required | one of `auto`, `parquet`, `arrow`, `feather`, `csv`, `tsv`, `json`, `jsonl`, `text`, `hf_dataset` |
| `batch_size` | `int` | `1000` | rows per yielded batch |
| `num_threads` | `int` | `4` | accepted for compatibility; currently has no effect |

Arrow IPC and Feather V2 readers support uncompressed, LZ4 and Zstandard
record batches. For example, reading five 10-row batches with `batch_size=2`
yields 25 batches of two rows, in file order.

```python
from fast_axolotl import streaming_dataset_reader

for batch in streaming_dataset_reader("data.parquet", "parquet", batch_size=5000):
    texts = batch["text"]
    labels = batch["label"]
```

Raises:

- `ImportError` - Rust extension is not available
- `FileNotFoundError` - path does not exist
- `PermissionError` - access denied
- `ValueError` - invalid `dataset_type` or bad arguments
- `RuntimeError` - underlying Arrow / Parquet / JSON / CSV error

---

## `to_iterable_dataset`

```python
def to_iterable_dataset(
    file_path: str,
    dataset_type: str,
    batch_size: int = 1000,
    num_threads: int = 4,
) -> datasets.IterableDataset
```

Returns a Hugging Face iterable dataset with one dictionary per row. Each
iteration calls the Rust reader again. The input is a single shard, and
the reader builds all batches before returning the first one. A batch with
no columns has no row count, so the adapter raises `ValueError` for it.

---

## `RustStreamingDataset`

```python
class RustStreamingDataset:
    def __init__(
        self,
        file_path: str,
        dataset_type: str,
        batch_size: int = 1000,
        num_threads: int = 4,
        dataset_keep_in_memory: bool = False,
    )
```

Iterable wrapper around
[`streaming_dataset_reader`](#streaming_dataset_reader). Iteration yields
the same `Dict[str, List[Any]]` batches. Calling `with_format("numpy")` returns
a separate Hugging Face iterable of formatted rows.

```python
from fast_axolotl import RustStreamingDataset

dataset = RustStreamingDataset(
    file_path="data.parquet",
    dataset_type="parquet",
    batch_size=1000,
)

for batch in dataset:
    process(batch)
```

---

## `create_rust_streaming_dataset`

```python
def create_rust_streaming_dataset(
    cfg: dict,
    file_path: str,
    dataset_type: str,
) -> Optional[RustStreamingDataset]
```

Config-driven helper. Returns a `RustStreamingDataset` configured from an
Axolotl-style config dict (`batch_size`, etc.) when the Rust
extension is available and the config opts in
(`dataset_use_rust_streaming: true`); returns `None` otherwise.

---

## `should_use_rust_streaming`

```python
def should_use_rust_streaming(
    cfg: dict,
    file_size_bytes: Optional[int] = None,
) -> bool
```

Decide whether streaming is worth turning on for a given config and file
size. Returns `True` when any of the following hold (and the Rust extension
is available):

- `cfg["dataset_use_rust_streaming"]` is truthy
- `cfg["sequence_len"]` exceeds 10,000
- `file_size_bytes` exceeds roughly 1 GB

Used by `create_rust_streaming_dataset` to avoid streaming overhead on
small datasets where the in-memory path is fine.

---

## See also

- [Streaming Data Loading guide](../user-guide/streaming.md)
- [Auto-Shimming](../user-guide/shimming.md) - how Axolotl picks the reader up automatically
