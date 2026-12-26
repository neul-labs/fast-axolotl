"""Tests for fast-axolotl."""

import json
import subprocess
import sys

import pytest


def test_import():
    """Test that fast_axolotl can be imported."""
    import fast_axolotl

    assert hasattr(fast_axolotl, "__version__")
    assert hasattr(fast_axolotl, "is_available")
    assert hasattr(fast_axolotl, "install")
    assert hasattr(fast_axolotl, "uninstall")


def test_version():
    """Test version string."""
    import fast_axolotl

    version = fast_axolotl.get_version()
    # Version should contain the package version
    import fast_axolotl as fa

    assert fa.__version__ in version


def test_version_comes_from_cargo_toml():
    """The Python and Rust versions both come from Cargo.toml, so they cannot drift."""
    import re
    from pathlib import Path

    import fast_axolotl as fa

    if not fa.is_available():
        pytest.skip("Rust extension not built")

    cargo_toml = Path(__file__).resolve().parents[1] / "Cargo.toml"
    match = re.search(r'^version\s*=\s*"([^"]+)"', cargo_toml.read_text(), re.M)
    assert match is not None

    from fast_axolotl._rust_ext import get_version as rust_version

    assert rust_version() == match.group(1)
    assert fa.__version__ == match.group(1)
    assert fa.get_version() == f"{fa.__version__} (rust: {rust_version()})"


def test_version_falls_back_to_the_rust_version(monkeypatch):
    """Without package metadata, __version__ is the version the extension was built with."""
    import fast_axolotl as fa

    def missing(_name):
        raise fa.PackageNotFoundError

    monkeypatch.setattr(fa, "_distribution_version", missing)
    monkeypatch.setattr(fa, "_get_rust_version", lambda: "9.9.9")
    assert fa._package_version() == "9.9.9"

    monkeypatch.setattr(fa, "_get_rust_version", None)
    assert fa._package_version() == "unknown"


def test_is_available():
    """Test is_available function."""
    import fast_axolotl

    result = fast_axolotl.is_available()
    assert isinstance(result, bool)


@pytest.mark.skipif(
    not pytest.importorskip("fast_axolotl").is_available(),
    reason="Rust extension not available",
)
class TestRustExtension:
    """Tests that require the Rust extension."""

    def test_streaming_reader_validation(self):
        """Test parameter validation in streaming reader."""
        from fast_axolotl import streaming_dataset_reader

        # Empty file_path should raise ValueError
        with pytest.raises(ValueError):
            list(streaming_dataset_reader("", "parquet"))

        # Empty dataset_type is valid (auto-detect), but non-existent file raises RuntimeError
        with pytest.raises(RuntimeError):
            list(streaming_dataset_reader("/tmp/nonexistent.parquet", ""))

    def test_rust_streaming_dataset_init(self):
        """Test RustStreamingDataset initialization."""
        from fast_axolotl import RustStreamingDataset

        dataset = RustStreamingDataset("/tmp/test.parquet", "parquet")
        assert dataset.file_path == "/tmp/test.parquet"
        assert dataset.dataset_type == "parquet"

        with pytest.raises(ValueError):
            dataset_empty = RustStreamingDataset("", "parquet")
            list(dataset_empty)

    def test_create_rust_streaming_dataset(self):
        """Test create_rust_streaming_dataset factory."""
        from fast_axolotl import create_rust_streaming_dataset

        dataset = create_rust_streaming_dataset(
            "/tmp/test.parquet", "parquet", batch_size=100
        )
        assert dataset.file_path == "/tmp/test.parquet"
        assert dataset.dataset_type == "parquet"
        assert dataset.batch_size == 100


@pytest.mark.skipif(
    not pytest.importorskip("fast_axolotl").is_available(),
    reason="Rust extension not available",
)
class TestTokenPacking:
    """Tests for token packing acceleration."""

    def test_pack_sequences_basic(self):
        """Test basic sequence packing."""
        from fast_axolotl import pack_sequences

        sequences = [[1, 2, 3], [4, 5], [6, 7, 8, 9]]
        result = pack_sequences(
            sequences, max_length=10, pad_token_id=0, eos_token_id=2, label_pad_id=-100
        )

        assert "input_ids" in result
        assert "labels" in result
        assert "attention_mask" in result
        assert all(len(seq) == 10 for seq in result["input_ids"])

    def test_concatenate_and_pack(self):
        """Test concatenate_and_pack function."""
        from fast_axolotl import concatenate_and_pack

        input_ids = [[1, 2, 3], [4, 5, 6]]
        labels = [[1, 2, 3], [4, 5, 6]]
        attention_masks = [[1, 1, 1], [1, 1, 1]]

        result = concatenate_and_pack(
            input_ids,
            labels,
            attention_masks,
            max_length=10,
            pad_token_id=0,
            label_pad_id=-100,
        )

        assert "input_ids" in result
        assert all(len(seq) == 10 for seq in result["input_ids"])


@pytest.mark.skipif(
    not pytest.importorskip("fast_axolotl").is_available(),
    reason="Rust extension not available",
)
class TestParallelHashing:
    """Tests for parallel hashing acceleration."""

    def test_parallel_hash_rows(self):
        """Test parallel hashing."""
        from fast_axolotl import parallel_hash_rows

        rows = ["row1", "row2", "row3", "row1"]  # row1 repeated
        hashes = parallel_hash_rows(rows, num_threads=2)

        assert len(hashes) == 4
        assert hashes[0] == hashes[3]  # Same input = same hash
        assert hashes[0] != hashes[1]  # Different input = different hash
        assert all(len(h) == 64 for h in hashes)  # SHA256 = 64 hex chars

    def test_deduplicate_indices(self):
        """Test deduplication with parallel hashing."""
        from fast_axolotl import deduplicate_indices

        rows = ["a", "b", "a", "c", "b"]
        unique_indices, new_hashes = deduplicate_indices(rows, num_threads=2)

        assert unique_indices == [0, 1, 3]  # a, b, c (first occurrences)
        assert len(new_hashes) == 3

    def test_deduplicate_with_existing(self):
        """Test deduplication with existing hashes."""
        from fast_axolotl import deduplicate_indices

        # First batch
        rows1 = ["a", "b"]
        _, hashes1 = deduplicate_indices(rows1)

        # Second batch with existing hashes
        rows2 = ["b", "c", "a", "d"]
        unique_indices, _ = deduplicate_indices(rows2, existing_hashes=hashes1)

        # b and a already seen, so only c and d are unique
        assert unique_indices == [1, 3]


@pytest.mark.skipif(
    not pytest.importorskip("fast_axolotl").is_available(),
    reason="Rust extension not available",
)
class TestBatchPadding:
    """Tests for batch padding acceleration."""

    def test_pad_sequences_right(self):
        """Test right padding."""
        from fast_axolotl import pad_sequences

        sequences = [[1, 2, 3], [4, 5], [6, 7, 8, 9, 10]]
        padded = pad_sequences(sequences, pad_value=0, padding_side="right")

        assert all(len(seq) == 5 for seq in padded)
        assert padded[0] == [1, 2, 3, 0, 0]
        assert padded[1] == [4, 5, 0, 0, 0]
        assert padded[2] == [6, 7, 8, 9, 10]

    def test_pad_sequences_left(self):
        """Test left padding."""
        from fast_axolotl import pad_sequences

        sequences = [[1, 2, 3], [4, 5]]
        padded = pad_sequences(sequences, pad_value=0, padding_side="left")

        assert padded[0] == [1, 2, 3]
        assert padded[1] == [0, 4, 5]

    def test_pad_to_multiple_of(self):
        """Test padding to multiple of a value."""
        from fast_axolotl import pad_sequences

        sequences = [[1, 2, 3]]  # Length 3
        padded = pad_sequences(sequences, pad_value=0, pad_to_multiple_of=8)

        assert len(padded[0]) == 8  # Rounded up to 8

    def test_create_padding_mask(self):
        """Test padding mask creation."""
        from fast_axolotl import create_padding_mask

        mask = create_padding_mask(3, 8)
        assert mask == [0, 1, 2, 3, 4]  # 5 positions to pad

        mask_empty = create_padding_mask(8, 8)
        assert mask_empty == []


class TestShim:
    """Tests for the axolotl shim functionality."""

    def test_install_uninstall(self):
        """Test shim install/uninstall."""
        import fast_axolotl

        if fast_axolotl.is_available():
            fast_axolotl.uninstall()
            result = fast_axolotl.install()
            assert result is True
            result = fast_axolotl.install()
            assert result is False

    def test_shim_creates_modules(self):
        """Test that shim creates expected modules."""
        import sys
        import fast_axolotl

        if fast_axolotl.is_available():
            fast_axolotl.install()
            assert "axolotl.rust_ext.axolotl_ext" in sys.modules
            assert "axolotl.utils.data.rust_streaming" in sys.modules
            assert "axolotl.utils.data.rust_wrapper" in sys.modules

    def test_shim_does_not_hide_the_real_axolotl_package(self, tmp_path):
        """import fast_axolotl before axolotl must still load the installed axolotl."""
        import subprocess
        import sys
        import textwrap

        import fast_axolotl

        if not fast_axolotl.is_available():
            pytest.skip("Rust extension not available")

        # a stand-in for the installed axolotl package
        for rel, text in {
            "axolotl/__init__.py": "REAL = True\n",
            "axolotl/cli.py": "REAL_CLI = True\n",
            "axolotl/utils/__init__.py": "",
            "axolotl/utils/data/__init__.py": "REAL_DATA = True\n",
            "axolotl/utils/collators/__init__.py": "REAL_COLLATORS = True\n",
        }.items():
            path = tmp_path / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)

        script = textwrap.dedent(
            """
            import sys
            import fast_axolotl

            # nothing has been imported from axolotl yet, so nothing may be faked
            assert "axolotl" not in sys.modules, "placeholder axolotl module"
            assert "axolotl.utils" not in sys.modules, "placeholder axolotl.utils module"

            import axolotl
            import axolotl.cli
            import axolotl.utils.data
            import axolotl.utils.collators

            assert axolotl.REAL is True
            assert axolotl.cli.REAL_CLI is True
            assert axolotl.utils.data.REAL_DATA is True
            assert axolotl.utils.collators.REAL_COLLATORS is True

            # the real modules got the fast functions
            assert axolotl.utils.data.fast_deduplicate_indices is fast_axolotl.deduplicate_indices
            assert axolotl.utils.data.fast_parallel_hash_rows is fast_axolotl.parallel_hash_rows
            assert axolotl.utils.collators.fast_pad_sequences is fast_axolotl.pad_sequences

            # and the shimmed modules can still be imported
            from axolotl.utils.data.rust_streaming import streaming_dataset_reader
            from axolotl.utils.data.rust_wrapper import RustStreamingDataset
            assert streaming_dataset_reader is fast_axolotl.streaming_dataset_reader
            assert RustStreamingDataset is fast_axolotl.RustStreamingDataset
            """
        )
        import os

        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(tmp_path)] + [p for p in sys.path if p]
        )
        result = subprocess.run(
            [sys.executable, "-c", script], env=env, capture_output=True, text=True
        )
        assert result.returncode == 0, result.stderr

    def test_shim_patches_axolotl_that_is_already_imported(self, tmp_path):
        """Importing axolotl first must work too, and get the fast functions."""
        import os
        import subprocess
        import sys
        import textwrap

        import fast_axolotl

        if not fast_axolotl.is_available():
            pytest.skip("Rust extension not available")

        for rel, text in {
            "axolotl/__init__.py": "",
            "axolotl/utils/__init__.py": "",
            "axolotl/utils/data/__init__.py": "",
            "axolotl/utils/collators/__init__.py": "",
        }.items():
            path = tmp_path / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)

        script = textwrap.dedent(
            """
            import axolotl, axolotl.utils.data, axolotl.utils.collators
            before = (axolotl, axolotl.utils.data, axolotl.utils.collators)

            import fast_axolotl

            assert (axolotl, axolotl.utils.data, axolotl.utils.collators) == before
            assert hasattr(axolotl.utils.data, "fast_deduplicate_indices")
            assert hasattr(axolotl.utils.collators, "fast_create_padding_mask")
            """
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(tmp_path)] + [p for p in sys.path if p]
        )
        result = subprocess.run(
            [sys.executable, "-c", script], env=env, capture_output=True, text=True
        )
        assert result.returncode == 0, result.stderr

    def test_registered_modules_can_be_reached_with_from_import(self):
        """Without axolotl installed, from-imports of the shimmed modules work."""
        import subprocess
        import sys
        import textwrap

        import fast_axolotl

        if not fast_axolotl.is_available():
            pytest.skip("Rust extension not available")

        script = textwrap.dedent(
            """
            import importlib.util
            import sys

            import fast_axolotl

            if importlib.util.find_spec("axolotl") is not None:
                sys.exit(0)  # the real axolotl is installed, nothing to check

            from axolotl.utils.data.rust_streaming import streaming_dataset_reader
            from axolotl.rust_ext.axolotl_ext import (
                streaming_dataset_reader as ext_reader,
            )

            assert streaming_dataset_reader is fast_axolotl.streaming_dataset_reader
            assert callable(ext_reader)

            try:
                import axolotl.utils.data.rust_streaming
            except ModuleNotFoundError as exc:
                assert exc.name == "axolotl", exc.name
            else:
                raise AssertionError("plain dotted import should need the real axolotl")
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True
        )
        assert result.returncode == 0, result.stderr

    def test_all_exports(self):
        """Test that all expected functions are exported."""
        import fast_axolotl

        expected = [
            "is_available",
            "get_version",
            "install",
            "uninstall",
            "list_supported_formats",
            "detect_format",
            "streaming_dataset_reader",
            "to_iterable_dataset",
            "RustStreamingDataset",
            "pack_sequences",
            "concatenate_and_pack",
            "parallel_hash_rows",
            "deduplicate_indices",
            "pad_sequences",
            "create_padding_mask",
        ]

        for name in expected:
            assert hasattr(fast_axolotl, name), f"Missing export: {name}"


@pytest.mark.skipif(
    not pytest.importorskip("fast_axolotl").is_available(),
    reason="Rust extension not available",
)
class TestJsonReader:
    @pytest.mark.parametrize("format_name", ["json", "jsonl"])
    def test_missing_fields_keep_their_row(self, tmp_path, format_name):
        from fast_axolotl import streaming_dataset_reader

        rows = [
            {"id": 1},
            {"id": 2, "input": "second"},
            {},
            {"id": 4, "input": "fourth"},
            {"id": 5},
        ]
        path = tmp_path / f"data.{format_name}"
        data = (
            json.dumps(rows)
            if format_name == "json"
            else "\n".join(map(json.dumps, rows))
        )
        path.write_text(data, encoding="utf-8")

        assert list(streaming_dataset_reader(str(path), "auto", batch_size=4)) == [
            {"id": [1, 2, None, 4], "input": [None, "second", None, "fourth"]},
            {"id": [5]},
        ]

    def test_jsonl_warning_uses_physical_line_number(self, tmp_path):
        path = tmp_path / "data.jsonl"
        path.write_text('{"id": 1}\n\ninvalid\n{"input": 2}\n', encoding="utf-8")

        # Capture the Rust extension's stderr on all platforms.
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import json, sys; from fast_axolotl import streaming_dataset_reader; "
                "print(json.dumps(list(streaming_dataset_reader(sys.argv[1], 'jsonl'))))",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "First error: Line 3:" in result.stderr
        assert json.loads(result.stdout) == [{"id": [1, None], "input": [None, 2]}]

    @pytest.mark.parametrize("format_name", ["json", "jsonl"])
    def test_non_object_rows_match_in_json_and_jsonl(self, tmp_path, format_name):
        # Non-object rows are skipped with a warning in both readers, so the same
        # rows produce the same output whichever format the data is stored in.
        rows = [{"id": 1}, "hello", [1, 2], {"id": 4}]
        path = tmp_path / f"data.{format_name}"
        data = (
            json.dumps(rows)
            if format_name == "json"
            else "\n".join(map(json.dumps, rows))
        )
        path.write_text(data, encoding="utf-8")

        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import json, sys; from fast_axolotl import streaming_dataset_reader; "
                "print(json.dumps(list(streaming_dataset_reader("
                "sys.argv[1], 'auto', batch_size=10))))",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "Skipped 2 non-object rows" in result.stderr
        assert "expected a JSON object, got string" in result.stderr
        assert json.loads(result.stdout) == [{"id": [1, 4]}]


@pytest.mark.skipif(
    not pytest.importorskip("fast_axolotl").is_available(),
    reason="Rust extension not available",
)
class TestFormatDetection:
    """Tests for format detection functionality."""

    def test_list_supported_formats(self):
        """Test listing supported formats."""
        from fast_axolotl import list_supported_formats

        formats = list_supported_formats()
        assert isinstance(formats, list)
        assert len(formats) > 0

        # Check base formats
        assert "parquet" in formats
        assert "arrow" in formats
        assert "feather" in formats
        assert "csv" in formats
        assert "json" in formats
        assert "jsonl" in formats
        assert "text" in formats

        # Check compressed formats
        assert "parquet.zst" in formats
        assert "json.gz" in formats
        assert "jsonl.zst" in formats

        # Check directory format
        assert "hf_dataset" in formats

    def test_detect_format_parquet(self):
        """Test format detection for parquet files."""
        from fast_axolotl import detect_format

        base, compression = detect_format("/path/to/data.parquet")
        assert base == "parquet"
        assert compression is None

    def test_detect_format_compressed_zstd(self):
        """Test format detection for ZSTD compressed files."""
        from fast_axolotl import detect_format

        base, compression = detect_format("/path/to/data.jsonl.zst")
        assert base == "jsonl"
        assert compression == "zstd"

        base, compression = detect_format("/path/to/data.parquet.zst")
        assert base == "parquet"
        assert compression == "zstd"

    def test_detect_format_compressed_gzip(self):
        """Test format detection for Gzip compressed files."""
        from fast_axolotl import detect_format

        base, compression = detect_format("/path/to/data.json.gz")
        assert base == "json"
        assert compression == "gzip"

        base, compression = detect_format("/path/to/data.csv.gz")
        assert base == "csv"
        assert compression == "gzip"

    def test_detect_format_arrow(self):
        """Test format detection for arrow/feather files."""
        from fast_axolotl import detect_format

        base, compression = detect_format("/path/to/data.arrow")
        assert base == "arrow"
        assert compression is None

        base, compression = detect_format("/path/to/data.feather")
        assert base == "feather"
        assert compression is None

    def test_detect_format_text(self):
        """Test format detection for text files."""
        from fast_axolotl import detect_format

        base, compression = detect_format("/path/to/data.txt")
        assert base == "text"
        assert compression is None

        base, compression = detect_format("/path/to/data.txt.gz")
        assert base == "text"
        assert compression == "gzip"


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_detect_format_no_extension(self):
        """Test format detection for files without extension."""
        from fast_axolotl import detect_format

        # File without recognized extension - returns "json" as fallback
        base, compression = detect_format("/path/to/Makefile")
        assert base == "json"
        assert compression is None

    def test_pad_sequences_empty(self):
        """Test pad_sequences with empty input."""
        from fast_axolotl import pad_sequences

        result = pad_sequences([])
        assert result == []

    def test_pad_sequences_invalid_padding_side(self):
        """Test pad_sequences with invalid padding_side raises error."""
        from fast_axolotl import pad_sequences
        import pytest

        with pytest.raises(ValueError, match="padding_side must be 'right' or 'left'"):
            pad_sequences([[1, 2, 3]], padding_side="invalid")

    def test_pad_sequences_zero_target_length(self):
        """Test pad_sequences with target_length=None uses max sequence length."""
        from fast_axolotl import pad_sequences

        result = pad_sequences([[1, 2, 3], [1, 2]], target_length=None)
        assert result == [[1, 2, 3], [1, 2, 0]]

    def test_pack_sequences_empty(self):
        """Test pack_sequences with empty input."""
        from fast_axolotl import pack_sequences

        result = pack_sequences([], max_length=10, pad_token_id=0, eos_token_id=2)
        assert result == {"input_ids": [], "labels": [], "attention_mask": []}

    def test_streaming_reader_empty_path(self):
        """Test streaming_dataset_reader with empty path raises error."""
        from fast_axolotl import streaming_dataset_reader
        import pytest

        with pytest.raises(ValueError):
            list(streaming_dataset_reader("", "parquet"))

    def test_parallel_hash_rows_empty(self):
        """Test parallel_hash_rows with empty input."""
        from fast_axolotl import parallel_hash_rows

        result = parallel_hash_rows([])
        assert result == []


class TestErrorPaths:
    """Tests for error handling paths."""

    def test_detect_format_compressed_no_base_extension(self):
        """Test format detection for files without recognized extension."""
        from fast_axolotl import detect_format

        # File without recognized extension falls back to "json"
        base, compression = detect_format("/path/to/datazst")
        assert base == "json"
        assert compression is None

    def test_pad_sequences_to_multiple_of_zero(self):
        """Test pad_sequences with pad_to_multiple_of=0 is a no-op."""
        from fast_axolotl import pad_sequences

        result = pad_sequences([[1, 2, 3]], pad_to_multiple_of=0)
        assert result == [[1, 2, 3]]

    def test_pack_sequences_max_length_zero(self):
        """Test pack_sequences with larger sequences."""
        from fast_axolotl import pack_sequences

        # Using reasonable max_length that fits sequences
        result = pack_sequences(
            [[1, 2, 3], [4, 5, 6, 7]], max_length=10, pad_token_id=0, eos_token_id=2
        )
        # Should pack sequences efficiently
        assert len(result["input_ids"]) > 0
        assert 2 in result["input_ids"][0]  # Contains EOS token

    def test_concatenate_and_pack_empty(self):
        """Test concatenate_and_pack with empty input."""
        from fast_axolotl import concatenate_and_pack

        result = concatenate_and_pack(
            [], [], [], max_length=10, pad_token_id=0, label_pad_id=-100
        )
        assert result == {"input_ids": [], "labels": [], "attention_mask": []}

    def test_create_padding_mask_zero_length(self):
        """Test create_padding_mask when current >= target."""
        from fast_axolotl import create_padding_mask

        result = create_padding_mask(10, 5)
        assert result == []  # No padding needed

    def test_parallel_hash_rows_single_thread(self):
        """Test parallel_hash_rows with single row."""
        from fast_axolotl import parallel_hash_rows

        result = parallel_hash_rows(["single row"])
        assert len(result) == 1
        assert len(result[0]) == 64  # SHA256 hex

    def test_deduplicate_indices_empty(self):
        """Test deduplicate_indices with empty input."""
        from fast_axolotl import deduplicate_indices

        indices, hashes = deduplicate_indices([])
        assert indices == []
        assert hashes == []

    def test_deduplicate_indices_with_existing(self):
        """Test deduplicate_indices with pre-existing hashes."""
        from fast_axolotl import deduplicate_indices

        # "a" at index 0 is NOT in existing_hashes, so it's kept
        # "b" at index 1 is NOT in existing_hashes, so it's kept
        # "a" at index 2 IS a duplicate of index 0, so it's skipped
        indices, hashes = deduplicate_indices(["a", "b", "a"], existing_hashes=["a"])
        assert (
            indices == [0, 1]
        )  # "a" at 0 is new (not same hash object), "b" at 1 is new, "a" at 2 is duplicate
        assert len(hashes) == 2


class TestDelimitedAndTextReaders:
    """TSV files split on tabs and .txt files give one row per line (#8)."""

    @staticmethod
    def _rows(path, dataset_type):
        from fast_axolotl import streaming_dataset_reader

        columns = {}
        for batch in streaming_dataset_reader(str(path), dataset_type, batch_size=2):
            for name, values in batch.items():
                columns.setdefault(name, []).extend(values)
        return columns

    def test_detect_format_tsv(self):
        from fast_axolotl import detect_format, list_supported_formats

        assert detect_format("/path/to/data.tsv") == ("tsv", None)
        assert detect_format("/path/to/data.tsv.gz") == ("tsv", "gzip")
        assert "tsv" in list_supported_formats()

    @pytest.mark.parametrize("dataset_type", ["auto", "tsv"])
    def test_tsv_is_split_on_tabs(self, tmp_path, dataset_type):
        path = tmp_path / "data.tsv"
        path.write_text("instruction\toutput\nsay hi, please\thi\nadd 1\t2\nnote\t\n")

        columns = self._rows(path, dataset_type)

        assert columns == {
            "instruction": ["say hi, please", "add 1", "note"],
            "output": ["hi", "2", None],
        }

    @pytest.mark.parametrize("extension,delimiter", [("csv", ","), ("tsv", "\t")])
    def test_column_types_per_batch(self, tmp_path, extension, delimiter):
        import pyarrow as pa

        from fast_axolotl import streaming_dataset_reader

        path = tmp_path / f"data.{extension}"
        path.write_text(
            "id,score,count,flag,mixed,empty\n"
            "007,1,,TRUE,False,\n"
            "42,1.5,2,,1,\n"
            "abc,,3,false,,\n"
            "8,2,4,true,5,\n".replace(",", delimiter)
        )
        first, last = streaming_dataset_reader(str(path), "auto", batch_size=3)

        assert first["id"] == ["007", "42", "abc"]
        assert first["score"] == [1.0, 1.5, None]
        assert type(first["score"][0]) is float
        assert first["count"] == [None, 2, 3]
        assert type(first["count"][1]) is int
        assert first["flag"][1] is None
        assert first["flag"][0] is True and first["flag"][2] is False
        assert first["mixed"] == ["False", "1", None]
        assert first["empty"] == [None, None, None]
        assert pa.Table.from_pydict(first).to_pydict() == first

        # The final partial batch infers its own types.
        assert last["id"] == [8]
        assert last["score"] == [2]
        assert type(last["score"][0]) is int

    def test_repeated_headers_share_one_type(self, tmp_path):
        path = tmp_path / "data.csv"
        path.write_text("id,id\n007,42\nabc,5\n")

        assert self._rows(path, "auto") == {"id": ["007", "42", "abc", "5"]}

    def test_csv_still_split_on_commas(self, tmp_path):
        path = tmp_path / "data.csv"
        path.write_text("a,b\n1,x\n")

        assert self._rows(path, "auto") == {"a": [1], "b": ["x"]}

    @pytest.mark.parametrize("dataset_type", ["auto", "text"])
    def test_text_gives_one_row_per_line(self, tmp_path, dataset_type):
        path = tmp_path / "corpus.txt"
        path.write_text('first line\n{"not": "a record"}\n\nlast line\r\n')

        columns = self._rows(path, dataset_type)

        assert columns == {
            "text": ["first line", '{"not": "a record"}', "", "last line"],
        }

    def test_gzipped_text(self, tmp_path):
        import gzip

        path = tmp_path / "corpus.txt.gz"
        with gzip.open(path, "wt") as handle:
            handle.write("one\ntwo\n")

        assert self._rows(path, "auto") == {"text": ["one", "two"]}


class TestArrowIpcReaders:
    """Arrow IPC data in both the file and the stream format (#28)."""

    @staticmethod
    def _table(rows):
        import pyarrow as pa

        return pa.table(
            {"id": list(range(rows)), "text": [f"row {i}" for i in range(rows)]}
        )

    @staticmethod
    def _read(path, dataset_type, batch_size):
        from fast_axolotl import streaming_dataset_reader

        return list(
            streaming_dataset_reader(str(path), dataset_type, batch_size=batch_size)
        )

    @pytest.mark.parametrize(
        ("dataset_type", "compression"),
        [
            ("arrow", None),
            ("feather", "lz4"),
            ("feather", "zstd"),
            ("hf_dataset", None),
        ],
    )
    def test_batch_size_does_not_limit_input_batches(
        self, tmp_path, dataset_type, compression
    ):
        # Five input batches exceed the requested two rows per output batch (#14).
        table = self._table(50)
        path = tmp_path / f"data.{dataset_type}"
        if dataset_type == "hf_dataset":
            from datasets import Dataset

            Dataset(table).save_to_disk(str(path), num_shards=5)
        elif dataset_type == "feather":
            from pyarrow import feather

            feather.write_feather(table, path, compression=compression, chunksize=10)
        else:
            import pyarrow as pa

            with (
                pa.OSFile(str(path), "wb") as sink,
                pa.ipc.new_file(sink, table.schema) as writer,
            ):
                writer.write_table(table, max_chunksize=10)

        batches = self._read(path, dataset_type, 2)

        assert [len(batch["id"]) for batch in batches] == [2] * 25
        assert [i for batch in batches for i in batch["id"]] == list(range(50))

    def test_hf_save_to_disk_directory(self, tmp_path):
        from datasets import Dataset

        path = tmp_path / "dataset"
        Dataset.from_dict(
            {"id": list(range(250)), "text": [f"row {i}" for i in range(250)]}
        ).save_to_disk(str(path))

        batches = self._read(path, "hf_dataset", 100)

        assert [len(batch["id"]) for batch in batches] == [100, 100, 50]
        assert [i for batch in batches for i in batch["id"]] == list(range(250))
        assert batches[-1]["text"][-1] == "row 249"

    def test_hf_attention_mask(self, tmp_path):
        from datasets import Dataset

        ds = Dataset.from_dict({"input_ids": [[10, 42]], "attention_mask": [[1, 0]]})
        ds.save_to_disk(str(tmp_path))

        (batch,) = self._read(tmp_path, "hf_dataset", 100)
        assert batch["input_ids"] == [[10, 42]]
        assert batch["attention_mask"] == [[1, 0]]
        assert all(type(value) is int for value in batch["attention_mask"][0])

    @pytest.mark.parametrize(
        "dtype, low, high",
        [
            ("int8", -128, 127),
            ("int16", -32768, 32767),
            ("uint8", 0, 255),
            ("uint16", 0, 65535),
        ],
    )
    def test_small_integer_columns(self, tmp_path, dtype, low, high):
        import pyarrow as pa

        values = [low, None, high]
        table = pa.table({"value": pa.array(values, type=dtype)})
        path = tmp_path / "small.arrow"
        with pa.ipc.new_file(str(path), table.schema) as writer:
            writer.write_table(table)

        (batch,) = self._read(path, "arrow", 100)
        assert batch["value"] == values

    def test_arrow_list_columns(self, tmp_path):
        import pyarrow as pa

        table = pa.table(
            {
                "input_ids": pa.array(
                    [[1, 2], None, [], [3, None]], type=pa.large_list(pa.int64())
                ),
                "embedding": pa.array(
                    [[0, 0.5, 1, -1], None, [1, 2, 3, 4], [0, None, 2, 3]],
                    type=pa.list_(pa.float32(), 4),
                ),
            }
        )
        path = tmp_path / "lists.arrow"
        with pa.ipc.new_file(str(path), table.schema) as writer:
            writer.write_table(table)

        (batch,) = self._read(path, "arrow", 100)
        assert batch == table.to_pydict()

    def test_hf_directory_with_several_shards(self, tmp_path):
        from datasets import Dataset

        path = tmp_path / "dataset"
        Dataset.from_dict({"id": list(range(250))}).save_to_disk(
            str(path), num_shards=3
        )

        batches = self._read(path, "hf_dataset", 100)

        assert [len(batch["id"]) for batch in batches] == [100, 100, 50]
        assert [i for batch in batches for i in batch["id"]] == list(range(250))

    @pytest.mark.parametrize("ipc_format", ["file", "stream"])
    def test_arrow_file_and_stream_format(self, tmp_path, ipc_format):
        import pyarrow as pa

        table = self._table(250)
        path = tmp_path / "data.arrow"
        new_writer = pa.ipc.new_file if ipc_format == "file" else pa.ipc.new_stream
        with (
            pa.OSFile(str(path), "wb") as sink,
            new_writer(sink, table.schema) as writer,
        ):
            # Write record batches of 30 rows so rows must be regrouped.
            for batch in table.to_batches(max_chunksize=30):
                writer.write_batch(batch)

        batches = self._read(path, "auto", 100)

        assert [len(batch["id"]) for batch in batches] == [100, 100, 50]
        assert [i for batch in batches for i in batch["id"]] == list(range(250))


@pytest.mark.skipif(
    not pytest.importorskip("fast_axolotl").is_available(),
    reason="Rust extension not available",
)
class TestHuggingFaceDatasetReader:
    @staticmethod
    def _ids(path, dataset_type="auto"):
        from fast_axolotl import streaming_dataset_reader

        batches = streaming_dataset_reader(str(path), dataset_type)
        return [value for batch in batches for value in batch["id"]]

    @staticmethod
    def _write_arrow_file(path, value):
        import pyarrow as pa

        table = pa.table({"id": [value]})
        with pa.ipc.new_file(str(path), table.schema) as writer:
            writer.write_table(table)

    def test_saved_dataset_ignores_cached_rows(self, tmp_path):
        from shutil import copyfile

        from datasets import Dataset

        Dataset.from_dict({"id": [1, 2, 3]}).save_to_disk(str(tmp_path))
        copyfile(next(tmp_path.glob("data-*.arrow")), tmp_path / "cache-abc.arrow")

        assert self._ids(tmp_path) == [1, 2, 3]

    def test_reads_only_listed_files_in_state_order(self, tmp_path):
        self._write_arrow_file(tmp_path / "first.arrow", 1)
        self._write_arrow_file(tmp_path / "second.arrow", 2)
        self._write_arrow_file(tmp_path / "data-00000-of-00001.arrow", 3)
        state = {
            "_data_files": [{"filename": "second.arrow"}, {"filename": "first.arrow"}]
        }
        (tmp_path / "state.json").write_text(json.dumps(state))

        assert self._ids(tmp_path, "hf_dataset") == [2, 1]

    def test_invalid_state_does_not_fall_back_to_scanning(self, tmp_path):
        self._write_arrow_file(tmp_path / "data-00000-of-00001.arrow", 1)
        (tmp_path / "state.json").write_text("{}")

        with pytest.raises(RuntimeError, match="_data_files"):
            self._ids(tmp_path, "hf_dataset")

    def test_shard_paths_must_stay_in_the_dataset(self, tmp_path):
        self._write_arrow_file(tmp_path / "other.arrow", 1)
        dataset = tmp_path / "dataset"
        dataset.mkdir()
        state = {"_data_files": [{"filename": "../other.arrow"}]}
        (dataset / "state.json").write_text(json.dumps(state))

        with pytest.raises(ValueError, match="shard path"):
            self._ids(dataset, "hf_dataset")

    def test_without_state_only_reads_top_level_shards(self, tmp_path):
        (tmp_path / "dataset_info.json").write_text("{}")
        self._write_arrow_file(tmp_path / "data-00001-of-00002.arrow", 2)
        self._write_arrow_file(tmp_path / "data-00000-of-00002.arrow", 1)
        self._write_arrow_file(tmp_path / "cache-abc.arrow", 3)
        (tmp_path / "train").mkdir()
        self._write_arrow_file(tmp_path / "train" / "data-00000-of-00001.arrow", 4)
        (tmp_path / "list-of-files.txt").write_text("not Arrow")

        assert self._ids(tmp_path) == [1, 2]

    @pytest.mark.parametrize("dataset_type", ["auto", "hf_dataset"])
    def test_dataset_dict_requires_a_split(self, tmp_path, dataset_type):
        (tmp_path / "dataset_dict.json").write_text('{"splits": ["train"]}')
        (tmp_path / "train").mkdir()
        self._write_arrow_file(tmp_path / "train" / "data-00000-of-00001.arrow", 1)

        with pytest.raises(ValueError, match="DatasetDict.*split subdirectory"):
            self._ids(tmp_path, dataset_type)


class TestStreamingRoundTrip:
    """Write real files, then read them back through streaming_dataset_reader (#7)."""

    ROWS = 250
    BATCH_SIZE = 100

    @staticmethod
    def _dataset():
        from datasets import Dataset

        n = TestStreamingRoundTrip.ROWS
        return Dataset.from_dict(
            {
                "id": list(range(n)),
                "text": [f"row {i}" for i in range(n)],
                "score": [i / 4 for i in range(n)],
            }
        )

    @classmethod
    def _read(cls, path, dataset_type="auto"):
        from fast_axolotl import streaming_dataset_reader

        return list(
            streaming_dataset_reader(str(path), dataset_type, batch_size=cls.BATCH_SIZE)
        )

    @classmethod
    def _check(cls, batches, *, typed=True):
        n = cls.ROWS
        assert [len(batch["id"]) for batch in batches] == [100, 100, 50]
        for batch in batches:
            assert set(batch) == {"id", "text", "score"}
        flat = {
            name: [value for batch in batches for value in batch[name]]
            for name in ("id", "text", "score")
        }
        assert flat["text"] == [f"row {i}" for i in range(n)]
        if typed:
            assert flat["id"] == list(range(n))
            assert flat["score"] == [i / 4 for i in range(n)]
        else:
            # CSV carries no types: the reader infers them per batch
            assert [int(v) for v in flat["id"]] == list(range(n))
            assert [float(v) for v in flat["score"]] == [i / 4 for i in range(n)]

    def test_parquet(self, tmp_path):
        path = tmp_path / "data.parquet"
        self._dataset().to_parquet(str(path))

        self._check(self._read(path))
        self._check(self._read(path, "parquet"))

    def test_jsonl(self, tmp_path):
        path = tmp_path / "data.jsonl"
        self._dataset().to_json(str(path), lines=True)

        self._check(self._read(path))
        self._check(self._read(path, "jsonl"))

    def test_json_array(self, tmp_path):
        path = tmp_path / "data.json"
        self._dataset().to_json(str(path), lines=False)

        self._check(self._read(path))

    def test_csv(self, tmp_path):
        path = tmp_path / "data.csv"
        self._dataset().to_csv(str(path), index=False)

        self._check(self._read(path), typed=False)

    def test_gzipped_jsonl(self, tmp_path):
        import gzip

        plain = tmp_path / "plain.jsonl"
        self._dataset().to_json(str(plain), lines=True)
        path = tmp_path / "data.jsonl.gz"
        with gzip.open(path, "wb") as out:
            out.write(plain.read_bytes())

        self._check(self._read(path))

    def test_huggingface_dataset_directory(self, tmp_path):
        path = tmp_path / "saved"
        self._dataset().save_to_disk(str(path))

        self._check(self._read(path))
        self._check(self._read(path, "hf_dataset"))

    def test_a_batch_size_larger_than_the_file_gives_one_batch(self, tmp_path):
        from fast_axolotl import streaming_dataset_reader

        path = tmp_path / "data.parquet"
        self._dataset().to_parquet(str(path))

        batches = list(streaming_dataset_reader(str(path), "parquet", batch_size=1000))

        assert [len(batch["id"]) for batch in batches] == [self.ROWS]

    def test_rust_streaming_dataset_yields_the_same_batches(self, tmp_path):
        from fast_axolotl import RustStreamingDataset

        path = tmp_path / "data.parquet"
        self._dataset().to_parquet(str(path))

        dataset = RustStreamingDataset(str(path), "parquet", batch_size=self.BATCH_SIZE)

        self._check(list(dataset))

    @pytest.mark.parametrize("dataset_type", ["parquet", "jsonl"])
    def test_to_iterable_dataset(self, tmp_path, dataset_type):
        from datasets import IterableDataset, load_dataset

        from fast_axolotl import to_iterable_dataset

        path = tmp_path / f"data.{dataset_type}"
        if dataset_type == "parquet":
            self._dataset().to_parquet(str(path))
        else:
            self._dataset().to_json(str(path), lines=True)

        expected = list(
            load_dataset(
                "json" if dataset_type == "jsonl" else "parquet",
                data_files=str(path),
                split="train",
                streaming=True,
            )
        )
        dataset = to_iterable_dataset(str(path), dataset_type, self.BATCH_SIZE)
        assert isinstance(dataset, IterableDataset)
        assert len(expected) == self.ROWS
        assert list(dataset) == expected
        mapped = dataset.map(lambda row: {"double": row["id"] * 2})
        assert [row["double"] for row in mapped.take(3)] == [0, 2, 4]
        shuffled = dataset.shuffle(seed=42, buffer_size=10)
        assert sorted(shuffled, key=lambda row: row["id"]) == expected

    def test_with_format_returns_formatted_rows_and_preserves_batches(self, tmp_path):
        import numpy as np
        from datasets import IterableDataset

        from fast_axolotl import RustStreamingDataset

        path = tmp_path / "data.parquet"
        self._dataset().to_parquet(str(path))
        batches = RustStreamingDataset(str(path), "parquet", self.BATCH_SIZE)
        rows = batches.with_format("numpy")
        assert isinstance(rows, IterableDataset)
        value = next(iter(rows))["id"]
        assert isinstance(value, (np.ndarray, np.integer))
        assert value.item() == 0
        self._check(list(batches))

    def test_iterable_dataset_reopens_input_after_pickling(self, tmp_path):
        import pickle

        from fast_axolotl.streaming import to_iterable_dataset

        path = tmp_path / "data.jsonl"
        rows = pickle.loads(pickle.dumps(to_iterable_dataset(str(path), "jsonl")))
        path.write_text("")
        assert list(rows) == []
        path.write_text('{"tokens": [1, 2]}\n{"tokens": null}\n')
        assert list(rows) == [{"tokens": [1, 2]}, {"tokens": None}]

    def test_iterable_dataset_does_not_silently_drop_empty_objects(self, tmp_path):
        from fast_axolotl import to_iterable_dataset

        path = tmp_path / "data.jsonl"
        rows = to_iterable_dataset(str(path), "jsonl", batch_size=2)
        path.write_text("{}\n")
        with pytest.raises(ValueError, match="no columns"):
            list(rows)

        path.write_text('{}\n{"id": 1}\n')
        assert list(rows) == [{"id": None}, {"id": 1}]

        path.write_text('{}\n{"id": 1}\n{}\n{}\n')
        with pytest.raises(ValueError, match="no columns"):
            list(rows)
