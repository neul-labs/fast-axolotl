"""Property tests for the Rust packing and padding functions."""

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from fast_axolotl import (
    concatenate_and_pack,
    create_padding_mask,
    is_available,
    pack_sequences,
    pad_sequences,
)

pytestmark = pytest.mark.skipif(
    not is_available(), reason="Rust extension not available"
)

# Include the pad and EOS IDs as data so that only the mask identifies padding.
sequences = st.lists(st.lists(st.integers(0, 100), max_size=32), max_size=8)
widths = st.integers(1, 32)


def packed_rows(result, width):
    for ids, labels, mask in zip(
        result["input_ids"], result["labels"], result["attention_mask"], strict=True
    ):
        assert len(ids) == len(labels) == len(mask) == width
        yield from zip(ids, labels, mask, strict=True)


@settings(max_examples=250)
@given(sequences, widths)
@example([[3, 4, 5, 6], [7]], 3)
def test_pack_sequences(rows, width):
    result = pack_sequences(rows, max_length=width, pad_token_id=0, eos_token_id=2)
    assert sum(map(sum, result["attention_mask"])) == sum(len(row) + 1 for row in rows)
    tokens = []
    for token, label, mask in packed_rows(result, width):
        if mask:
            assert mask == 1
            assert label == token
            tokens.append(token)
        else:
            assert (token, label) == (0, -100)
    # Long sequences span rows, with one EOS per input, including empty inputs.
    assert tokens == [token for row in rows for token in [*row, 2]]


@settings(max_examples=250)
@given(sequences, widths)
@example([[1, 2, 3]], 2)
def test_concatenate_and_pack(rows, width):
    labels = [[token + 1 for token in row] for row in rows]
    masks = [[token % 2 for token in row] for row in rows]
    result = concatenate_and_pack(rows, labels, masks, max_length=width, pad_token_id=0)
    # Input masks can contain zeros. Only generated padding has label -100.
    actual = []
    for token, label, mask in packed_rows(result, width):
        if label == -100:
            assert (token, mask) == (0, 0)
        else:
            actual.append((token, label, mask))
    assert actual == [(t, t + 1, t % 2) for row in rows for t in row]


@settings(max_examples=250)
@given(
    sequences,
    st.none() | st.integers(0, 40),
    st.sampled_from(["left", "right"]),
    st.none() | st.integers(1, 8),
)
def test_pad_sequences(rows, target, side, multiple):
    result = pad_sequences(
        rows, target, pad_value=-1, padding_side=side, pad_to_multiple_of=multiple
    )
    width = target if target is not None else max(map(len, rows), default=0)
    if multiple:
        width += -width % multiple
    for row, padded in zip(rows, result, strict=True):
        kept = row[:width]
        padding = [-1] * (width - len(kept))
        assert padded == (padding + kept if side == "left" else kept + padding)


@settings(max_examples=250)
@given(st.integers(0, 128), st.integers(0, 128))
def test_create_padding_mask(current, target):
    # This API returns position IDs for the missing positions.
    assert create_padding_mask(current, target) == list(range(target - current))


def test_pack_sequences_exact_fit():
    # EOS fills the first row, so the next sequence starts without a leading pad.
    result = pack_sequences([[3, 4], [5]], max_length=3, pad_token_id=0, eos_token_id=2)
    assert result["input_ids"] == [[3, 4, 2], [5, 2, 0]]
    assert result["attention_mask"] == [[1, 1, 1], [1, 1, 0]]


def test_pack_sequences_keeps_short_sequences_together():
    result = pack_sequences(
        [[1], [3], [4, 5]], max_length=8, pad_token_id=0, eos_token_id=2
    )
    assert result["input_ids"] == [[1, 2, 0, 3, 2, 0, 0, 0], [4, 5, 2, 0, 0, 0, 0, 0]]


def test_zero_width():
    with pytest.raises(ValueError, match="max_length"):
        pack_sequences([[1]], max_length=0, pad_token_id=0, eos_token_id=2)
    with pytest.raises(ValueError, match="max_length"):
        concatenate_and_pack([[1]], [[1]], [[1]], max_length=0, pad_token_id=0)


@pytest.mark.parametrize("labels", [[], [[1, 2]]])
def test_misaligned_rows(labels):
    with pytest.raises(ValueError, match="labels"):
        concatenate_and_pack([[1]], labels, [[1]], max_length=2, pad_token_id=0)
