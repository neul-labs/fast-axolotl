# Auto-Shimming

`fast-axolotl` transparently replaces a handful of Axolotl modules and
functions with their Rust-backed equivalents. This page documents exactly
what the shim touches and how to control it.

## How it works

On `import fast_axolotl`, if the Rust extension loaded successfully,
`install()` is called automatically. The shim:

1. Registers three leaf modules in `sys.modules` (`axolotl.rust_ext.axolotl_ext`,
   `axolotl.utils.data.rust_streaming` and `axolotl.utils.data.rust_wrapper`)
   and binds the Rust functions onto them.
2. Installs an import hook that adds the `fast_*` functions to
   `axolotl.utils.data` and `axolotl.utils.collators` right after the real
   axolotl loads them (or at once, if they are already loaded).

The shim never creates `axolotl`, `axolotl.utils` or `axolotl.rust_ext` itself,
so it cannot hide an installed axolotl. Existing Axolotl code that calls
`from axolotl.utils.data import fast_parallel_hash_rows` keeps working without
changes.

## What gets shimmed

Registered by the shim (created in `sys.modules`):

| Module | Symbol(s) installed | Backed by |
|---|---|---|
| `axolotl.rust_ext.axolotl_ext` | the Rust extension itself | `_rust_ext` |
| `axolotl.utils.data.rust_streaming` | `streaming_dataset_reader`, `RUST_EXTENSION_AVAILABLE` | the streaming reader |
| `axolotl.utils.data.rust_wrapper` | `RustStreamingDataset`, `create_rust_streaming_dataset` and other wrapper helpers | streaming helpers |

Patched when the real axolotl loads them (the shim adds attributes, it does
not create the modules):

| Module | Symbol(s) added | Backed by |
|---|---|---|
| `axolotl.utils.data` | `fast_parallel_hash_rows`, `fast_deduplicate_indices` | `parallel_hash_rows`, `deduplicate_indices` |
| `axolotl.utils.collators` | `fast_pad_sequences`, `fast_create_padding_mask` | `pad_sequences`, `create_padding_mask` |

Without axolotl installed, the registered modules can be reached with
`from ... import`, but a plain dotted `import axolotl.utils.data.rust_streaming`
needs the real axolotl, because Python imports the parent packages first.

## Controlling the shim

```python
import fast_axolotl

fast_axolotl.is_available()  # True if the Rust extension loaded
fast_axolotl.install()  # idempotent: returns True if it installed, False otherwise
fast_axolotl.uninstall()  # removes the registered modules and the import hook
```

Auto-install happens at the very bottom of `__init__.py`:

```python
# from src/fast_axolotl/__init__.py
if RUST_AVAILABLE:
    install()
```

If you need a clean `axolotl` namespace (for example to compare against the
unaccelerated baseline) call `uninstall()` before importing `axolotl` for
the first time.

## Import order

The order does not matter. If `fast_axolotl` is imported first, the import
hook adds the `fast_*` functions when axolotl loads `axolotl.utils.data` and
`axolotl.utils.collators`. If `axolotl` is imported first, they are added to the
already loaded modules.

```python
import fast_axolotl  # either order works
import axolotl
```

The shim never replaces a real axolotl module.

## Checking that the shim is active

```python
import sys
import fast_axolotl

assert fast_axolotl.is_available()
mod = sys.modules.get("axolotl.utils.data.rust_streaming")
assert getattr(mod, "__fast_axolotl_shimmed__", False)
```

## When the Rust extension is missing

If `_rust_ext` did not load (build failure, unsupported platform, etc.):

- `fast_axolotl.is_available()` returns `False`
- `install()` does nothing and returns `False`
- The direct Python API functions raise `ImportError` when called

In this state your code falls back to whatever Axolotl ships natively. The
package itself still imports cleanly.

## See also

- [Installation troubleshooting](../getting-started/installation.md#troubleshooting)
- [Core API](../api-reference/core.md)
