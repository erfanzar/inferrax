# surgecore (Rust-only subset)

`src/engine` and `src/kv` are unmodified from [EasyDeL](https://github.com/erfanzar/EasyDeL/tree/bd9785dd4bee2aa4e6400714b999eca3275d70d8/libs/surgecore/src), commit `bd9785dd4bee2aa4e6400714b999eca3275d70d8`. Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi). Apache-2.0; see [LICENSE](../../LICENSE).

This package supplies its own minimal manifest and Rust library root instead of the upstream Python `cdylib`. It omits the Python bindings and payload preparation. Keep the upstream module trees intact when refreshing the snapshot, and run their tests as well as eMLX's.

The two `tests/data/engine_goldens*.npz` scheduler replay fixtures are from the same revision. From the repository root, run `cargo test --release --locked -p surgecore` for the upstream suite and the integration tests in `tests/`, then `cargo test --release --locked --test scheduler` for the adapter. Keep eMLX-specific request and decoder behavior in the adapter, not in this snapshot.

## Mutation testing

Run [cargo-mutants](https://github.com/sourcefrog/cargo-mutants) manually on this CPU-only crate. It has its own manifest, so start from the repository root and change directories before invoking the tool. Installing version 27.1.0 needs Rust 1.88 or newer and does not change the project's minimum Rust version.

```sh
cargo install --locked cargo-mutants --version 27.1.0
cd vendor/surgecore
cargo mutants --list
cargo mutants --re 'EngineCore::validate|check_offsets|Output.*::validate'
```

The focused run checks request and runner output validation. In 27.1.0, the filter also includes unrelated struct-field deletions. For example, removing the explicit `handle` from `Request { rank, handle, ..probe }` inherits the same handle from `probe`, since the request table has not changed between `next_handle` and `insert`.

For a full run, use `cargo mutants --jobs 2`. This builds and tests each mutation separately and can take much longer than the normal suite. Inspect `mutants.out/missed.txt` and the matching diffs before adding tests. Keep timeouts and build failures separate from missed mutations. Put new regression cases in `tests/` so the vendored sources stay intact.
