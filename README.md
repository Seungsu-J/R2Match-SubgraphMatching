# ER

ER counts vertex-labeled subgraph matches on NVIDIA GPUs. It filters candidate vertices on the GPU and searches with a BFS frontier followed by a DFS suffix. It merges equivalent partial matches and counts eligible query leaves without enumerating them.

ER takes simple undirected graphs with integer vertex labels. Queries must be connected and have 1–16 vertices. `Result` is the unsigned 64-bit count of injective, label-preserving mappings that preserve query edges. Extra edges in the data graph are allowed. Symmetric mappings are included.

## Build

Use Linux, CMake 3.22 or later, CUDA Toolkit 12.4, and a C++17 host compiler supported by the toolkit.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

The default CUDA architecture is `75` (Turing). Set `-DCMAKE_CUDA_ARCHITECTURES` to your GPU's architecture when configuring, for example `86` for an RTX A6000. Configure with `-DWIDE_CANDIDATE=ON` when a query vertex can have more than 32,767 candidates after filtering.

## Run

```sh
./build/ER -d data.graph -q query.in
```

Pass a directory to `-q` to run its `*.in` queries against the same loaded data graph. `--check-filter` compares the GPU candidate sets with the CPU reference. `--no-bench` prints detailed search diagnostics. The default `ALGO_MS total` covers query preparation and search. Graph loading, indexing, and CUDA setup have separate timings.

### Input format and example

Both files begin with `t <vertices> <edges>`, followed by all `v <id> <label> <degree>` records and then one `e <source> <destination>` record per undirected edge. Use consecutive vertex IDs starting at zero.

The following example counts the six ways to map an edge into a triangle with one shared vertex label.

```sh
cat > data.graph <<'EOF'
t 3 3
v 0 1 2
v 1 1 2
v 2 1 2
e 0 1
e 0 2
e 1 2
EOF

cat > query.in <<'EOF'
t 2 1
v 0 1 1
v 1 1 1
e 0 1
EOF

./build/ER -d data.graph -q query.in
```

Expected count: `Result: 6`.

## License

ER is distributed under the [MIT License](LICENSE). The DFS scheduler includes code adapted from [gMatch](https://github.com/SJTU-Liquid/gMatch). Its copyright notice is included in the license file.
