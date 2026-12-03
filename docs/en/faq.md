# FAQs and Troubleshooting Cases

<!-- md-trans-meta sourceCommit=db2d1a240716e5d484b2f8bd533befbfe466b6c6 translatedAt=2026-11-28T06:31:47.000Z pushedAt=2026-11-28T06:31:47.000Z -->

This document collects frequently asked questions (FAQs) and troubleshooting cases encountered when using the Kunpeng-optimized version of vsag (based on vsag v1.0.0 and the optimization patch `0001-vsag_1.0.0-optimize-rabitq_sq8.patch`). The FAQs mainly explain how to use parameters, platforms, and indexes. The troubleshooting cases analyze how to investigate and handle situations where optimizations do not take effect, or where performance or recall falls short of expectations.

## FAQs

### How can I check whether the `rabitq_enable_batch` 4-bit table lookup path is active?

#### Question

After setting `"rabitq_enable_batch": true`, I am not sure whether the 4-bit table lookup path is actually used.

#### Answer

There are two ways to determine whether 4-bit table lookup is active: condition checks (theoretical perspective) and perf checks (observed perspective). Condition checks answer "which path should be used based on the configuration and platform", while perf checks answer "which path is actually used". It is recommended to check the configuration first and then confirm the runtime path with perf.

**Method 1: Check the enabling conditions**

**Whether batch table lookup is enabled**

When the following conditions are met, `GetBatchMode()` returns `1` and the 4-bit batch table lookup path is used. Otherwise, the per-code path is used.

- `base_quantization_type` is `rabitq`;
- `rabitq_enable_batch` is `true`;
- `rabitq_bits_per_dim_query` is `32`;
- `rabitq_bits_per_dim_base` is `1`.

This stage does not require the CPU to support SVE2-bitperm. Even without SVE2-bitperm, the generic batch implementation may still be used.

**Whether the SVE kernel is running**

When batch table lookup is enabled, the SVE kernel is called only if all of the following conditions are met.

- SVE is included at compile time (`ENABLE_SVE`);
- The CPU supports SVE2 and SVE-bitperm at runtime;
- `svcntw() == 8`;
- `dim` is a multiple of 64.

If any condition is not met, the implementation falls back to the generic batch implementation.

Both the generic and SVE batch implementations use a 4-bit lookup table and produce the same results. The implementation differences are as follows:

- generic: uses scalar loops to process codes one by one, looking up values in a 16-entry float16 table byte by byte and accumulating the results. It does not depend on SVE and is compatible with all platforms.
- SVE: uses a 256-bit SVE implementation that processes 32 codes at a time, performing SVE vector table lookups and float16 vector accumulation. When the preceding conditions are met, its throughput is usually higher than that of the generic implementation.

> [icon note](public_sys-resources/icon-note.gif) **NOTE:**
> No error is reported when the conditions are not met: If the batch implementation conditions are not met, the per-code path is used; if the SVE kernel conditions are not met, the implementation falls back to the generic batch implementation. In both cases, the functionality works properly.

**Method 2: Check perf hotspots**

The perf sampling commands are as follows. `perf.data` is the sampling result file.

```bash
perf record -o perf.data -p <pid> -- sleep 10
perf report -i perf.data
```

- Per-code path: The hotspot is `RaBitQFloatBinaryIP`, such as `vsag::sve::RaBitQFloatBinaryIP` or `vsag::generic::RaBitQFloatBinaryIP`, and per-code computation functions such as `ComputeDistImpl` are also visible. This indicates that batch table lookup is not enabled.
- generic batch: The hotspot is `vsag::generic::RaBitQFloatBatchBinaryIPBy4BitLookup`. This indicates that batch table lookup is enabled but the SVE kernel is not running.
- SVE batch: The hotspot is `vsag::sve::RaBitQFloatBatchBinaryIPBy4BitLookup`. This indicates that both batch table lookup and the SVE kernel are active.
- The query preprocessing stage shows `RaBitQFloatBuild4BitLookupTable`. The SVE table-building function is selected only when SVE is included at compile time and SVE2-bitperm is supported at runtime; otherwise, the generic table-building function is used.

When `ef_search` is small, the end-to-end QPS may not change significantly. Do not determine whether the path is active based only on whether QPS improves.

### Do I need to set `rabitq_enable_batch` on x86?

#### Question

Do I need to enable `rabitq_enable_batch` on the x86 platform?

#### Answer

The x86 platform cannot benefit from the SVE acceleration of 4-bit table lookup. If `rabitq_enable_batch` is set to `true`, `rabitq_bits_per_dim_query` is `32`, and `rabitq_bits_per_dim_base` is `1`, the generic batch table lookup can still be used. If these conditions are not met, the per-code path is used. Whether to enable it depends on whether generic batch table lookup is needed. However, SVE acceleration should not be expected. Unless there are specific requirements, the default value can be retained.

### Can an Arm processor that supports only SVE1 encounter a SIGILL?

#### Question

Can an Arm processor that supports only SVE1 but not SVE2-bitperm encounter a SIGILL when running 4-bit table lookup?

#### Answer

No. The 4-bit table lookup kernel dispatches based on runtime capabilities. The SVE implementation is invoked only when the CPU supports both SVE2 and SVE-bitperm. Otherwise, execution falls back to the generic batch implementation, and no SVE2-bitperm instructions are executed. Batch table lookup remains enabled when falling back to the generic implementation. If a SIGILL occurs during execution, check that the binary and patch versions in use are consistent with those described in this document.

### Why is there no BFS reordering effect when searching immediately after index construction?

#### Question

After Build completes, calling `KnnSearch` directly within the same process does not show the BFS reordering effect.

#### Answer

BFS graph-order base vector reordering is performed after the index is loaded (deserialized), not during index construction. If Build is followed directly by `KnnSearch` in the same process, reordering is not triggered. To obtain the optimization effect, save the index first, then reload it and search. This optimization takes effect only in an Arm SVE environment.

### Do I need to configure Computer pooling for the preprocessing stage?

#### Question

Are any additional parameters required for Computer pooling?

#### Answer

No. It takes effect by default during HGraph search. When `use_reorder` is set to `true` and reordering uses precise codes, both basic Computer and precise Computer instances must be kept in the pool, reducing the number of preprocessing operations per query from L+2 to 2. When reordering uses base codes, all three stages share the basic Computer instance, reducing the number to 1. When reordering is disabled, the number is reduced from L+1 to 1.

### Why does recall not improve after configuring `precise_quantization_type`?

#### Question

`precise_quantization_type` has been configured, but recall has not improved significantly.

#### Answer

`precise_quantization_type` only specifies the quantization type used for fine ranking. To use precise codes for reordering, `use_reorder` must also be set to `true`. If reordering is disabled, or if the index actually uses base codes for reordering, precise codes will not be used for reordering and recall improvement will be limited. It is recommended to verify both `use_reorder` and the fine ranking configuration, and compare recall on the target dataset.

### What are the main sources of high memory usage?

#### Question

Memory usage is high during index loading or search, and the main sources need to be identified.

#### Answer

- When `use_reorder=true`, an additional precise code table is stored. Memory usage increases with the number of vectors and the selected fine ranking quantization type.
- A higher `max_degree` increases the memory used by the graph adjacency lists.
- The quantization type and bit width determine the size of the coarse code table. Retaining raw vectors or extra information also increases memory usage.

The following recommendations apply:

- Disable `use_reorder` or adjust the fine ranking quantization configuration, provided that the recall requirements are still met.
- Reduce `max_degree` as appropriate.
- Avoid retaining unnecessary raw vectors and extra information.
- Compare `Memory(search)` across different configurations using the same dataset and parameters. Do not evaluate memory usage based solely on the build stage.

### How can I query multiple vectors at once?

#### Question

`KnnSearch` accepts only one query at a time. How can multiple queries be performed?

#### Answer

Each call to vsag's `KnnSearch` processes one query. For multiple queries, you can call it in a loop in your application and use multithreading for concurrent execution. When using `eval_performance` for testing, set `num_threads_searching` to control the number of search threads.

### Why must type be set to `build,search` initially and changed to `search` for subsequent runs?

#### Question

Why is the `type` configuration different for the first run and subsequent runs?

#### Answer

The first run needs to build the index and save it to the path specified by `index_path`, so `build,search` is used. After the index is saved, subsequent tests use `search` to load the existing index directly and avoid rebuilding the graph. If `search` is used before the index has been built, the index cannot be loaded.

### Why does performance differ after saving and reloading the index?

#### Question

After an index is saved and reloaded, its performance differs from that immediately after construction.

#### Answer

After reloading, BFS graph-order base vector reordering may be executed, changing the physical layout of vector and graph data and thus cache locality. In addition, the first search involves cache warm-up. For performance testing, it is recommended to complete construction and saving first, then load the index in `search` mode for stable comparisons.

### Can BFS reordering benefits still be obtained after deletions or updates?

#### Question

After index entries are deleted or updated, can the cache benefits of BFS reordering still be obtained?

#### Answer

No. If the index contains deletion records or forced deletion is enabled, BFS reordering is skipped during index loading. Features such as duplicate labels, attribute filtering, extra information, and raw vectors also lead to the same result. Such indexes can still be searched normally, but they do not benefit from the cache improvements provided by BFS reordering.

### Can attribute filtering and extra information be used together with these optimizations?

#### Question

Can attribute filtering and extra information be used together with 4-bit table lookup, batch4, Computer pooling, and BFS reordering?

#### Answer

Yes. These features can be used together, and search functionality works properly. However, BFS reordering is automatically skipped. Whether 4-bit table lookup, batch4, and Computer pooling take effect still depends on their respective quantization types, platforms, and parameter settings. In such scenarios, it is recommended to focus on validating recall and QPS rather than using BFS reordering as an indicator of whether the optimizations are effective.

## Troubleshooting Cases

### Why does the QPS improvement vary after enabling `rabitq_enable_batch`?

#### Symptom

With the same `"rabitq_enable_batch": true` setting, the QPS improvement varies widely across tests and may not be observable at all when `ef_search` is small.

#### Key Process and Cause Analysis

The 4-bit table lookup optimization improves the throughput of distance computation during the RaBitQ coarse-ranking stage. The end-to-end performance gain depends on the proportion of total time spent on distance computation.

- When `ef_search` is large, the candidate set is large, and distance computation becomes the main bottleneck, resulting in more significant performance gains.
- When `ef_search` is small, graph traversal, task scheduling, and memory access dominate execution time, so the benefit decreases or may even be unobservable.
- If the batch lookup conditions are not met, the per-code path is used. If the batch lookup conditions are met but the SVE kernel conditions are not, execution falls back to the generic batch implementation. Neither case results in an error.

#### Conclusion and Solution

Gradually increase `ef_search` while maintaining the target recall rate, and observe changes in QPS and LatencyAvg. Keep the dataset, thread count, and other parameters fixed, and compare performance with `rabitq_enable_batch` enabled and disabled. For low-latency scenarios with small-`ef_search`, do not rely on 4-bit table lookup as the main optimization method. First confirm that batch table lookup is enabled (the switch is `true`, `rabitq_bits_per_dim_query=32`, and `rabitq_bits_per_dim_base=1`). Then confirm the SVE kernel conditions (SVE is included at compile time, the CPU supports both SVE2 and SVE-bitperm at runtime, `svcntw() == 8`, and `dim` is a multiple of 64). When the SVE kernel conditions are not met, the generic batch implementation may still be used, but its performance gains are typically smaller than those of the SVE kernel. Performance gains become more significant as the proportion of execution time spent on distance computation increases.

### Why does batch4 provide no speedup for SQ8 and SQ8 Uniform?

#### Symptom

The index uses `sq8` or `sq8_uniform` for fine ranking, but no speedup from batch4 is observed.

#### Key Process and Cause Analysis

The batch4 implementations for `sq8` and `sq8_uniform` differ and must be evaluated separately.

- `sq8`: `ScalarQuantizer::ComputeDistsBatch4Impl` calls `SQ8ComputeIPBatch4` or `SQ8ComputeL2SqrBatch4`. True 4-way batch implementations are available for SSE, AVX, AVX2, AVX512, and NEON. The query, lower_bound, and diff are loaded only once. With `perf`, the hotspot should change from `SQ8ComputeIP` or `SQ8ComputeL2Sqr` to the corresponding `...Batch4` function. If the hotspot remains unchanged, the batch4 path is either not called or has fallen back to per-code processing because `dim` is smaller than the SIMD width.
- `sq8_uniform`: Only the SVE implementation provides a true 4-way batch kernel. It loads the query only once and computes four results simultaneously. On other ISAs, `SQ8UniformComputeCodesIPBatch4` is merely a wrapper that internally calls `SQ8UniformComputeCodesIP` four times. Therefore, no speedup on non-SVE platforms is expected. `perf` may only add a wrapper function, while the actual hotspot remains `SQ8UniformComputeCodesIP`.

#### Conclusion and Solution

For `sq8`, first use `perf` to verify whether the hotspot has shifted to `SQ8ComputeIPBatch4` or `SQ8ComputeL2SqrBatch4`. If not, check the batch4 invocation path and whether `dim` is too small. For `sq8_uniform`, no speedup on non-SVE platforms is expected by design. To verify the batch kernel, perform testing on an Arm platform that supports SVE. Do not rely solely on QPS to determine whether batch4 is effective. Also check changes in hotspot functions reported by `perf`.

### Why is BFS reordering still not effective after loading an index?

#### Symptom

The index has been saved and reloaded, but no BFS graph-order base vector reordering effect is observed and no cache benefits from improved neighbor ID locality are observed.

#### Key Process and Cause Analysis

BFS reordering is performed only when all of the following conditions are met. If any condition is not met, reordering is skipped.

- The runtime environment does not support Arm SVE.
- The index contains deletion records or forced deletion is enabled.
- Duplicate labels are enabled for the index.
- Attribute filtering is used by the index.
- Extra information is used by the index.
- Raw vectors are retained by the index.
- Non-in-memory I/O such as mmap, asynchronous I/O, or read-only I/O is used by the index.
- The precise code table or route graph is not loaded into memory.
- The generated permutation is identical to the original order (identity permutation).

#### Conclusion and Solution

When reordering is skipped, search results remain correct, but the cache benefits of BFS reordering are not obtained. To benefit from this optimization, test with an index that meets all the preceding conditions. In scenarios involving deletions, updates, attribute filtering, or extra information, do not use BFS reordering as an indicator of whether other optimizations are effective.

### Why does recall differ from the results in Best Practices with the same data and parameters?

#### Symptom

The dataset, construction parameters, and query set are identical, but recall differs from the results in [Best Practices](./best_practices.md).

#### Key Process and Cause Analysis

HGraph construction involves randomness, such as candidate edge selection and task scheduling during parallel construction. Even with identical datasets, parameters, and query sets, multiple constructions may produce different graph structures, causing recall fluctuations. In addition, inconsistencies in query sets, `ef_search`, `topk`, quantization configurations, or index loading states can also cause recall differences. In general, differences caused by graph construction randomness are relatively small.

#### Conclusion and Solution

Verify that the same query set and identical `ef_search` and `topk` are used for comparison. When comparing results before and after optimization, reuse the same saved index whenever possible and change only the parameter being verified to avoid interference from graph construction randomness. If the graph must be reconstructed, perform multiple construction runs and calculate the average recall, while keeping the number of construction threads and the construction process consistent. If the difference is significant, check the parameters, whether the index has been fully loaded, and whether different quantization configurations are used. The results in [Best Practices](./best_practices.md) were also obtained with specific datasets and parameter configurations. Actual results may vary depending on local test conditions.

## Change History

| Version | Date | Description      |
| ---------------- | ------------ | ----------------------- |
| 01               | 2026-12-30   | This is the first official release. |
