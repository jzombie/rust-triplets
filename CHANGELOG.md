# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/) and this project adheres to
 (or is loosely based on) Semantic Versioning.

## [0.33.0-alpha] - 2026-11-29

### Added

- **Documented the `f32` embedding precision contract** (`Embedder` trait,
  `RecordSection.embedding`, SRD `encode_entry`, README): embeddings are
  `f32` end to end, with no `f16`/`bf16`/`f64` path.
- Pair-mode step tests for unified dedup (input counts, cross-row aliasing)
  and sub-chunk failure alignment.

### Changed

- **Unified within-chunk anchor+candidate dedup in pair-mode `step`.** One
  `HashMap`-interned unique-text table per entry-chunk, one logical
  `embed()` pass, clone-once Phase 2 assembly. Identical texts now share
  bitwise-identical vectors (~1 of 4 embedded texts saved on pos/neg
  adjacency); chunk-aligned drop accounting unchanged.
- Bumped `clap` (and `clap_derive`) from 4.6.7 to 4.6.9 (#196)
- Bumped `filetime` from 0.2.29 to 0.2.30 (#197)
- Bumped `proc-macro2` from 1.0.106 to 1.0.107 and `quote` from 1.0.45 to
  1.0.47 (knock-ons from the `clap` bump)

## [0.32.0-alpha] - 2026-11-22

### Added

- **Workspace lint gate for unused dependencies.** New
  `[workspace.lints.cargo] unused_workspace_dependencies = "deny"` in the
  root manifest, inherited via `[lints] workspace = true` in all seven
  member manifests. An unused workspace dependency is now a hard manifest
  error (`could not parse workspace`) instead of a warning, so the repo
  cannot build with dead dependency entries.

### Changed

- **BREAKING: `SrdSource` cursor semantics (#192).** Cursor `revision` is now
  a position in the seed-derived permutation walk, folded into `[0, total)`
  exactly like every other pager (`IndexablePager`, `ParquetRowSource`,
  file-corpus pager) — no longer a file offset. Previously persisted SRD
  cursors (file offsets) will be reinterpreted as walk positions on upgrade —
  a one-time stream repositioning. The old sequential file-offset pagination
  was the bug being fixed, so no compatibility shim is kept.
- Bumped `line-ending` from 1.5.1 to 1.6.0 (#188)
- Bumped `parquet` (and `arrow-*`) from 60.0.0 to 60.1.0 (#189)
- Bumped `flate2` from 1.1.10 to 1.1.11 (#190)
- **BREAKING: Replaced `chrono` 0.4.45 with `jiff` 1.0.2.** `chrono` is unmaintained
  (RUSTSEC-2026-0543, no patched versions), which failed `cargo deny
  check`; `jiff` is the advisory's recommended replacement. The following
  public types change crates: `DataRecord::created_at/updated_at`,
  `SourceCursor::last_seen`, `RowView::timestamp`, `file_mtime`, and
  `file_times` move from `chrono::DateTime<Utc>` to `jiff::Timestamp`,
  and the date helpers (`build_date_meta_values`,
  `parse_publication_date_from_*`) move from `chrono::NaiveDate` to
  `jiff::civil::Date`. Every use migrates one-to-one, and serialized
  formats are unchanged (`Timestamp` keeps the RFC 3339 `Z` wire format;
  `Date` keeps ISO `YYYY-MM-DD`), so persisted stores still load. `chrono`
  remains in the lockfile only as a non-optional transitive dependency of
  `arrow`/`parquet`/`reqwest-drive` pending upstream migration; no
  workspace code depends on it, and `cargo deny check` is green.
- Bumped `url` from 2.5.8 to 2.5.9 (RUSTSEC-2026-0592)
- Bumped `quinn-udp` from 0.5.14 to 0.5.16 (RUSTSEC-2026-0538)
- Bumped `rustix` from 1.1.4 to 1.1.6 (RUSTSEC-2026-0486)
- Bumped `form_urlencoded` from 1.2.2 to 1.2.3 (knock-on from the `url` bump)

### Fixed

- **`SrdSource::refresh` ignores RNG — now deterministic random sampling
  (#192).** Refresh used the cursor as a plain file offset and marched
  through `data.srd` in file order epoch after epoch (see #192). Refresh
  now draws a deterministic seed-derived window through a permutation of the index
  domain, seeded by
  `IndexablePager::seed_for_sampler(source_id, total, config.seed)` (the
  ingestion manager already mixes `derive_epoch_seed(base, epoch) ^ step`
  into `config.seed`). Same `(source_id, total, seed, cursor)` always yields
  the same window; new seeds — the usual effect of epoch/step changes —
  draw independent random subsets from across the corpus (expected overlap
  ~`window^2/total`) instead of adjacent file
  slices. (Seeds are `base ^ epoch ^ step`, so epoch/step pairs with equal
  `epoch ^ step` share a seed and instead continue the same permutation
  walk from the advanced cursor — still advancing, never a file-ordered
  block.) Like the other
  pagers, no cross-window non-repetition is promised — the corpus is an
  infinite stream; no window is ever a coherent file-ordered block. The
  permutation is driven manually
  rather than via `IndexablePager` (single `batch_read_entries` call, no
  per-row materialization). The stream contract holds:
  `set_epoch` never rewinds cursors, and
  `consecutive_epochs_draw_disjoint_windows_without_replay` still passes.
- **Removed unused `triplets-offline-embedder` workspace dependency entry.**
  No manifest referenced it via `workspace = true`; the crate remains a
  workspace member and still builds. The new deny lint would now catch any
  recurrence at manifest-parse time.

## [0.31.0-alpha] - 2026-11-01

### Added

- **Generic parquet reader crate (#59).** New `triplets-parquet-source`
  crate owns the network-independent half of row ingestion, extracted from
  `triplets-hf-source` with no row-parsing behavior change: column mapping
  (`text`/`anchor`/`positive`/`negative`/`context`) into `RowView`,
  deterministic shard indexing with parquet row-group maps, `.simdr`
  row-store transcoding/caching, and `ParquetRowSource` (`DataSource`
  impl). `ParquetRowsConfig` carries caller-provided `row_id_namespace`
  and `taxonomy` instead of baked-in dataset identity. The new crate has
  no network dependencies (no `reqwest`).
- **`ParquetRowSource::ingest_shard` hot-reload hook.** Remote-backed
  wrappers merge freshly materialized shards under the local-frontier
  lock (`global_start` assigned at push, eligible-row index invalidated),
  so concurrent background downloads and readers never collide.
  `HuggingFaceRowSource` is now `{ inner: ParquetRowSource, remote
  frontier + HTTP state }` and delegates reads; download, manifest
  expansion, tokens, and `dataset/config/split` identity stay in
  `triplets-hf-source`.
- **Local parquet examples and sample dataset.** `make_sample_parquet`
  generates `crates/triplets-parquet-source/example-dataset/` (two small
  `(id, title, body, date)` files); `local_ingest` ingests any local
  parquet dir with CLI-driven column mapping (`--text/--anchor/
  --positive/--context/--id/--limit/--namespace`, plus `--schema` to
  print file schemas). No environment variables involved.

### Changed

- `triplets-hf-source` dropped its `parquet`/`rayon`/`walkdir`
  dependencies (`flate2`/`filetime` moved to dev-dependencies); public
  API preserved (`HuggingFaceRowSource`, `HuggingFaceRowsConfig`,
  builders, `download` module, recipe constants via re-export).
- Transcoded `.simdr` sidecars freeze parsed rows at transcode time:
  changing the column mapping requires deleting the sidecars (now
  git-ignored via `*.simdr`). One input file always yields one store;
  sharding is concatenation of files, not auto-splitting.

### Fixed

- **Epoch streaming no longer replays the head window.** `set_epoch` used
  to rewind ingestion stream cursors on every epoch, so each epoch re-drew
  the same leading slice of the corpus. Stream cursors now survive epoch
  boundaries. Each epoch continues ingestion past the previous epoch's
  window while draw order still re-permutes per epoch. The
  `reset_stream_cursors` rewind primitive is deleted entirely (no callers,
  no replacement). Regression test
  `consecutive_epochs_draw_disjoint_windows_without_replay` drains two
  consecutive epochs and asserts zero overlap between windows.

## [0.30.1-alpha] - 2026-10-27

### Changed

- Internal refactors (no behavior change, all suites green): `NegativeBackend::choose_negative`
  now takes a single `NegativeRequest` bundle instead of seven parameters (both backends,
  all six call sites); `select_anchor_positive_for_recipe` returns an `AnchorPositive`
  struct instead of a 3-tuple; `sync_delta` returns a generic `SyncDelta<Id>` struct;
  `parse_hf_uri` returns `HfUriParts` with named fields; `sample_source_triplet_candidate`
  takes a `BatchLoopState` bundle and returns a `SourceCandidate` struct. Zero
  `clippy::too_many_arguments` allows remain in the workspace.

## [0.30.0-alpha] - 2026-10-27

### Added

- **Configurable BM25 hardness via rank windows (#141).** New
  `RetrievalSamplingConfig { min_rank, max_rank, search_top_k }` (defaults
  `1/30/32`) on `SamplerConfig` (global) with per-recipe override on
  `TripletRecipe.retrieval_sampling`. `Bm25Backend` samples uniformly from
  `ranked[start..end]` (`start = min_rank.min(len.saturating_sub(1))`, `end =
  max_rank.clamp(start+1, len)`), skipping rank-0 false positives; `1..30`
  standard hard, `1..10` extreme, `10..100` moderate. Eager validation
  (`max_rank > 0`, `min_rank < max_rank`, `search_top_k > 0`). Cache keyed by
  `(anchor, search_top_k)`; no rotation cursors (stateless). `README`
  Negative Mining section, `bm25_hardness_echo` example, and distribution
  tests updated; deterministic sequence hashes relocked.
- Removed BM25_HARD_NEGATIVE_ROTATION_TOP_K and the negative_cursors rotation state (alpha, no legacy shims kept).

### Changed

- Bumped `xxhash-rust` from 0.8.15 to 0.8.19 (#180)

## [0.29.0-alpha] - 2026-10-26

### Fixed

- **Negatives are now unique within each batch by text.** All pair/triplet
  batch paths track accepted negative chunk texts (`stable_hash_str` of the
  rendered text in a zero-cost `nohash-hasher` set) alongside the existing
  full-tuple `(anchor, positive, negative)` `seen` set. A candidate whose
  negative text already appears in the batch is rejected; the sampler redraws
  **only the negative** (up to 4 retries, anchor/positive kept, swap hoisted
  before the loop) instead of discarding the whole triplet. Checks are atomic
  (check-then-commit, no partial `seen` mutation) and the anchor-vs-positive
  text guard runs before the retry loop since no negative redraw can fix it.
  Best-effort pre-pad: `pad_with_reuse` may still duplicate when the unique
  pool is smaller than `batch_size`.
- Removed the legacy serial triplet builder chain (`make_triplet_with_anchor`,
  `finalize_triplet_with_negative`, and its helpers) now that all batch paths
  build through `make_triplet_with_unique_negative`; the two unit tests that
  exercised it now run against the live builder.

### Changed

- Added `nohash-hasher` dependency (pass-through hashing for the `u64`
  negative-text keys; avoids re-hashing in the sampler hot loop).
- Deterministic batch sequences change (triplet/pair snapshot hashes updated
  for default and `bm25-mining` features) because dedup rejections shift RNG
  consumption. The weighted-mixture test now asserts a frequency band instead
  of an exact 3:1 count for the same reason (split purity stays exact).
- Bumped `tokio` from 1.53.1 to 1.54.1 (#179)
- Bumped `serde_json` from 1.0.151 to 1.0.154 (#176)
- Bumped `indoc` from 2.0.7 to 2.0.8 (#174)
- Bumped `rustls` from 0.23.45 to 0.23.46 (RUSTSEC-2026-0346 through RUSTSEC-2026-0349)
- Bumped `rustls-webpki` from 0.103.15 to 0.103.16 (RUSTSEC-2026-0382)
- Bumped `webpki-root-certs` from 1.0.7 to 1.0.11 (RUSTSEC-2026-0383)
- Bumped `zstd` from 0.14.0 to 0.14.3 (RUSTSEC-2026-0391)
- Bumped `zstd-safe` from 8.0.0 to 8.2.0 (RUSTSEC-2026-0395 through RUSTSEC-2026-0405)
- Bumped `zstd-sys` from 2.1.0+zstd.1.5.7 to 2.1.2+zstd.1.5.7 (RUSTSEC-2026-0410)
- Bumped `chacha20` from 0.10.0 (yanked) to 0.10.2

## [0.28.0-alpha] - 2026-10-13

### Added

- **Precomputed-embedding channel through the sampler.** `RecordSection.embedding`
  and `RecordChunk.embedding` (`Option<Arc<[f32]>>`, `#[serde(skip)]` — transient,
  re-ingested on resume, never persisted or compared). The sampler stamps every
  materialized chunk from its parent section in `materialize_chunks`, so chunking
  backends stay agnostic and vectors ride the pipeline as Arc pointer copies.
- **`SrdSource` populates all section embeddings** (anchor + candidate/positive/
  negative) from its store vectors, so sampled pairs carry exact store vectors
  on every chunk with no side lookups.
- **Single `SrdSource::open` with explicit mode choice.** `mode: None` detects
  from entry 0 in the same open (no probe handle); `mode: Some(m)` pins the
  mode for empty stores and is verified against entry 0 otherwise — a mismatch
  returns loud `SrdError::ModeMismatch` (empty stores give `EmptyStore`).
  One open per dataset, ever.
- **Native weighted source selection (deficit round-robin).** `TripletSampler`
  apportions batch picks across sources by the per-call weight map: each draw
  credits every eligible source its weight quantum and serves the highest
  deficit, deducting the round total. Deterministic (no RNG — same state, same
  choice), exact over each weight cycle (0.75/0.25 yields exactly 6/2 anchors
  per 8-row batch). Uniform/empty maps take the legacy uniform-cycling path
  bit-identically, so existing deterministic sequences are unchanged. One
  shared sampler with N registered sources is now the mixing topology — no
  outer wrappers, cross-source negatives and global dedup intact.
- **`RecordChunk.source` is required** (no `#[serde(default)]`): a chunk without
  a source resolves split lookups against the wrong identity, so deserialization
  without it fails loudly instead of defaulting to `""`.

### Changed

- **BREAKING: `FileSplitStore` storage version bumped 1 → 2.** Persisted split
  label keys are namespaced by source (`split:<source>\0<id>`). v1 stores are
  rejected loudly at open (version mismatch) instead of silently missing their
  explicit assignments. No dual-read fallback is kept (pre-1.0: rebuild the
  store rather than carrying legacy shims). Epoch/sampler-state formats
  unchanged. SRD baked-data files are unaffected (encoding untouched).
- Bumped `parquet` (and `arrow-*`) from 59.3.0 to 60.0.0 (#171, semver-major)
- Bumped `clap` from 4.6.6 to 4.6.7 (#167)
- Bumped `rustls` from 0.23.36 to 0.23.45 (RUSTSEC-2026-0285)
- Bumped `thiserror` from 2.0.20 to 2.0.21 (#170)
- Bumped `siphasher` from 1.0.3 to 1.0.4 (#173)
- Bumped `cache-manager` from 0.4.1 to 0.6.0
- Bumped `simd-r-drive` from 0.17.1-alpha to 0.17.3-alpha
- Bumped `reqwest-drive` from 0.13.5-alpha to 0.13.5-alpha.1

### Fixed

- **Record identity is composite (`RecordKey { source, id }`) throughout the
  sampler.** Pools, chunk index, split labels, dedup sets, ingestion deltas,
  and BM25 state key by source + id instead of the bare id string, so same-id
  records from different sources coexist instead of the later source silently
  overwriting the earlier one's pool entries. Backends keep their native ids
  (no decoration, no parsing — nothing touches the id string); the composite
  derives from each record's own `source` + `id` fields, and sampled chunks
  carry a structured `source` field for the same purpose. Split derivation,
  orderings, and cursor offsets hash the id part exactly as before, so
  deterministic sequences are unchanged for existing corpora (all 512 core
  golden tests pass unmodified in behavior). `SplitStore::label_for/upsert/
  ensure` now take `&RecordKey`/`RecordKey`; `FileSplitStore` persisted label
  keys are namespaced the same way (epoch/sampler-state formats unchanged).
- **Batch dedup keys are source-qualified.** Per-batch `seen` sets keyed
  `(anchor, positive, negative)` bare record ids dropped valid triplets when
  two datasets shared ids, skewing mixtures via duplicate-fill. Keys are now
  `(RecordKey, RecordKey, RecordKey)` in all pair/triplet batch paths.
- **Weight maps are validated up front on every batch call.** A non-empty map
  with an unregistered source id (or negative weight) returns loud
  `InvalidWeight` — including the uniform single-unknown case that used to
  slip through validation and sample as if unweighted.

## [0.27.1-alpha] - 2026-09-09

### Changed

- Bumped `reqwest` from 0.13.4 to 0.13.5 and `reqwest-drive` from 0.13.4-alpha to 0.13.5-alpha
- Bumped `parquet` (and `arrow-*`) from 59.2.0 to 59.3.0 (#164)
- Bumped `flate2` from 1.1.9 to 1.1.10 (#163)
- Bumped `indexmap` from 2.14.0 to 2.14.2 (#162)

## [0.27.0-alpha] - 2026-09-07

### Changed

- Bumped `simd-r-drive` from 0.16.3-alpha to 0.17.1-alpha
- Add throughput timing metrics (wall time spent waiting, embedding, and flushing, per step) to offline embedder loop events

### Fixed

- **Sampler ingestion sync is now incremental.** Steady-state cache advances use
  an O(Δ) delta sync (`IngestionManager::sync_delta` over a unified global
  version timeline) instead of cloning, sorting, and diffing the full record
  pool on every batch. This was ~41% of `sampler-prefetch` CPU in profiles.
- **Split-label lookups are cached persistently** (`split_labels` on the sampler
  with a `get_or_insert_split_label` helper), so per-record `DataStore::read()`
  calls drop to near-zero after the first sync instead of running 2–3× per
  record per sync.
- **Token counts are precomputed on `RecordSection`** (`#[serde(default)]`, so
  existing serialized data still loads) instead of tokenizing record text inside
  the sync hot path.
- **`RecordCache` stores `Arc<DataRecord>`**, eliminating deep-clone allocations
  on snapshot/sync.
- **`source_record_indices` is keyed by `RecordId`** instead of positional
  `usize` offsets into the record map, so evictions can no longer corrupt or
  shift the index.
- **Per-source index maintenance is incremental (strict O(Δ)).** Evictions do
  ordered removal and additions binary-search by `stable_hash_str` order instead
  of rebuilding + re-sorting the full index every batch; `chunk_index` is
  maintained incrementally and long-section eligibility uses per-source
  refcounts instead of a full-pool rescan. Force-refresh cycles (which replace
  cache contents wholesale) fall back to full-resync semantics.
- **Negative-backend `on_sync_start` now fires on every sync boundary**, fixing
  stale BM25 cursor state persisting across snapshot syncs.
- **`RecordCache::clear()` now logs evictions** (bounded, version-stamped) so
  delta syncs report pool replacements and cross-batch text-dedup state is
  pruned for records that truly left — fixing `Exhausted("text_recipes")`
  failures after force refreshes while preserving dedup for re-added records.
- Fixed 8 failing `triplets-core` tests covering the above (BM25 cursor reset,
  text/pair/triplet batch sequences, weighted-drain distribution).
- `cargo clippy --workspace --all-targets --all-features -- -D warnings` is clean.
- **Per-batch split-map rebuild eliminated.** `records_by_split` output is cached
  on the sampler behind a `pool_generation` counter that advances only on actual
  pool-membership change (new IDs, true evictions, full resyncs); steady-state
  batches fetch an O(1) reference instead of rebuilding the full map twice per
  batch. The cached reference is passed to `EpochTracker::reconcile` every
  batch, preserving its state-machine hook while hitting the unchanged-population
  fast path.
- **BM25 refresh uses the in-memory split cache.** The `split_fn` closure passed
  to `on_records_refreshed` now reads `split_labels` instead of doing a
  `DataStore::read()` per record.

## [0.26.1-alpha] - 2026-09-04

### Changed

- Bumped `serial_test` from 3.5.0 to 4.0.1
- Bumped `parquet` from 59.1.0 to 59.2.0
- Bumped `thiserror` from 2.0.19 to 2.0.20
- Bumped `clap` from 4.6.2 to 4.6.6
- Bumped `tokio` from 1.53.0 to 1.53.1

### Fixed

- JSON array `.json` files (e.g. `gbharti/finance-alpaca`) now stream-parse correctly
  instead of failing on newline splits.
- Large HuggingFace datasets with >1000 files (e.g. `shash42/forecast-news`) now
  paginate the Hub API tree endpoint instead of silently returning no shards.
- `build_hf_sources_with_weights` now returns partial successes with failure details
  instead of silently dropping failed sources.
- Weight map entries are only inserted after source initialization succeeds, preventing
  `InvalidWeight` errors when a source fails.
- `extract_next_link_url` no longer aborts early on malformed `Link` header segments.
- Updated `h2` from v0.4.13 to v0.4.19 to fix RUSTSEC-2026-0258 (unbounded empty
  DATA frames vulnerability).

## [0.26.0-alpha] - 2026-08-15

### Added

- `SamplerAdapter` (`triplets-offline-embedder`) now carries a per-source
  `weights` map and forwards it to the sampler's `next_*_batch_with_weights`
  APIs, so callers can enforce an explicit source mixture (e.g. weighted
  dataset ratios) through the offline embedder. An empty map degrades to the
  existing unweighted behavior.

### Changed

- Bumped `serde` from 1.0.228 to 1.0.229 (#145)
- Bumped `serde_json` from 1.0.150 to 1.0.151 (#142)
- Bumped `thiserror` from 2.0.18 to 2.0.19 (#144)
- Bumped `clap` from 4.6.1 to 4.6.2 (#143)
- Bumped `tokio` from 1.52.3 to 1.53.0 (#146)

### Deprecated

- Deprecated the unweighted batch-fetch methods on the `Sampler` trait
  (`next_pair_batch`, `next_text_batch`, `next_triplet_batch`) and on
  `TripletSampler` (`next_pair_batch_for_split`, `next_text_batch_for_split`,
  `next_triplet_batch_for_split`, `prefetch_pair_batches`, `prefetch_text_batches`,
  `prefetch_triplet_batches`). These sample all sources uniformly; use the
  `*_with_weights` variants with an explicit per-source weight map to honor a
  data mixture.

## [0.25.0-alpha] - 2026-07-17

### Added

- Expanded test coverage across `triplets-hf-source` and `triplets-core` (#138)
- Modular sub-crate structure for `triplets-hf-source`: builder, config,
  disk_cache, download, expansion, file_utils, parsing, rows, shard_index,
  shard_indexing, source_core modules

### Changed

- **Refactored `triplets-hf-source` sub-crate** (#136): decomposed monolithic
  `huggingface_source.rs` (11k+ lines) into focused modules with dedicated tests
- **Refactored sampler batch from SoA to AoS** (#129): replaced flat
  `SamplerBatch` (separate `anchor_texts`/`pos_texts`/`neg_texts` vectors)
  with `PairEntry`/`TripletEntry` structs for zero-copy string movement
- **Fixed PairLabel round-trip** (#133): split `SrdEntry` into
  `SrdPairRecord`/`SrdTripletRecord`/`SrdRecord` enum; added `label` field
  to `DataRecord` and label propagation through `SrdSource` and `Sampler`
- **Replaced `println!`/`eprintln!` with `tracing` crate** (#137)
- **Removed `hf-hub` dependency and legacy `datasets-server` fallback paths**
  (#130): replaced `/parquet`, `/size`, `/info` endpoints with Hub API tree
  endpoint (`/api/datasets/{dataset}/tree/main`)
- Bumped `parquet` from 58.3.0 to 59.1.0 (#126)
- Bumped `simd-r-drive` to v0.16.3-alpha and `reqwest-drive` to v0.13.4-alpha
- Updated README files

### Removed

- `hf-hub` crate dependency entirely (#130)
- Legacy `datasets-server` fallback paths: sibling-based candidate resolution,
  `ClassLabel` `/info` resolution, global row count `/size` queries (#130)

### Fixed

- Negative pair labels silently converted to Positive on SRD read-back (#133):
  negative labels were discarded because `DataRecord` had no label field and
  `SrdSource::refresh()` dropped `entry.label`
- Transient shard downloads incorrectly written into evictable managed cache (#135)

### Security

- Path traversal guard rejects `ParentDir`/`Prefix` components in HF source
  candidate resolution (#130)
