/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

#include <cuda/stream>

#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <rapidsmpf/config.hpp>

/**
 * @file spill_compression.hpp
 * @brief EXPERIMENTAL: on-device compression of spilled buffers.
 *
 * Motivation: Sirius spills GPU batches compressed roughly 4:1 (delta/bit-pack/RLE
 * for integers, dictionary/ANS for strings) once, when a batch leaves the GPU. The
 * host->disk hop is then a plain byte copy. RapidsMPF moves raw bytes
 * device->host->disk, so a 2 TiB shuffle working set costs 2 TiB of host/disk
 * capacity and I/O. This opt-in experiment compresses a buffer on the device
 * (nvCOMP) right before it is copied to `PINNED_HOST`/`HOST` (or written to `DISK`)
 * and decompresses it on the device when it comes back.
 *
 * Representation: a compressed `Buffer` keeps `Buffer::size` equal to the LOGICAL
 * (uncompressed) size so that every consumer (PackedData, Chunk, communicators,
 * reservations) is unaffected. `Buffer::storage_size()` is the number of bytes
 * actually held in host memory or on disk and `Buffer::compression_algo()` names the
 * codec. Only `HOST`, `PINNED_HOST` and `DISK` buffers can be compressed; a `DEVICE`
 * buffer never is.
 *
 * Rules:
 *  - Only `BufferResource::move()` may create or consume compressed buffers.
 *  - The payload of a compressed buffer must never be read through `data()` by
 *    anything other than `BufferResource::move()`. `buffer_copy()`,
 *    `Buffer::exclusive_data_access()` and the communicators' `send(Buffer)` throw on
 *    compressed buffers so misuse fails loudly instead of corrupting data.
 *  - `BufferResource::ensure_memory_type()` (used to make buffers sendable) always
 *    decompresses first, via a device round trip, and never re-compresses.
 *  - `TagMetadataPayloadExchange::send()` runs payloads through
 *    `ensure_memory_type()` when they are compressed (e.g. an outgoing chunk that was
 *    spilled to host memory before it was sent).
 */

namespace rapidsmpf {

/// @brief Compression codec used for spilled buffers (nvCOMP high-level interface).
enum class SpillCompressionAlgo : std::uint8_t {
    NONE = 0,  ///< Not compressed.
    LZ4,  ///< nvCOMP LZ4 (default; fast, moderate ratio).
    CASCADED,  ///< nvCOMP Cascaded (RLE/delta/bit-pack; integer-like data).
    ANS,  ///< nvCOMP ANS (entropy coding).
    BITCOMP,  ///< nvCOMP Bitcomp.
    GDEFLATE,  ///< nvCOMP GDeflate.
};

/**
 * @brief Parse a codec name.
 *
 * @param name One of "lz4", "cascaded", "ans", "bitcomp", "gdeflate" (case-insensitive,
 * surrounding whitespace ignored).
 * @return The codec.
 * @throws std::invalid_argument If @p name is not a known codec.
 */
[[nodiscard]] SpillCompressionAlgo parse_spill_compression_algo(std::string_view name);

/**
 * @brief Lower-case name of a codec, e.g. "lz4". `NONE` maps to "none".
 *
 * @param algo The codec.
 * @return Its name.
 */
[[nodiscard]] std::string_view spill_compression_algo_name(SpillCompressionAlgo algo);

/**
 * @brief Settings of the experimental spill compression, see `spill_compression`,
 * `spill_compression_algo`, `spill_compression_min_bytes` and
 * `spill_compression_max_ratio` in the configuration documentation.
 */
struct SpillCompressionSettings {
    /// Whether device->host/disk moves compress buffers. Default: disabled.
    bool enabled{false};
    /// Codec used when compressing. Default: LZ4.
    SpillCompressionAlgo algo{SpillCompressionAlgo::LZ4};
    /// Buffers smaller than this are never compressed. Default: 4 MiB.
    std::size_t min_bytes{std::size_t{4} << 20};
    /// A buffer is stored raw if `compressed_size >= max_ratio * size`. Default: 0.9.
    double max_ratio{0.9};
    /// Buffers are compressed in independent windows of at most this many bytes, so
    /// the device scratch a spill needs (one window of input plus its compressed
    /// output and nvCOMP scratch) is bounded regardless of the buffer size. Spills
    /// run when the device is full, so this must stay small: LZ4 needs about 2.5x the
    /// window (1x compressed output, 1.5x nvCOMP scratch). Default: 64 MiB.
    std::size_t window_bytes{std::size_t{64} << 20};
};

/**
 * @brief Parse the spill compression settings from configuration options.
 *
 * Reads `spill_compression`, `spill_compression_algo`, `spill_compression_min_bytes`
 * and `spill_compression_max_ratio`.
 *
 * EXPERIMENT-ONLY FALLBACK: when a key is absent from @p options, the corresponding
 * environment variable (`RAPIDSMPF_SPILL_COMPRESSION`,
 * `RAPIDSMPF_SPILL_COMPRESSION_ALGO`, `RAPIDSMPF_SPILL_COMPRESSION_MIN_BYTES`,
 * `RAPIDSMPF_SPILL_COMPRESSION_MAX_RATIO`) is
 * consulted before the built-in default. This is because some integrations (e.g.
 * cudf-polars) build the `Options` from a fixed list of known keys, so arbitrary
 * `RAPIDSMPF_*` variables never reach the `BufferResource`.
 *
 * The resolved settings are written once per process to stderr as a single
 * `[spill-compression] enabled=... algo=... min_bytes=... max_ratio=...` line.
 *
 * @param options Configuration options.
 * @return The settings.
 * @throws std::invalid_argument If a value cannot be parsed.
 */
[[nodiscard]] SpillCompressionSettings spill_compression_settings_from_options(
    config::Options options
);

/**
 * @brief Resolve the spill compression settings from environment variables only.
 *
 * Equivalent to `spill_compression_settings_from_options()` with an empty `Options`.
 * EXPERIMENT-ONLY: used by `BufferResource::create()` when no settings are given, so
 * that Python-constructed buffer resources also honour `RAPIDSMPF_SPILL_COMPRESSION*`.
 *
 * @return The settings.
 */
[[nodiscard]] SpillCompressionSettings spill_compression_settings_from_env();

namespace detail {

/**
 * @brief Compress device memory with nvCOMP.
 *
 * Stream-ordered on @p stream, except that the call synchronizes @p stream once to read
 * back the compressed size (nvCOMP writes it to the device-side header).
 *
 * @param algo Codec. Must not be `NONE`.
 * @param src Device pointer to the uncompressed bytes.
 * @param size Number of uncompressed bytes. Must be positive.
 * @param stream Stream the compression is enqueued on.
 * @param mr Device memory resource for the output and nvCOMP scratch memory.
 * @return The device buffer holding the compressed bytes (its size is nvCOMP's upper
 * bound, not the compressed size) and the number of compressed bytes.
 */
[[nodiscard]] std::pair<rmm::device_buffer, std::size_t> spill_compress(
    SpillCompressionAlgo algo,
    std::byte const* src,
    std::size_t size,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr
);

/**
 * @brief Decompress device memory with nvCOMP.
 *
 * Stream-ordered on @p stream, except that the call synchronizes @p stream once to read
 * the compressed header.
 *
 * @param algo Codec used by `spill_compress()`. Must not be `NONE`.
 * @param comp Device pointer to the compressed bytes.
 * @param comp_size Number of compressed bytes.
 * @param dst Device pointer receiving the uncompressed bytes.
 * @param dst_size Number of uncompressed bytes. Must match the compressed header.
 * @param stream Stream the decompression is enqueued on.
 * @param mr Device memory resource for nvCOMP scratch memory.
 * @throws std::runtime_error If the header's uncompressed size differs from
 * @p dst_size.
 */
void spill_decompress(
    SpillCompressionAlgo algo,
    std::byte const* comp,
    std::size_t comp_size,
    std::byte* dst,
    std::size_t dst_size,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr
);

}  // namespace detail

}  // namespace rapidsmpf
