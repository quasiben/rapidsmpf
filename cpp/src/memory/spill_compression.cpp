/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#include <cuda_runtime.h>

#include <rmm/aligned.hpp>

#include <nvcomp/ans.hpp>
#include <nvcomp/bitcomp.hpp>
#include <nvcomp/cascaded.hpp>
#include <nvcomp/gdeflate.hpp>
#include <nvcomp/lz4.hpp>
#include <nvcomp/nvcompManager.hpp>

#include <rapidsmpf/config_defaults.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/memory/spill_compression.hpp>
#include <rapidsmpf/utils/string.hpp>

namespace rapidsmpf {

SpillCompressionAlgo parse_spill_compression_algo(std::string_view name) {
    auto const s = to_lower(trim(name));
    if (s == "lz4") {
        return SpillCompressionAlgo::LZ4;
    }
    if (s == "cascaded") {
        return SpillCompressionAlgo::CASCADED;
    }
    if (s == "ans") {
        return SpillCompressionAlgo::ANS;
    }
    if (s == "bitcomp") {
        return SpillCompressionAlgo::BITCOMP;
    }
    if (s == "gdeflate") {
        return SpillCompressionAlgo::GDEFLATE;
    }
    RAPIDSMPF_FAIL(
        "unknown spill_compression_algo \"" + std::string{name}
            + "\", expected one of: lz4, cascaded, ans, bitcomp, gdeflate",
        std::invalid_argument
    );
}

std::string_view spill_compression_algo_name(SpillCompressionAlgo algo) {
    switch (algo) {
    case SpillCompressionAlgo::NONE:
        return "none";
    case SpillCompressionAlgo::LZ4:
        return "lz4";
    case SpillCompressionAlgo::CASCADED:
        return "cascaded";
    case SpillCompressionAlgo::ANS:
        return "ans";
    case SpillCompressionAlgo::BITCOMP:
        return "bitcomp";
    case SpillCompressionAlgo::GDEFLATE:
        return "gdeflate";
    }
    return "unknown";
}

namespace {

/**
 * @brief Resolve the string value of an option.
 *
 * Order: explicit value in @p options, then the environment variable @p env_name,
 * then the registered default in `config::DEFAULTS`.
 *
 * EXPERIMENT-ONLY: the environment fallback bypasses the normal `Options` flow. It
 * exists because cudf-polars (and possibly other integrations) construct `Options`
 * from a fixed list of known keys, so `RAPIDSMPF_SPILL_COMPRESSION*` would otherwise
 * never reach the `BufferResource`.
 */
std::string resolve_option(
    std::unordered_map<std::string, std::string> const& option_strings,
    std::string const& key,
    char const* env_name
) {
    if (auto it = option_strings.find(key); it != option_strings.end()) {
        if (!trim(it->second).empty()) {
            return it->second;
        }
    }
    if (char const* env = std::getenv(env_name); env != nullptr && *env != '\0') {
        return std::string{env};
    }
    return config::DEFAULTS.at(key);
}

SpillCompressionSettings resolve_settings(
    std::unordered_map<std::string, std::string> const& option_strings
) {
    SpillCompressionSettings ret;
    ret.enabled = parse_string<bool>(
        resolve_option(option_strings, "spill_compression", "RAPIDSMPF_SPILL_COMPRESSION")
    );
    ret.algo = parse_spill_compression_algo(resolve_option(
        option_strings, "spill_compression_algo", "RAPIDSMPF_SPILL_COMPRESSION_ALGO"
    ));
    ret.min_bytes = parse_nbytes_unsigned(resolve_option(
        option_strings,
        "spill_compression_min_bytes",
        "RAPIDSMPF_SPILL_COMPRESSION_MIN_BYTES"
    ));
    ret.max_ratio = parse_string<double>(resolve_option(
        option_strings,
        "spill_compression_max_ratio",
        "RAPIDSMPF_SPILL_COMPRESSION_MAX_RATIO"
    ));
    RAPIDSMPF_EXPECTS(
        ret.max_ratio > 0.0 && ret.max_ratio <= 1.0,
        "spill_compression_max_ratio must be in (0, 1]",
        std::invalid_argument
    );
    ret.window_bytes = parse_nbytes_unsigned(resolve_option(
        option_strings,
        "spill_compression_window_bytes",
        "RAPIDSMPF_SPILL_COMPRESSION_WINDOW_BYTES"
    ));
    RAPIDSMPF_EXPECTS(
        ret.window_bytes >= (std::size_t{1} << 16),
        "spill_compression_window_bytes must be at least 64KiB",
        std::invalid_argument
    );

    return ret;
}

}  // namespace

SpillCompressionSettings spill_compression_settings_from_options(
    config::Options options
) {
    return resolve_settings(options.get_strings());
}

SpillCompressionSettings spill_compression_settings_from_env() {
    return resolve_settings({});
}

namespace detail {

namespace {

/// nvCOMP chunk size used by every codec. 64 KiB is within all codecs' limits.
constexpr std::size_t NVCOMP_CHUNK_SIZE = std::size_t{1} << 16;

/**
 * @brief Build an nvCOMP high-level manager for @p algo, working on @p stream.
 *
 * Uses the nvCOMP >= 5 constructor shape
 * `XManager(uncomp_chunk_size, compress_opts, decompress_opts, stream, ...)` with the
 * default options. The scratch memory nvCOMP needs is routed through @p mr so that it
 * is accounted for by the `BufferResource`.
 */
/**
 * @brief nvCOMP scratch requirement, measured on nvCOMP 6.0 (GB200, 64 KiB chunks):
 * LZ4 compression asks for 1.5x the input in one allocation, Cascaded 1.0x,
 * decompression well under 1 MiB. The other codecs are assumed to need at most 2x.
 * A fixed margin covers headers and rounding.
 */
std::size_t scratch_estimate(
    SpillCompressionAlgo algo, std::size_t input_size, bool compress
) {
    constexpr std::size_t margin = std::size_t{16} << 20;
    if (!compress) {
        return margin;
    }
    switch (algo) {
    case SpillCompressionAlgo::LZ4:
        return input_size + input_size / 2 + margin;
    case SpillCompressionAlgo::CASCADED:
        return input_size + margin;
    default:
        return 2 * input_size + margin;
    }
}

/**
 * @brief Pre-allocated scratch for one nvCOMP call.
 *
 * nvCOMP allocates its scratch lazily through the `set_scratch_allocators` callback
 * from inside `compress()`/`decompress()` (a `std::bad_alloc` thrown there does
 * propagate cleanly, verified with nvCOMP 6.0). Allocating it here, up front, puts
 * the whole device footprint of a window (compressed output + scratch) before any
 * nvCOMP work, so a full device triggers the raw-spill fallback without partially
 * enqueued kernels and the footprint is predictable; the callback just hands it out.
 * Only if nvCOMP asks for more than the estimate does the callback allocate from
 * the memory resource.
 */
struct Scratch {
    rmm::device_buffer buffer;
    bool handed_out{false};

    Scratch(
        std::size_t nbytes, cuda::stream_ref stream, rmm::device_async_resource_ref mr
    )
        : buffer{nbytes, stream, mr} {}
};

std::unique_ptr<nvcomp::nvcompManagerBase> make_manager(
    SpillCompressionAlgo algo,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr,
    Scratch& scratch
) {
    cudaStream_t const cuda_stream = stream.get();
    std::unique_ptr<nvcomp::nvcompManagerBase> ret;
    switch (algo) {
    case SpillCompressionAlgo::LZ4:
        ret = std::make_unique<nvcomp::LZ4Manager>(
            NVCOMP_CHUNK_SIZE,
            nvcompBatchedLZ4CompressDefaultOpts,
            nvcompBatchedLZ4DecompressDefaultOpts,
            cuda_stream
        );
        break;
    case SpillCompressionAlgo::CASCADED:
        ret = std::make_unique<nvcomp::CascadedManager>(
            NVCOMP_CHUNK_SIZE,
            nvcompBatchedCascadedCompressDefaultOpts,
            nvcompBatchedCascadedDecompressDefaultOpts,
            cuda_stream
        );
        break;
    case SpillCompressionAlgo::ANS:
        ret = std::make_unique<nvcomp::ANSManager>(
            NVCOMP_CHUNK_SIZE,
            nvcompBatchedANSCompressDefaultOpts,
            nvcompBatchedANSDecompressDefaultOpts,
            cuda_stream
        );
        break;
    case SpillCompressionAlgo::BITCOMP:
        ret = std::make_unique<nvcomp::BitcompManager>(
            NVCOMP_CHUNK_SIZE,
            nvcompBatchedBitcompCompressDefaultOpts,
            nvcompBatchedBitcompDecompressDefaultOpts,
            cuda_stream
        );
        break;
    case SpillCompressionAlgo::GDEFLATE:
        ret = std::make_unique<nvcomp::GdeflateManager>(
            NVCOMP_CHUNK_SIZE,
            nvcompBatchedGdeflateCompressDefaultOpts,
            nvcompBatchedGdeflateDecompressDefaultOpts,
            cuda_stream
        );
        break;
    case SpillCompressionAlgo::NONE:
        RAPIDSMPF_FAIL("SpillCompressionAlgo::NONE cannot be used for (de)compression");
    }
    RAPIDSMPF_EXPECTS(ret != nullptr, "unknown SpillCompressionAlgo");

    // Hand out the pre-allocated `scratch` (see `Scratch`). `scratch` outlives the
    // manager (both are locals of the enclosing call, `scratch` declared first), and
    // the manager's deallocation is enqueued on the same stream, so capturing by
    // reference / non-owning value is safe. CCCL 3 resource API (stream-first
    // `allocate`/`deallocate`), as used by `HostBuffer` in this code base.
    ret->set_scratch_allocators(
        [&scratch, mr, stream](std::size_t nbytes) mutable -> void* {
            if (!scratch.handed_out && nbytes <= scratch.buffer.size()) {
                scratch.handed_out = true;
                return scratch.buffer.data();
            }
            return mr.allocate(stream, nbytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
        },
        [&scratch, mr, stream](void* ptr, std::size_t nbytes) mutable {
            if (ptr == scratch.buffer.data()) {
                return;  // freed stream-ordered when `scratch` goes out of scope
            }
            mr.deallocate(stream, ptr, nbytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
        }
    );
    return ret;
}

}  // namespace

std::pair<rmm::device_buffer, std::size_t> spill_compress(
    SpillCompressionAlgo algo,
    std::byte const* src,
    std::size_t size,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr
) {
    RAPIDSMPF_EXPECTS(size > 0, "cannot compress an empty buffer", std::invalid_argument);
    // Everything nvCOMP needs is allocated here, before any nvCOMP call, so a full
    // device shows up as a clean std::bad_alloc (see `Scratch`).
    Scratch scratch{scratch_estimate(algo, size, /* compress = */ true), stream, mr};
    auto manager = make_manager(algo, stream, mr, scratch);
    nvcomp::CompressionConfig const comp_config = manager->configure_compression(size);
    rmm::device_buffer comp{comp_config.max_compressed_buffer_size, stream, mr};
    manager->compress(
        reinterpret_cast<std::uint8_t const*>(src),
        static_cast<std::uint8_t*>(comp.data()),
        comp_config
    );
    // Reads the compressed size from the device-side header; this synchronizes
    // `stream`, which also guarantees the compression kernels have finished.
    std::size_t const comp_size = manager->get_compressed_output_size(
        static_cast<std::uint8_t const*>(comp.data())
    );
    RAPIDSMPF_EXPECTS(
        comp_size > 0 && comp_size <= comp.size(),
        "nvCOMP reported an invalid compressed size",
        std::runtime_error
    );
    return {std::move(comp), comp_size};
}

void spill_decompress(
    SpillCompressionAlgo algo,
    std::byte const* comp,
    std::size_t comp_size,
    std::byte* dst,
    std::size_t dst_size,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr
) {
    RAPIDSMPF_EXPECTS(
        comp_size > 0, "cannot decompress an empty buffer", std::invalid_argument
    );
    Scratch scratch{scratch_estimate(algo, dst_size, /* compress = */ false), stream, mr};
    auto manager = make_manager(algo, stream, mr, scratch);
    // Reads the header from device memory; this synchronizes `stream`.
    nvcomp::DecompressionConfig const decomp_config =
        manager->configure_decompression(reinterpret_cast<std::uint8_t const*>(comp));
    RAPIDSMPF_EXPECTS(
        decomp_config.decomp_data_size == dst_size,
        "compressed header says " + format_nbytes(decomp_config.decomp_data_size)
            + " but the buffer's logical size is " + format_nbytes(dst_size),
        std::runtime_error
    );
    manager->decompress(
        reinterpret_cast<std::uint8_t*>(dst),
        reinterpret_cast<std::uint8_t const*>(comp),
        decomp_config
    );
    // NOTE: the per-call nvcompStatus_t (`decomp_config.get_status()`) is only valid
    // after the stream has been synchronized; we deliberately do not sync here.
}

}  // namespace detail

}  // namespace rapidsmpf
