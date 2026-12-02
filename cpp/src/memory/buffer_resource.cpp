/**
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <rapidsmpf/config.hpp>
#include <rapidsmpf/cuda_stream.hpp>
#include <rapidsmpf/disk/disk_buffer.hpp>
#include <rapidsmpf/disk/disk_resource.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/cuda_memcpy_async.hpp>
#include <rapidsmpf/memory/host_buffer.hpp>
#include <rapidsmpf/memory/host_memory_resource.hpp>
#include <rapidsmpf/memory/resource_types.hpp>
#include <rapidsmpf/memory/spill_compression.hpp>
#include <rapidsmpf/stream_ordered_timing.hpp>
#include <rapidsmpf/utils/misc.hpp>
#include <rapidsmpf/utils/string.hpp>

namespace rapidsmpf {

BufferResource::BufferResource(
    cuda::mr::any_resource<cuda::mr::device_accessible> device_mr,
    std::optional<PinnedMemoryResource> pinned_mr,
    std::unordered_map<MemoryType, std::int64_t> memory_limits,
    std::optional<Duration> periodic_spill_check,
    std::shared_ptr<StreamPool> stream_pool,
    std::shared_ptr<Statistics> statistics,
    std::shared_ptr<DiskResource> disk_resource,
    Duration memory_reserve_timeout,
    AllowOverbooking allow_overbooking_by_default,
    std::size_t max_reservation_events,
    SpillCompressionSettings spill_compression
)
    : owning_mr_{std::move(device_mr)},
      pinned_mr_{std::move(pinned_mr)},
      host_mr_{},
      disk_resource_{std::move(disk_resource)},
      stream_pool_{std::move(stream_pool)},
      spill_manager_{this, periodic_spill_check},
      statistics_{std::move(statistics)},
      memory_reserve_timeout_{memory_reserve_timeout},
      allow_overbooking_by_default_{allow_overbooking_by_default},
      max_reservation_events_{max_reservation_events},
      spill_compression_{spill_compression} {
    // Default every limit to unlimited, then apply caller overrides.
    for (auto& limit : memory_limits_) {
        limit.store(std::numeric_limits<std::int64_t>::max(), std::memory_order_relaxed);
    }
    for (auto const& [mem_type, limit] : memory_limits) {
        memory_limits_[static_cast<std::size_t>(mem_type)].store(
            limit, std::memory_order_relaxed
        );
    }
    RAPIDSMPF_EXPECTS(stream_pool_ != nullptr, "the stream pool pointer cannot be NULL");
    RAPIDSMPF_EXPECTS(statistics_ != nullptr, "the statistics pointer cannot be NULL");
}

std::shared_ptr<BufferResource> BufferResource::create(
    cuda::mr::any_resource<cuda::mr::device_accessible> device_mr,
    std::optional<PinnedPoolProperties> pinned_pool_properties,
    std::unordered_map<MemoryType, std::int64_t> memory_limits,
    std::optional<Duration> periodic_spill_check,
    std::shared_ptr<StreamPool> stream_pool,
    std::shared_ptr<Statistics> statistics,
    std::optional<std::filesystem::path> spill_directory,
    Duration memory_reserve_timeout,
    AllowOverbooking allow_overbooking_by_default,
    std::size_t max_reservation_events,
    std::optional<SpillCompressionSettings> spill_compression
) {
    std::optional<PinnedMemoryResource> pinned_mr;
    if (pinned_pool_properties.has_value()) {
        RAPIDSMPF_EXPECTS(
            is_pinned_memory_resources_supported(),
            "pinned host memory was requested (via `PinnedPoolProperties`) but is not "
            "supported on this system. "
            "CUDA " RAPIDSMPF_PINNED_MEM_RES_MIN_CUDA_VERSION_STR
            " is one of the requirements, but additional platform or driver constraints "
            "may apply. Pass `PinnedMemoryDisabled` to disable pinned host memory.",
            std::runtime_error
        );
        RAPIDSMPF_EXPECTS(
            !pinned_pool_properties->max_pool_size.has_value()
                || *pinned_pool_properties->max_pool_size > 0,
            "PinnedPoolProperties::max_pool_size must be greater than zero",
            std::invalid_argument
        );
        pinned_mr = PinnedMemoryResource{*pinned_pool_properties};
    }

    std::shared_ptr<DiskResource> disk_res;
    if (spill_directory.has_value()) {
        disk_res.reset(new DiskResource{*spill_directory / std::to_string(::getpid())});
    }
    std::shared_ptr<BufferResource> br{new BufferResource{
        std::move(device_mr),
        std::move(pinned_mr),
        std::move(memory_limits),
        periodic_spill_check,
        std::move(stream_pool),
        std::move(statistics),
        std::move(disk_res),
        memory_reserve_timeout,
        allow_overbooking_by_default,
        max_reservation_events,
        // EXPERIMENT-ONLY: without explicit settings, fall back to the process
        // environment so that buffer resources constructed from Python (which never
        // goes through the C++ `from_options()`) also honour the experiment's
        // `RAPIDSMPF_SPILL_COMPRESSION*` variables. Yields "disabled" when unset.
        spill_compression.has_value() ? *spill_compression
                                      : spill_compression_settings_from_env()
    }};

    // Install the back-reference on the owned resources *after* construction so
    // that `weak_from_this()` is valid. Each resource holds only a `weak_ptr`,
    // avoiding a reference cycle. When downstream code promotes a non-owning
    // `resource_ref` returned by `device_mr()`/`host_mr()`/`pinned_mr()` to an
    // owning `cuda::mr::any_resource`, the copy promotes the weak reference to a
    // strong one and keeps this `BufferResource` alive.
    auto const weak = br->weak_from_this();
    br->owning_mr_.set_backref(weak);
    br->host_mr_.set_backref(weak);
    if (br->disk_resource_ != nullptr) {
        br->disk_resource_->set_backref(weak);
    }
    if (br->pinned_mr_.has_value()) {
        br->pinned_mr_->set_backref(weak);
    }
    return br;
}

std::shared_ptr<BufferResource> BufferResource::from_options(
    cuda::mr::any_resource<cuda::mr::device_accessible> mr,
    config::Options options,
    std::shared_ptr<Statistics> statistics
) {
    auto pinned_pool_properties = pinned_pool_properties_from_options(options);
    auto memory_limits = memory_limits_from_options(options, pinned_pool_properties);
    return create(
        std::move(mr),
        std::move(pinned_pool_properties),
        std::move(memory_limits),
        periodic_spill_check_from_options(options),
        stream_pool_from_options(options),
        std::move(statistics),
        spill_dir_from_options(options),
        memory_reserve_timeout_from_options(options),
        allow_overbooking_by_default_from_options(options),
        max_reservation_events_from_options(options),
        spill_compression_settings_from_options(options)
    );
}

bool BufferResource::is_reservable(MemoryType mem_type) const noexcept {
    switch (mem_type) {
    case MemoryType::DEVICE:
    case MemoryType::HOST:
        return true;
    case MemoryType::PINNED_HOST:
        return pinned_mr_.has_value();
    case MemoryType::DISK:
        return disk_resource_ != nullptr;
    }
    return false;
}

std::int64_t BufferResource::memory_available(MemoryType mem_type) const noexcept {
    std::int64_t const limit = memory_limits_[static_cast<std::size_t>(mem_type)].load(
        std::memory_order_acquire
    );
    switch (mem_type) {
    case MemoryType::DEVICE:
        return limit - owning_mr_.current_allocated();
    case MemoryType::PINNED_HOST:
        if (!pinned_mr_.has_value()) {
            return 0;
        } else {
            return limit - pinned_mr_->current_allocated();
        }
    case MemoryType::HOST:
        return limit - host_mr_.current_allocated();
    case MemoryType::DISK:
        return disk_resource_ != nullptr ? limit : 0;
    }
    return std::numeric_limits<std::int64_t>::max();
}

std::int64_t BufferResource::memory_limit(MemoryType mem_type) const noexcept {
    return memory_limits_[static_cast<std::size_t>(mem_type)].load(
        std::memory_order_acquire
    );
}

void BufferResource::set_memory_limit(MemoryType mem_type, std::int64_t limit) noexcept {
    memory_limits_[static_cast<std::size_t>(mem_type)].store(
        limit, std::memory_order_release
    );
}

rmm::device_async_resource_ref BufferResource::device_mr() noexcept {
    return rmm::device_async_resource_ref{owning_mr_};
}

RmmResourceAdaptor& BufferResource::device_mr_adaptor() noexcept {
    return owning_mr_;
}

rmm::host_async_resource_ref BufferResource::host_mr() noexcept {
    return host_mr_;
}

HostMemoryResource& BufferResource::host_mr_adaptor() noexcept {
    return host_mr_;
}

rmm::host_device_async_resource_ref BufferResource::pinned_mr() {
    RAPIDSMPF_EXPECTS(
        pinned_mr_, "no pinned memory resource is available", std::invalid_argument
    );
    return *pinned_mr_;
}

std::optional<PinnedMemoryResource> BufferResource::try_pinned_mr() const {
    // Returning by value copies the back-referenced `PinnedMemoryResource`, so the
    // returned handle (and any copy of it) keeps this `BufferResource` alive.
    return pinned_mr_;
}

std::int64_t BufferResource::memory_available_for_reservation(MemoryType mem_type) const {
    // Sample availability before taking the lock, matching `reserve()`.
    std::int64_t const available = memory_available(mem_type);
    std::lock_guard<std::mutex> lock(mutex_);
    return available - safe_cast<std::int64_t>(memory_reserved_[mem_type]);
}

PerMemoryType<std::int64_t> BufferResource::memory_available_for_reservation() const {
    // Sample availability before taking the lock, matching `reserve()`.
    PerMemoryType<std::int64_t> ret;
    for (auto mem_type : MEMORY_TYPES) {
        ret[mem_type] = memory_available(mem_type);
    }
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto mem_type : MEMORY_TYPES) {
        ret[mem_type] -= safe_cast<std::int64_t>(memory_reserved_[mem_type]);
    }
    return ret;
}

std::pair<MemoryReservation, std::size_t> BufferResource::reserve(
    MemoryType mem_type,
    std::size_t size,
    AllowOverbooking allow_overbooking,
    ReservationContext reservation_context
) {
    RAPIDSMPF_EXPECTS(
        mem_type != MemoryType::DISK || disk_resource_ != nullptr,
        "disk memory was requested but no disk resource is available",
        std::invalid_argument
    );
    RAPIDSMPF_EXPECTS(
        mem_type != MemoryType::PINNED_HOST || pinned_mr_.has_value(),
        "pinned memory resource is not available",
        std::invalid_argument
    );

    std::int64_t const available = memory_available(mem_type);
    std::size_t overbooking;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        std::size_t& reserved = memory_reserved_[mem_type];
        // Calculate the available memory after the memory has been reserved.
        std::int64_t headroom =
            available
            - (safe_cast<std::int64_t>(reserved) + safe_cast<std::int64_t>(size));
        overbooking = headroom < 0 ? safe_cast<std::size_t>(std::abs(headroom)) : 0;
        if (overbooking > 0 && allow_overbooking == AllowOverbooking::NO) {
            return {
                MemoryReservation(mem_type, this, 0, reservation_context), overbooking
            };
        }
        reserved += size;
    }
    MemoryReservation reservation(mem_type, this, size, reservation_context);
    if (size > 0) {
        reservation.observed_session_ = record_reservation_event(
            reservation_context, mem_type, safe_cast<std::int64_t>(size)
        );
    }
    return {std::move(reservation), overbooking};
}

MemoryReservation BufferResource::reserve_device_memory_and_spill(
    std::size_t size,
    AllowOverbooking allow_overbooking,
    ReservationContext reservation_context
) {
    auto [reservation, total_overbooking] =
        reserve(MemoryType::DEVICE, size, AllowOverbooking::YES, reservation_context);

    if (total_overbooking > 0) {
        // `reserve()` reports the total overbooking, other callers' included, so
        // clamp to `size` for the part this reservation added.
        auto const own_overbooking = std::min(size, total_overbooking);
        // With a headroom of zero, `deficit` is the overbooking still outstanding
        // once the spill lock is held. All of it is spilled, but this call is judged
        // only on its own share.
        auto const [deficit, spilled] = spill_manager_.spill_to_make_headroom();
        RAPIDSMPF_EXPECTS(
            allow_overbooking == AllowOverbooking::YES
                || spilled >= std::min(own_overbooking, deficit),
            "failed to spill enough memory (reserved: " + format_nbytes(size)
                + ", overbooking: " + format_nbytes(own_overbooking)
                + ", spilled: " + format_nbytes(spilled) + ")",
            rapidsmpf::reservation_error
        );
    }
    return std::move(reservation);
}

std::size_t BufferResource::release(MemoryReservation& reservation, std::size_t size) {
    std::size_t remaining;
    auto const observed_session = reservation.observed_session_;
    {
        std::lock_guard const lock(mutex_);
        RAPIDSMPF_EXPECTS(
            size <= reservation.size_,
            "MemoryReservation(" + format_nbytes(reservation.size_)
                + ") isn't big enough (" + format_nbytes(size) + ")",
            rapidsmpf::reservation_error
        );
        std::size_t& reserved = memory_reserved_[reservation.mem_type_];
        RAPIDSMPF_EXPECTS(reserved >= size, "corrupted reservation stat");
        reserved -= size;
        remaining = reservation.size_ -= size;
    }
    if (size > 0 && observed_session != 0) {
        record_reservation_event(
            reservation.reservation_context_,
            reservation.mem_type_,
            -safe_cast<std::int64_t>(size),
            observed_session
        );
    }
    return remaining;
}

std::unique_ptr<Buffer> BufferResource::make_buffer(
    std::size_t size, cuda::stream_ref stream, MemoryReservation& reservation
) {
    RAPIDSMPF_EXPECTS(
        stream != cuda::invalid_stream, "stream must be valid", std::invalid_argument
    );
    auto ret = allocate(size, stream, reservation.mem_type_);
    release(reservation, size);
    return ret;
}

std::unique_ptr<Buffer> BufferResource::allocate(
    std::size_t size, cuda::stream_ref stream, MemoryType mem_type
) {
    // A disk buffer is created with mkstemp, which never touches the stream, so a
    // stream-ordered timing would measure stream backlog rather than the creation.
    StreamOrderedTiming timing{
        stream, mem_type == MemoryType::DISK ? Statistics::disabled() : statistics_
    };
    std::unique_ptr<Buffer> ret;
    switch (mem_type) {
    case MemoryType::HOST:
        ret = std::unique_ptr<Buffer>(new Buffer(
            std::make_unique<HostBuffer>(size, stream, host_mr()),
            stream,
            MemoryType::HOST
        ));
        break;
    case MemoryType::PINNED_HOST:
        ret = std::unique_ptr<Buffer>(new Buffer(
            std::make_unique<HostBuffer>(size, stream, pinned_mr()),
            stream,
            MemoryType::PINNED_HOST
        ));
        break;
    case MemoryType::DEVICE:
        ret = std::unique_ptr<Buffer>(new Buffer(
            std::make_unique<rmm::device_buffer>(size, stream, device_mr()),
            MemoryType::DEVICE
        ));
        break;
    case MemoryType::DISK:
        ret = std::unique_ptr<Buffer>(
            new Buffer(std::make_unique<DiskBuffer>(disk_resource_, size, stream), stream)
        );
        break;
    default:
        RAPIDSMPF_FAIL("MemoryType: unknown");
    }
    // This records the physical allocation even if a later copy into the buffer fails
    // and immediately frees it. Allocation statistics describe resource activity, not
    // only buffers that reach their caller.
    statistics_->record_alloc(mem_type, size, std::move(timing));
    return ret;
}

std::unique_ptr<Buffer> BufferResource::make_buffer(
    cuda::stream_ref stream, MemoryReservation&& reservation
) {
    return make_buffer(reservation.size(), stream, reservation);
}

std::unique_ptr<Buffer> BufferResource::move(
    std::unique_ptr<rmm::device_buffer> data,
    cuda::stream_ref stream,
    std::shared_ptr<SpillTrackToken> spill_token
) {
    RAPIDSMPF_EXPECTS(
        stream != cuda::invalid_stream, "stream must be valid", std::invalid_argument
    );
    RAPIDSMPF_EXPECTS(
        spill_token == nullptr || is_host_accessible(data->memory_resource()),
        "a spill token cannot be attached to device memory",
        std::invalid_argument
    );
    // An empty buffer owns no memory, so there is no work to join. This also covers
    // default-constructed RMM buffers, which have no stream.
    if (data->capacity() > 0) {
        cuda_stream_join(stream, data->stream());
    }
    data->set_stream(stream);

    if (is_host_accessible(data->memory_resource())) {
        auto pinned_host_buffer = std::make_unique<HostBuffer>(
            HostBuffer::from_rmm_device_buffer(std::move(data), stream)
        );
        auto ret = std::unique_ptr<Buffer>(
            new Buffer(std::move(pinned_host_buffer), stream, MemoryType::PINNED_HOST)
        );
        ret->spill_track_token_ = std::move(spill_token);
        return ret;
    }
    return std::unique_ptr<Buffer>(new Buffer(std::move(data), MemoryType::DEVICE));
}

std::unique_ptr<Buffer> BufferResource::move(
    std::unique_ptr<Buffer>&& buffer, MemoryReservation& reservation
) {
    return move_impl(std::move(buffer), reservation, /* allow_compression = */ true);
}

std::unique_ptr<Buffer> BufferResource::make_compressed_host_buffer(
    MemoryType mem_type,
    std::size_t logical_size,
    std::size_t storage_size,
    SpillCompressionAlgo algo,
    cuda::stream_ref stream
) {
    StreamOrderedTiming timing{stream, statistics_};
    std::unique_ptr<HostBuffer> storage;
    switch (mem_type) {
    case MemoryType::HOST:
        storage = std::make_unique<HostBuffer>(storage_size, stream, host_mr());
        break;
    case MemoryType::PINNED_HOST:
        storage = std::make_unique<HostBuffer>(storage_size, stream, pinned_mr());
        break;
    default:
        RAPIDSMPF_FAIL("compressed buffers must be HOST, PINNED_HOST or DISK");
    }
    auto ret = std::unique_ptr<Buffer>(
        new Buffer(std::move(storage), stream, mem_type, logical_size, algo)
    );
    statistics_->record_alloc(mem_type, storage_size, std::move(timing));
    return ret;
}

std::unique_ptr<Buffer> BufferResource::make_compressed_disk_buffer(
    std::size_t logical_size,
    std::size_t storage_size,
    SpillCompressionAlgo algo,
    cuda::stream_ref stream
) {
    RAPIDSMPF_EXPECTS(disk_resource_ != nullptr, "no disk resource is available");
    auto ret = std::unique_ptr<Buffer>(new Buffer(
        std::make_unique<DiskBuffer>(disk_resource_, logical_size, stream),
        stream,
        storage_size,
        algo
    ));
    return ret;
}

namespace {

/**
 * @brief Layout of a compressed spill's storage (EXPERIMENTAL spill compression).
 *
 * `[n_windows u64][window u64][comp_size u64 × n_windows][window 0]...[window n-1]`
 * All integers are little-endian host order (storage never leaves the node).
 */
struct CompressedHeader {
    std::size_t window{0};
    std::vector<std::uint64_t> comp_sizes;

    static constexpr std::size_t fixed_bytes() {
        return 2 * sizeof(std::uint64_t);
    }

    static constexpr std::size_t bytes(std::size_t n_windows) {
        return fixed_bytes() + n_windows * sizeof(std::uint64_t);
    }

    static std::size_t peek_n_windows(std::byte const* data) {
        std::uint64_t n{};
        std::memcpy(&n, data, sizeof(n));
        RAPIDSMPF_EXPECTS(
            n > 0 && n < (std::uint64_t{1} << 32),
            "corrupt compressed spill header (window count)",
            std::runtime_error
        );
        return static_cast<std::size_t>(n);
    }

    [[nodiscard]] std::size_t payload_bytes() const {
        return std::accumulate(comp_sizes.begin(), comp_sizes.end(), std::size_t{0});
    }

    /// True when `n_windows` windows of `window` bytes exactly cover `logical_size`.
    [[nodiscard]] bool covers(std::size_t logical_size) const {
        auto const n = comp_sizes.size();
        return window > 0 && n > 0 && (n - 1) * window < logical_size
               && logical_size <= n * window;
    }

    [[nodiscard]] std::vector<std::byte> serialize() const {
        std::vector<std::byte> ret(bytes(comp_sizes.size()));
        std::uint64_t const n = comp_sizes.size();
        std::uint64_t const w = window;
        std::memcpy(ret.data(), &n, sizeof(n));
        std::memcpy(ret.data() + sizeof(n), &w, sizeof(w));
        std::memcpy(
            ret.data() + fixed_bytes(),
            comp_sizes.data(),
            comp_sizes.size() * sizeof(std::uint64_t)
        );
        return ret;
    }

    static CompressedHeader deserialize(std::byte const* data, std::size_t size) {
        RAPIDSMPF_EXPECTS(
            size >= fixed_bytes(), "compressed spill header truncated", std::runtime_error
        );
        auto const n = peek_n_windows(data);
        RAPIDSMPF_EXPECTS(
            size >= bytes(n), "compressed spill header truncated", std::runtime_error
        );
        CompressedHeader ret;
        std::uint64_t w{};
        std::memcpy(&w, data + sizeof(std::uint64_t), sizeof(w));
        ret.window = static_cast<std::size_t>(w);
        ret.comp_sizes.resize(n);
        std::memcpy(
            ret.comp_sizes.data(), data + fixed_bytes(), n * sizeof(std::uint64_t)
        );
        return ret;
    }
};

}  // namespace

std::unique_ptr<Buffer> BufferResource::move_compressed(
    Buffer& buffer, MemoryType to, bool allow_compression, std::size_t& consumed
) {
    auto const& cfg = spill_compression_;
    auto const from = buffer.mem_type();
    auto const stream = buffer.stream();
    auto const nbytes = buffer.size;

    if (!buffer.is_compressed()) {
        // (a) Raw source: only DEVICE -> {HOST, PINNED_HOST, DISK} may compress.
        if (!allow_compression || !cfg.enabled || from != MemoryType::DEVICE
            || nbytes == 0 || nbytes < cfg.min_bytes)
        {
            return nullptr;
        }
        // The buffer is compressed in independent windows so the device scratch
        // (one window's compressed output plus nvCOMP scratch) is bounded. Each
        // window's compressed bytes are staged in pageable host memory; the final
        // storage is `[header][window 0][window 1]...` (see `CompressedHeader`).
        auto const t0 = Clock::now();
        auto const window = std::min(cfg.window_bytes, nbytes);
        auto const n_windows = (nbytes + window - 1) / window;
        auto const threshold =
            static_cast<std::size_t>(cfg.max_ratio * static_cast<double>(nbytes));
        std::vector<std::vector<std::byte>> staged(n_windows);
        std::vector<std::uint64_t> comp_sizes(n_windows);
        std::size_t comp_total = 0;
        try {
            for (std::size_t i = 0; i < n_windows; ++i) {
                auto const off = i * window;
                auto const len = std::min(window, nbytes - off);
                // `spill_compress` synchronizes `stream` once (to read the compressed
                // size), so the compressed bytes are complete when it returns.
                auto [comp, comp_size] = detail::spill_compress(
                    cfg.algo, buffer.data() + off, len, stream, device_mr()
                );
                comp_total += comp_size;
                comp_sizes[i] = comp_size;
                // Give up early on incompressible data: the first window is a sample
                // of the whole, and the running total can never come back under the
                // threshold.
                bool const first_window_poor =
                    i == 0
                    && static_cast<double>(comp_size)
                           >= cfg.max_ratio * static_cast<double>(len);
                if (first_window_poor || comp_total >= threshold) {
                    statistics_->add_duration_stat(
                        "spill-compress-time", Clock::now() - t0
                    );
                    statistics_->add_bytes_stat("spill-compress-bytes-skipped", nbytes);
                    return nullptr;  // `comp` is freed stream-ordered on `stream`.
                }
                staged[i].resize(comp_size);
                // Device -> pageable host is synchronous for the host; the sync also
                // lets `comp` go out of scope before the next window is allocated.
                RAPIDSMPF_CUDA_TRY(
                    cuda_memcpy_async(staged[i].data(), comp.data(), comp_size, stream)
                );
                stream.sync();
            }
        } catch (std::bad_alloc const&) {
            // Device (nvCOMP output/scratch) or host (staging) allocation failed.
            // Spills run when memory is scarce, so this is expected now and then:
            // fall back to the raw copy instead of failing the spill.
            statistics_->add_duration_stat("spill-compress-time", Clock::now() - t0);
            statistics_->add_bytes_stat("spill-compress-oom-fallback", nbytes);
            return nullptr;
        }
        auto const header = CompressedHeader{window, comp_sizes}.serialize();
        auto const storage_size = header.size() + comp_total;
        if (storage_size >= nbytes) {
            // With the header the stored form is not smaller (tiny buffers only): the
            // reservation covers the logical size, so store it raw.
            statistics_->add_duration_stat("spill-compress-time", Clock::now() - t0);
            statistics_->add_bytes_stat("spill-compress-bytes-skipped", nbytes);
            return nullptr;
        }
        statistics_->add_duration_stat("spill-compress-time", Clock::now() - t0);
        statistics_->add_bytes_stat("spill-compress-bytes-in", nbytes);
        statistics_->add_bytes_stat("spill-compress-bytes-out", storage_size);

        std::unique_ptr<Buffer> ret;
        if (to == MemoryType::DISK) {
            ret = make_compressed_disk_buffer(nbytes, storage_size, cfg.algo, stream);
            auto const& disk_dst = *ret->get_storage<Buffer::DiskBufferT>();
            auto disk = disk_dst.disk_resource();
            auto write_at = [&](void const* src, std::size_t len, std::size_t offset) {
                auto const transferred = disk->write(
                    disk_dst.path(), src, len, stream, static_cast<std::ptrdiff_t>(offset)
                );
                RAPIDSMPF_EXPECTS(
                    transferred == len,
                    "disk write transferred " + format_nbytes(transferred) + " of "
                        + format_nbytes(len),
                    std::runtime_error
                );
            };
            write_at(header.data(), header.size(), 0);
            std::size_t offset = header.size();
            for (std::size_t i = 0; i < n_windows; ++i) {
                write_at(staged[i].data(), staged[i].size(), offset);
                offset += staged[i].size();
            }
            ret->record_write_event();
        } else {
            ret = make_compressed_host_buffer(to, nbytes, storage_size, cfg.algo, stream);
            ret->write_access([&](std::byte* dst, cuda::stream_ref s) {
                // Plain host memcpy: `cuda_memcpy_async` reads its source in stream
                // order, which would outlive `header`/`staged` (locals of this
                // function). The destination is host memory whose allocation may be
                // stream-ordered (pinned pool), so wait for the stream first.
                s.sync();
                std::memcpy(dst, header.data(), header.size());
                std::size_t offset = header.size();
                for (std::size_t i = 0; i < n_windows; ++i) {
                    std::memcpy(dst + offset, staged[i].data(), staged[i].size());
                    offset += staged[i].size();
                }
            });
        }
        // The source has been read completely (every window was synchronized), so the
        // caller may release it.
        consumed = storage_size;
        return ret;
    }

    // (b) Compressed source.
    auto const algo = buffer.compression_algo();
    auto const storage_size = buffer.storage_size();
    RAPIDSMPF_EXPECTS(
        from != MemoryType::DEVICE, "a DEVICE buffer can never be compressed"
    );

    if (to == MemoryType::DEVICE) {
        // Decompress window by window: stage one window's compressed bytes in a
        // temporary device buffer and decompress it into its slice of the final buffer
        // (allocated at the logical size, which is what the reservation was made for).
        auto ret = allocate(nbytes, stream, MemoryType::DEVICE);
        buffer.latest_write_event().stream_wait(stream);
        bool const from_disk = from == MemoryType::DISK;
        DiskBuffer const* disk_src =
            from_disk ? buffer.get_storage<Buffer::DiskBufferT>().get() : nullptr;
        // Read `len` stored bytes at `offset` into `dst` (host or device pointer).
        auto read_at =
            [&](void* dst, std::size_t len, std::size_t offset, cuda::stream_ref s) {
                if (from_disk) {
                    auto const transferred = disk_src->disk_resource()->read(
                        disk_src->path(), dst, len, s, static_cast<std::ptrdiff_t>(offset)
                    );
                    RAPIDSMPF_EXPECTS(
                        transferred == len,
                        "disk read transferred " + format_nbytes(transferred) + " of "
                            + format_nbytes(len),
                        std::runtime_error
                    );
                } else {
                    RAPIDSMPF_CUDA_TRY(
                        cuda_memcpy_async(dst, buffer.data() + offset, len, s)
                    );
                }
            };
        auto const t0 = Clock::now();
        // Header: fixed part first, then the per-window sizes.
        // Header into host memory. `read_at` is stream-ordered (disk) or a plain
        // memcpy (host), so sync before parsing.
        auto read_header_bytes =
            [&](std::byte* dst, std::size_t len, std::size_t offset) {
                if (from_disk) {
                    read_at(dst, len, offset, stream);
                    stream.sync();
                } else {
                    stream.sync();  // the source's writes were waited for on `stream`
                    std::memcpy(dst, buffer.data() + offset, len);
                }
            };
        std::vector<std::byte> hdr(CompressedHeader::fixed_bytes());
        read_header_bytes(hdr.data(), hdr.size(), 0);
        auto const n_windows = CompressedHeader::peek_n_windows(hdr.data());
        hdr.resize(CompressedHeader::bytes(n_windows));
        read_header_bytes(
            hdr.data() + CompressedHeader::fixed_bytes(),
            hdr.size() - CompressedHeader::fixed_bytes(),
            CompressedHeader::fixed_bytes()
        );
        auto const header = CompressedHeader::deserialize(hdr.data(), hdr.size());
        RAPIDSMPF_EXPECTS(
            header.covers(nbytes)
                && header.bytes(n_windows) + header.payload_bytes() == storage_size,
            "compressed spill header does not match the buffer (" + format_nbytes(nbytes)
                + " logical, " + format_nbytes(storage_size) + " stored)",
            std::runtime_error
        );
        ret->write_access([&](std::byte* dst, cuda::stream_ref s) {
            std::size_t offset = header.bytes(n_windows);
            for (std::size_t i = 0; i < n_windows; ++i) {
                auto const comp_size = header.comp_sizes[i];
                auto const out_off = i * header.window;
                auto const out_len = std::min(header.window, nbytes - out_off);
                rmm::device_buffer comp{comp_size, s, device_mr()};
                read_at(comp.data(), comp_size, offset, s);
                detail::spill_decompress(
                    algo,
                    static_cast<std::byte const*>(comp.data()),
                    comp_size,
                    dst + out_off,
                    out_len,
                    s,
                    device_mr()
                );
                offset += comp_size;
                // `comp` is freed stream-ordered on `s`, after the decompression.
            }
        });
        statistics_->add_duration_stat("spill-decompress-time", Clock::now() - t0);
        statistics_->add_bytes_stat("spill-decompress-bytes-out", nbytes);
        // The host source is freed stream-ordered (or after a stream sync for pageable
        // memory) and the disk reads have completed, so the caller may release it.
        consumed = nbytes;
        return ret;
    }

    if (to == MemoryType::DISK) {
        // {HOST, PINNED_HOST} compressed -> DISK: write the stored bytes as-is.
        auto ret = make_compressed_disk_buffer(nbytes, storage_size, algo, stream);
        auto const& disk_dst = *ret->get_storage<Buffer::DiskBufferT>();
        buffer.latest_write_event().stream_wait(stream);
        auto const transferred = disk_dst.disk_resource()->write(
            disk_dst.path(), buffer.data(), storage_size, stream
        );
        RAPIDSMPF_EXPECTS(
            transferred == storage_size,
            "disk write transferred " + format_nbytes(transferred) + " of "
                + format_nbytes(storage_size),
            std::runtime_error
        );
        ret->record_write_event();
        consumed = storage_size;
        return ret;
    }

    // -> {HOST, PINNED_HOST}, from DISK or the other host type: copy stored bytes as-is.
    auto ret = make_compressed_host_buffer(to, nbytes, storage_size, algo, stream);
    buffer.latest_write_event().stream_wait(stream);
    if (from == MemoryType::DISK) {
        auto const& disk_src = *buffer.get_storage<Buffer::DiskBufferT>();
        ret->write_access([&](std::byte* dst, cuda::stream_ref s) {
            auto const transferred =
                disk_src.disk_resource()->read(disk_src.path(), dst, storage_size, s);
            RAPIDSMPF_EXPECTS(
                transferred == storage_size,
                "disk read transferred " + format_nbytes(transferred) + " of "
                    + format_nbytes(storage_size),
                std::runtime_error
            );
        });
    } else {
        ret->write_access([&](std::byte* dst, cuda::stream_ref s) {
            RAPIDSMPF_CUDA_TRY(cuda_memcpy_async(dst, buffer.data(), storage_size, s));
        });
    }
    consumed = storage_size;
    return ret;
}

std::unique_ptr<Buffer> BufferResource::move_impl(
    std::unique_ptr<Buffer>&& buffer,
    MemoryReservation& reservation,
    bool allow_compression
) {
    if (reservation.mem_type_ == buffer->mem_type()) {
        return std::move(buffer);
    }
    auto const nbytes = buffer->size;
    // An empty buffer holds no capacity, so relocating it is not a spill.
    bool const tracked = nbytes > 0;
    auto const from = buffer->mem_type();
    auto const to = reservation.mem_type_;

    // Allocate and copy before touching `buffer` or consuming `reservation`, so that if
    // either throws (e.g. the target memory type is exhausted), the caller still owns
    // the unchanged source and reservation. Until the reservation is released, the new
    // buffer is counted twice (allocated and reserved), which errs on the safe side.
    // A compressed buffer that stays compressed only needs room for its stored bytes.
    auto const needed = buffer->is_compressed() && to != MemoryType::DEVICE
                            ? buffer->storage_size()
                            : nbytes;
    RAPIDSMPF_EXPECTS(
        needed <= reservation.size_,
        "MemoryReservation(" + format_nbytes(reservation.size_) + ") isn't big enough ("
            + format_nbytes(needed) + ")",
        rapidsmpf::reservation_error
    );
    // EXPERIMENTAL spill compression. Returns nullptr when the raw path applies, and
    // like the raw path neither consumes `buffer` nor touches `reservation`.
    std::size_t consumed = nbytes;
    auto ret = move_compressed(*buffer, to, allow_compression, consumed);
    if (ret == nullptr) {
        consumed = nbytes;
        ret = allocate(nbytes, buffer->stream(), to);
        buffer_copy(statistics_, *ret, *buffer, nbytes);
    }

    // Prepare everything else that can throw before the commit below. Opens the spill:
    // the token of the new buffer, if the source is device memory that is about to be
    // freed. Not opened while disabled, since enabling later would close an interval
    // whose start was never observed.
    std::shared_ptr<SpillTrackToken> opened_token;
    if (from == MemoryType::DEVICE && tracked && statistics_->enabled()) {
        opened_token = std::make_shared<SpillTrackToken>();
    }

    // Commit. `release()` only throws on a broken reservation contract, checked above,
    // and before it changes anything. Nothing after it throws. Releasing the source gives
    // its capacity back. The copy, or every compressed window, has been read from the
    // source by now (see `buffer_copy` and `move_compressed`), so destroying it here is
    // safe.
    release(reservation, consumed);
    auto source_token = std::move(buffer->spill_track_token_);
    buffer.reset();
    bool const closes_spill =
        tracked && reservation.mem_type_ == MemoryType::DEVICE && source_token != nullptr;
    if (from == MemoryType::DEVICE) {
        ret->spill_track_token_ = std::move(opened_token);
    } else if (!closes_spill) {
        ret->spill_track_token_ = std::move(source_token);
    }

    // Closes the spill: the data is back on the device. A token can arrive while
    // statistics are disabled, through the device-buffer overload of `move()`, so this
    // does not check `enabled()`. `add_duration_stat` is a no-op when disabled. Recorded
    // after the commit and best effort: under memory pressure the statistic may fail to
    // allocate, and losing one sample is better than failing a move that has completed.
    if (closes_spill) {
        try {
            statistics_->add_duration_stat(
                "buffer-spilled-time", Duration{Clock::now() - source_token->since}
            );
        } catch (...) {
        }
    }
    return ret;
}

std::unique_ptr<Buffer> BufferResource::ensure_memory_type(
    std::unique_ptr<Buffer>&& buffer,
    std::span<MemoryType const> accepted,
    ReservationContext reservation_context
) {
    RAPIDSMPF_EXPECTS(
        buffer != nullptr, "the buffer pointer cannot be NULL", std::invalid_argument
    );
    RAPIDSMPF_EXPECTS(
        !accepted.empty(),
        "the accepted memory types cannot be empty",
        std::invalid_argument
    );
    // EXPERIMENTAL spill compression: a compressed buffer is never acceptable, even
    // when its memory type is, because consumers of `accepted` (communicators) read
    // `size` raw bytes through `data()`. Decompress it through a device round trip.
    // Overbooking device memory is allowed here because the caller needs the buffer
    // now and cannot wait for a spill (the device buffer is short-lived unless DEVICE
    // is itself accepted).
    if (buffer->is_compressed()) {
        auto dev_res =
            reserve(MemoryType::DEVICE, buffer->size, AllowOverbooking::YES).first;
        buffer = move_impl(std::move(buffer), dev_res, /* allow_compression = */ false);
    }
    if (contains(accepted, buffer->mem_type())) {
        return std::move(buffer);
    }
    auto res =
        try_reserve(buffer->size, accepted | std::views::reverse, reservation_context);
    if (!res.has_value()) {
        RAPIDSMPF_EXPECTS(
            allow_overbooking_by_default() == AllowOverbooking::YES,
            "cannot reserve memory to move the buffer and overbooking is not allowed",
            rapidsmpf::reservation_error
        );
        res =
            reserve(
                accepted.back(), buffer->size, AllowOverbooking::YES, reservation_context
            )
                .first;
    }
    // The result must be readable/sendable as raw bytes, so never compress it.
    return move_impl(std::move(buffer), *res, /* allow_compression = */ false);
}

std::unique_ptr<rmm::device_buffer> BufferResource::move_to_device_buffer(
    std::unique_ptr<Buffer> buffer, MemoryReservation& reservation
) {
    RAPIDSMPF_EXPECTS(
        reservation.mem_type_ == MemoryType::DEVICE,
        "the memory type of MemoryReservation doesn't match",
        std::invalid_argument
    );
    auto stream = buffer->stream();
    auto ret = move(std::move(buffer), reservation)->release_device_buffer();
    RAPIDSMPF_EXPECTS(
        ret->stream().get() == stream.get(),
        "something went wrong, the Buffer's stream and the device_buffer's stream "
        "don't match"
    );
    return ret;
}

std::unique_ptr<HostBuffer> BufferResource::move_to_host_buffer(
    std::unique_ptr<Buffer> buffer, MemoryReservation& reservation
) {
    RAPIDSMPF_EXPECTS(
        reservation.mem_type_ == MemoryType::HOST,
        "the memory type of MemoryReservation doesn't match",
        std::invalid_argument
    );
    // The returned `HostBuffer` is read as raw bytes by the caller, so the result must
    // never be compressed, and a compressed source (even one already in HOST memory)
    // is decompressed first through a device round trip (EXPERIMENTAL spill
    // compression, see `ensure_memory_type()`).
    if (buffer->is_compressed()) {
        auto dev_res =
            reserve(MemoryType::DEVICE, buffer->size, AllowOverbooking::YES).first;
        buffer = move_impl(std::move(buffer), dev_res, /* allow_compression = */ false);
    }
    return move_impl(std::move(buffer), reservation, /* allow_compression = */ false)
        ->release_host_buffer();
}

std::shared_ptr<StreamPool> const& BufferResource::stream_pool() const {
    return stream_pool_;
}

SpillManager& BufferResource::spill_manager() {
    return spill_manager_;
}

std::shared_ptr<Statistics> BufferResource::statistics() const noexcept {
    return statistics_;
}

std::int64_t device_limit_from_options(config::Options options) {
    return options.get<std::int64_t>("spill_device_limit", [](auto const& s) {
        auto const [_, total_mem] = rmm::available_device_memory();
        return rmm::align_down(
            parse_nbytes_or_percent(s, total_mem), rmm::CUDA_ALLOCATION_ALIGNMENT
        );
    });
}

std::unordered_map<MemoryType, std::int64_t> memory_limits_from_options(
    config::Options options,
    std::optional<PinnedPoolProperties> const& pinned_pool_properties
) {
    std::unordered_map<MemoryType, std::int64_t> ret{
        {MemoryType::DEVICE, device_limit_from_options(options)},
    };
    if (auto const host_limit = host_limit_from_options(options); host_limit) {
        ret[MemoryType::HOST] = *host_limit;
    }
    if (pinned_pool_properties.has_value()
        && pinned_pool_properties->max_pool_size.has_value())
    {
        ret[MemoryType::PINNED_HOST] =
            safe_cast<std::int64_t>(*pinned_pool_properties->max_pool_size);
    }
    return ret;
}

std::optional<Duration> periodic_spill_check_from_options(config::Options options) {
    return options.get<std::optional<Duration>>(
        "periodic_spill_check", [](auto const& s) -> std::optional<Duration> {
            if (auto val = parse_optional(s); val.has_value()) {
                return parse_duration(val.value());
            }
            return std::nullopt;
        }
    );
}

std::shared_ptr<StreamPool> stream_pool_from_options(config::Options options) {
    auto const num_streams =
        options.get<std::size_t>("num_streams", parse_string<std::size_t>);
    RAPIDSMPF_EXPECTS(
        num_streams > 0,
        "The `num_streams` option must be greater than 0",
        std::invalid_argument
    );
    return std::make_shared<StreamPool>(num_streams);
}

Duration memory_reserve_timeout_from_options(config::Options options) {
    return options.get<Duration>("memory_reserve_timeout", parse_duration);
}

AllowOverbooking allow_overbooking_by_default_from_options(config::Options options) {
    return options.get<bool>("allow_overbooking_by_default", parse_string<bool>)
               ? AllowOverbooking::YES
               : AllowOverbooking::NO;
}

std::size_t max_reservation_events_from_options(config::Options options) {
    return options.get<std::size_t>("max_reservation_events", [](auto const& s) {
        // Parse as signed so that a negative value is rejected instead of wrapping
        // around to an effectively unlimited cap.
        auto const value = parse_string<std::int64_t>(s);
        RAPIDSMPF_EXPECTS(
            value >= 0,
            "The `max_reservation_events` option must not be negative",
            std::invalid_argument
        );
        return static_cast<std::size_t>(value);
    });
}

}  // namespace rapidsmpf
