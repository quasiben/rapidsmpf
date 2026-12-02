/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <cuda/stream>

#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <rapidsmpf/config.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/memory/buffer.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/cuda_memcpy_async.hpp>
#include <rapidsmpf/memory/memory_type.hpp>
#include <rapidsmpf/memory/spill_compression.hpp>
#include <rapidsmpf/statistics.hpp>

#include "environment.hpp"
#include "utils.hpp"

using namespace rapidsmpf;

namespace {

/// Highly compressible payload: a repeating int64 pattern.
std::vector<std::uint8_t> compressible_pattern(std::size_t nbytes) {
    std::vector<std::uint8_t> ret(nbytes);
    for (std::size_t i = 0; i + sizeof(std::int64_t) <= nbytes; i += sizeof(std::int64_t))
    {
        auto const value = static_cast<std::int64_t>((i / sizeof(std::int64_t)) % 16);
        std::memcpy(ret.data() + i, &value, sizeof(value));
    }
    return ret;
}

/// Incompressible payload: pseudo-random bytes.
std::vector<std::uint8_t> random_bytes(std::size_t nbytes) {
    std::vector<std::uint8_t> ret(nbytes);
    std::mt19937_64 rng{42};
    for (std::size_t i = 0; i + sizeof(std::uint64_t) <= nbytes;
         i += sizeof(std::uint64_t))
    {
        auto const value = rng();
        std::memcpy(ret.data() + i, &value, sizeof(value));
    }
    return ret;
}

}  // namespace

/// Spill compression tests run only in the single-process environment (disk I/O).
class SpillCompressionTest : public ::testing::Test {
  protected:
    void SetUp() override {
        if (GlobalEnvironment->type() != TestEnvironmentType::SINGLE) {
            GTEST_SKIP() << "Spill compression tests run only in the single-process "
                            "environment";
        }
        SpillCompressionSettings settings;
        settings.enabled = true;
        settings.algo = SpillCompressionAlgo::LZ4;
        settings.min_bytes = 1_MiB;
        settings.max_ratio = 0.9;
        settings.window_bytes = 4_MiB;  // 16 MiB payloads -> 4 windows
        stats = Statistics::create();
        br = BufferResource::create(
            rmm::mr::get_current_device_resource_ref(),
            PinnedMemoryDisabled,
            {},
            std::nullopt,
            std::make_shared<StreamPool>(1),
            stats,
            tmp_dir.path(),
            std::chrono::milliseconds{100},
            AllowOverbooking::YES,
            1000000,  // max_reservation_events (the default)
            settings
        );
        stream = br->stream_pool()->get_stream();
    }

    /// Upload a host payload into a new DEVICE buffer.
    std::unique_ptr<Buffer> device_buffer_from(std::vector<std::uint8_t> const& payload) {
        auto res = br->reserve_or_fail(payload.size(), MemoryType::DEVICE);
        auto ret = br->make_buffer(payload.size(), stream, res);
        ret->write_access([&](std::byte* ptr, cuda::stream_ref s) {
            RAPIDSMPF_CUDA_TRY(cuda_memcpy_async(ptr, payload.data(), payload.size(), s));
        });
        stream.sync();
        return ret;
    }

    /// Move a buffer to `mem_type` (reserving its logical size) and return it along
    /// with the bytes left in the reservation.
    std::pair<std::unique_ptr<Buffer>, std::size_t> move_to(
        std::unique_ptr<Buffer> buffer, MemoryType mem_type
    ) {
        auto res = br->reserve_or_fail(buffer->size, mem_type);
        auto ret = br->move(std::move(buffer), res);
        return {std::move(ret), res.size()};
    }

    /// Bring a buffer back to the host uncompressed and return its bytes.
    /// A raw buffer that already lives in HOST is returned as-is and leaves the
    /// reservation untouched; only compressed or non-host buffers consume it.
    std::vector<std::uint8_t> read_back(std::unique_ptr<Buffer> buffer) {
        bool const needs_move =
            buffer->is_compressed() || buffer->mem_type() != MemoryType::HOST;
        auto const size = buffer->size;
        auto res = br->reserve_or_fail(size, MemoryType::HOST);
        auto host = br->move_to_host_buffer(std::move(buffer), res);
        if (needs_move) {
            EXPECT_EQ(res.size(), 0);
        } else {
            EXPECT_EQ(res.size(), size);
        }
        return host->copy_to_uint8_vector();
    }

    TempDir tmp_dir;
    std::shared_ptr<Statistics> stats;
    std::shared_ptr<BufferResource> br;
    cuda::stream_ref stream{cudaStreamLegacy};
};

TEST_F(SpillCompressionTest, CompressibleDeviceToHostAndBack) {
    auto const payload = compressible_pattern(64_MiB);
    auto buf = device_buffer_from(payload);
    EXPECT_FALSE(buf->is_compressed());
    EXPECT_EQ(buf->storage_size(), buf->size);

    auto [host, remaining] = move_to(std::move(buf), MemoryType::HOST);
    ASSERT_EQ(host->mem_type(), MemoryType::HOST);
    EXPECT_TRUE(host->is_compressed());
    EXPECT_EQ(host->compression_algo(), SpillCompressionAlgo::LZ4);
    EXPECT_EQ(host->size, 64_MiB);  // logical size is unchanged
    EXPECT_LT(host->storage_size(), host->size / 2);
    // Only the stored bytes were consumed from the reservation.
    EXPECT_EQ(remaining, host->size - host->storage_size());
    EXPECT_EQ(host->get_storage<Buffer::HostBufferT>()->size(), host->storage_size());

    auto [dev, dev_remaining] = move_to(std::move(host), MemoryType::DEVICE);
    ASSERT_EQ(dev->mem_type(), MemoryType::DEVICE);
    EXPECT_FALSE(dev->is_compressed());
    EXPECT_EQ(dev->storage_size(), 64_MiB);
    EXPECT_EQ(dev_remaining, 0);
    EXPECT_EQ(read_back(std::move(dev)), payload);

    stream.sync();
    EXPECT_EQ(stats->get_stat("spill-compress-bytes-in").value(), 64_MiB);
    EXPECT_LT(stats->get_stat("spill-compress-bytes-out").value(), 32_MiB);
    EXPECT_EQ(stats->get_stat("spill-decompress-bytes-out").value(), 64_MiB);
    EXPECT_GE(stats->get_stat("spill-compress-time").count(), 1u);
    EXPECT_GE(stats->get_stat("spill-decompress-time").count(), 1u);
}

TEST_F(SpillCompressionTest, RandomBytesStayRaw) {
    auto const payload = random_bytes(16_MiB);
    auto [host, remaining] = move_to(device_buffer_from(payload), MemoryType::HOST);
    ASSERT_EQ(host->mem_type(), MemoryType::HOST);
    EXPECT_FALSE(host->is_compressed());
    EXPECT_EQ(host->storage_size(), host->size);
    EXPECT_EQ(remaining, 0);
    EXPECT_EQ(read_back(std::move(host)), payload);
    stream.sync();
    EXPECT_EQ(stats->get_stat("spill-compress-bytes-skipped").value(), 16_MiB);
}

TEST_F(SpillCompressionTest, BelowMinBytesStaysRaw) {
    auto const payload = compressible_pattern(512_KiB);
    auto [host, remaining] = move_to(device_buffer_from(payload), MemoryType::HOST);
    EXPECT_FALSE(host->is_compressed());
    EXPECT_EQ(remaining, 0);
    EXPECT_EQ(read_back(std::move(host)), payload);
}

TEST_F(SpillCompressionTest, HostToDiskToDeviceRoundTrip) {
    auto const payload = compressible_pattern(32_MiB);
    auto [host, unused] = move_to(device_buffer_from(payload), MemoryType::HOST);
    ASSERT_TRUE(host->is_compressed());
    auto const storage_size = host->storage_size();

    auto [disk, disk_remaining] = move_to(std::move(host), MemoryType::DISK);
    ASSERT_EQ(disk->mem_type(), MemoryType::DISK);
    EXPECT_TRUE(disk->is_compressed());
    EXPECT_EQ(disk->size, 32_MiB);
    EXPECT_EQ(disk->storage_size(), storage_size);
    EXPECT_EQ(disk_remaining, 32_MiB - storage_size);
    // The backing file holds the compressed bytes only.
    EXPECT_EQ(disk->get_storage<Buffer::DiskBufferT>()->file_size(), storage_size);

    auto [dev, dev_remaining] = move_to(std::move(disk), MemoryType::DEVICE);
    ASSERT_EQ(dev->mem_type(), MemoryType::DEVICE);
    EXPECT_FALSE(dev->is_compressed());
    EXPECT_EQ(dev_remaining, 0);
    EXPECT_EQ(read_back(std::move(dev)), payload);
}

TEST_F(SpillCompressionTest, DiskToHostKeepsCompression) {
    auto const payload = compressible_pattern(32_MiB);
    auto [host, host_remaining] = move_to(device_buffer_from(payload), MemoryType::HOST);
    auto const storage_size = host->storage_size();
    auto [disk, disk_remaining] = move_to(std::move(host), MemoryType::DISK);

    auto [host2, remaining] = move_to(std::move(disk), MemoryType::HOST);
    ASSERT_EQ(host2->mem_type(), MemoryType::HOST);
    EXPECT_TRUE(host2->is_compressed());
    EXPECT_EQ(host2->storage_size(), storage_size);
    EXPECT_EQ(remaining, 32_MiB - storage_size);
    EXPECT_EQ(read_back(std::move(host2)), payload);
}

TEST_F(SpillCompressionTest, DeviceToDiskDirect) {
    auto const payload = compressible_pattern(32_MiB);
    auto [disk, remaining] = move_to(device_buffer_from(payload), MemoryType::DISK);
    ASSERT_EQ(disk->mem_type(), MemoryType::DISK);
    EXPECT_TRUE(disk->is_compressed());
    EXPECT_LT(disk->storage_size(), disk->size / 2);
    EXPECT_EQ(remaining, 32_MiB - disk->storage_size());
    EXPECT_EQ(
        disk->get_storage<Buffer::DiskBufferT>()->file_size(), disk->storage_size()
    );
    EXPECT_EQ(read_back(std::move(disk)), payload);
}

TEST_F(SpillCompressionTest, FailedCompressedMoveKeepsSourceAndReservation) {
    auto const payload = compressible_pattern(16_MiB);
    auto buf = device_buffer_from(payload);
    auto const* const source = buf.get();
    auto disk_res = br->reserve_or_fail(buf->size, MemoryType::DISK);

    // DiskResource creates one unique per-process directory under `tmp_dir`. Removing
    // it makes the creation of the compressed spill file fail, after the buffer has
    // been compressed and before the source or the reservation is touched.
    auto const spill_dir = std::filesystem::directory_iterator{tmp_dir.path()}->path();
    ASSERT_TRUE(std::filesystem::remove(spill_dir));
    EXPECT_THROW(std::ignore = br->move(std::move(buf), disk_res), std::runtime_error);
    ASSERT_EQ(buf.get(), source);
    EXPECT_EQ(buf->mem_type(), MemoryType::DEVICE);
    EXPECT_FALSE(buf->is_compressed());
    EXPECT_EQ(disk_res.size(), 16_MiB);

    // The data is intact: the same buffer still moves to host memory, compressed.
    auto [host, remaining] = move_to(std::move(buf), MemoryType::HOST);
    EXPECT_TRUE(host->is_compressed());
    EXPECT_EQ(remaining, host->size - host->storage_size());
    EXPECT_EQ(read_back(std::move(host)), payload);
}

TEST_F(SpillCompressionTest, EnsureMemoryTypeDecompresses) {
    auto const payload = compressible_pattern(16_MiB);
    auto [host, unused] = move_to(device_buffer_from(payload), MemoryType::HOST);
    ASSERT_TRUE(host->is_compressed());

    // HOST is accepted, but compressed bytes are never sendable: the result must be a
    // raw HOST buffer.
    constexpr std::array accepted{MemoryType::HOST};
    auto sendable = br->ensure_memory_type(std::move(host), accepted);
    ASSERT_EQ(sendable->mem_type(), MemoryType::HOST);
    EXPECT_FALSE(sendable->is_compressed());
    EXPECT_EQ(sendable->storage_size(), 16_MiB);
    // A raw host buffer can be read directly.
    sendable->stream().sync();
    EXPECT_NO_THROW(std::ignore = sendable->exclusive_data_access());
    sendable->unlock();
    EXPECT_EQ(read_back(std::move(sendable)), payload);
}

TEST_F(SpillCompressionTest, RawByteAccessOnCompressedBufferThrows) {
    auto const payload = compressible_pattern(16_MiB);
    auto [host, unused] = move_to(device_buffer_from(payload), MemoryType::HOST);
    ASSERT_TRUE(host->is_compressed());
    host->stream().sync();

    EXPECT_THROW(std::ignore = host->exclusive_data_access(), std::logic_error);

    auto res = br->reserve_or_fail(host->size, MemoryType::HOST);
    auto dst = br->make_buffer(host->size, stream, res);
    EXPECT_THROW(buffer_copy(stats, *dst, *host, host->size), std::logic_error);
}

TEST_F(SpillCompressionTest, MultiWindowOddSizeRoundTrip) {
    // Not a multiple of the window: 4 full windows plus a 123-byte tail window.
    auto const payload = compressible_pattern(16_MiB + 123);
    auto [host, left] = move_to(device_buffer_from(payload), MemoryType::HOST);
    ASSERT_TRUE(host->is_compressed());
    EXPECT_EQ(host->size, payload.size());
    EXPECT_LT(host->storage_size(), payload.size() / 2);
    EXPECT_EQ(left, payload.size() - host->storage_size());

    // Host -> disk keeps the windows as-is; disk -> device decompresses per window.
    auto [disk, unused] = move_to(std::move(host), MemoryType::DISK);
    ASSERT_TRUE(disk->is_compressed());
    EXPECT_EQ(read_back(std::move(disk)), payload);
}

TEST_F(SpillCompressionTest, DeviceToDiskMultiWindowRoundTrip) {
    auto const payload = compressible_pattern(12_MiB + 1);
    auto [disk, unused] = move_to(device_buffer_from(payload), MemoryType::DISK);
    ASSERT_TRUE(disk->is_compressed());
    EXPECT_LT(disk->storage_size(), payload.size() / 2);
    EXPECT_EQ(read_back(std::move(disk)), payload);
}

TEST_F(SpillCompressionTest, DeviceOomDuringCompressionFallsBackToRaw) {
    // A device resource that has room for the source buffer but not for nvCOMP's
    // output/scratch: compression must fail softly and the spill proceed raw.
    constexpr std::size_t payload_size = 16_MiB;
    rmm::mr::limiting_resource_adaptor limiter{
        rmm::mr::get_current_device_resource_ref(), payload_size + 1_MiB
    };
    SpillCompressionSettings settings;
    settings.enabled = true;
    settings.algo = SpillCompressionAlgo::LZ4;
    settings.min_bytes = 1_MiB;
    settings.max_ratio = 0.9;
    settings.window_bytes = 16_MiB;
    auto limited_stats = Statistics::create();
    auto limited_br = BufferResource::create(
        rmm::device_async_resource_ref{limiter},
        PinnedMemoryDisabled,
        {},
        std::nullopt,
        std::make_shared<StreamPool>(1),
        limited_stats,
        tmp_dir.path(),
        std::chrono::milliseconds{100},
        AllowOverbooking::YES,
        1000000,  // max_reservation_events (the default)
        settings
    );
    auto const payload = compressible_pattern(payload_size);
    auto dev_res = limited_br->reserve_or_fail(payload_size, MemoryType::DEVICE);
    auto dev = limited_br->make_buffer(payload_size, stream, dev_res);
    dev->write_access([&](std::byte* ptr, cuda::stream_ref s) {
        RAPIDSMPF_CUDA_TRY(cuda_memcpy_async(ptr, payload.data(), payload_size, s));
    });
    stream.sync();

    auto host_res = limited_br->reserve_or_fail(payload_size, MemoryType::HOST);
    auto host = limited_br->move(std::move(dev), host_res);
    ASSERT_NE(host, nullptr);
    EXPECT_FALSE(host->is_compressed());
    EXPECT_EQ(host->mem_type(), MemoryType::HOST);
    EXPECT_EQ(host_res.size(), 0);
    {
        auto res = limited_br->reserve_or_fail(payload_size, MemoryType::HOST);
        auto host_bytes = limited_br->move_to_host_buffer(std::move(host), res);
        EXPECT_EQ(host_bytes->copy_to_uint8_vector(), payload);
    }
    EXPECT_EQ(
        limited_stats->get_stat("spill-compress-oom-fallback").value(),
        static_cast<double>(payload_size)
    );
    EXPECT_FALSE(limited_stats->has_stat("spill-compress-bytes-out"));
}

TEST(SpillCompressionSettings, FromOptions) {
    using Strings = std::unordered_map<std::string, std::string>;
    auto const settings = spill_compression_settings_from_options(
        config::Options{Strings{
            {"spill_compression", "true"},
            {"spill_compression_algo", "Cascaded"},
            {"spill_compression_min_bytes", "1MiB"},
            {"spill_compression_max_ratio", "0.5"},
            {"spill_compression_window_bytes", "32MiB"},
        }}
    );
    EXPECT_TRUE(settings.enabled);
    EXPECT_EQ(settings.algo, SpillCompressionAlgo::CASCADED);
    EXPECT_EQ(settings.min_bytes, 1_MiB);
    EXPECT_DOUBLE_EQ(settings.max_ratio, 0.5);
    EXPECT_EQ(settings.window_bytes, 32_MiB);

    auto const defaults = spill_compression_settings_from_options(config::Options{});
    EXPECT_FALSE(defaults.enabled);
    EXPECT_EQ(defaults.algo, SpillCompressionAlgo::LZ4);
    EXPECT_EQ(defaults.min_bytes, 4_MiB);
    EXPECT_DOUBLE_EQ(defaults.max_ratio, 0.9);
    EXPECT_EQ(defaults.window_bytes, 64_MiB);

    EXPECT_THROW(
        std::ignore = spill_compression_settings_from_options(
            config::Options{Strings{{"spill_compression_algo", "zstd"}}}
        ),
        std::invalid_argument
    );
    EXPECT_THROW(
        std::ignore = spill_compression_settings_from_options(
            config::Options{Strings{{"spill_compression_max_ratio", "1.5"}}}
        ),
        std::invalid_argument
    );
    EXPECT_EQ(parse_spill_compression_algo(" GDEFLATE "), SpillCompressionAlgo::GDEFLATE);
    EXPECT_EQ(spill_compression_algo_name(SpillCompressionAlgo::ANS), "ans");
}

TEST(SpillCompressionSettings, EnvironmentFallback) {
    // Experiment-only: keys absent from the options fall back to the environment.
    ASSERT_EQ(::setenv("RAPIDSMPF_SPILL_COMPRESSION", "true", 1), 0);
    ASSERT_EQ(::setenv("RAPIDSMPF_SPILL_COMPRESSION_ALGO", "bitcomp", 1), 0);
    ASSERT_EQ(::setenv("RAPIDSMPF_SPILL_COMPRESSION_MIN_BYTES", "2MiB", 1), 0);
    ASSERT_EQ(::setenv("RAPIDSMPF_SPILL_COMPRESSION_MAX_RATIO", "0.75", 1), 0);
    auto const from_env = spill_compression_settings_from_env();
    EXPECT_TRUE(from_env.enabled);
    EXPECT_EQ(from_env.algo, SpillCompressionAlgo::BITCOMP);
    EXPECT_EQ(from_env.min_bytes, 2_MiB);
    EXPECT_DOUBLE_EQ(from_env.max_ratio, 0.75);

    // An explicit option wins over the environment.
    auto const mixed = spill_compression_settings_from_options(
        config::Options{
            std::unordered_map<std::string, std::string>{{"spill_compression", "false"}}
        }
    );
    EXPECT_FALSE(mixed.enabled);
    EXPECT_EQ(mixed.algo, SpillCompressionAlgo::BITCOMP);

    ::unsetenv("RAPIDSMPF_SPILL_COMPRESSION");
    ::unsetenv("RAPIDSMPF_SPILL_COMPRESSION_ALGO");
    ::unsetenv("RAPIDSMPF_SPILL_COMPRESSION_MIN_BYTES");
    ::unsetenv("RAPIDSMPF_SPILL_COMPRESSION_MAX_RATIO");
    EXPECT_FALSE(spill_compression_settings_from_env().enabled);
}
