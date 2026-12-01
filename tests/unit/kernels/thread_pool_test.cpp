#include "tunvord/kernels/thread_pool.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <vector>

namespace {

using tunvord::kernels::ThreadPool;

// Every index in [0, n) is visited exactly once, in contiguous parts of at least `grain`.
void check(ThreadPool& pool, std::size_t n, std::size_t grain) {
    std::vector<std::atomic<int>> seen(n);
    std::atomic<std::size_t> parts{0};
    std::atomic<bool> small{false};
    pool.run(
        n,
        [&](std::size_t begin, std::size_t end) {
            ++parts;
            if (end - begin < grain && n >= grain) {
                small = true;
            }
            for (std::size_t i = begin; i < end; ++i) {
                ++seen[i];
            }
        },
        grain);
    for (std::size_t i = 0; i < n; ++i) {
        ASSERT_EQ(seen[i].load(), 1) << "index " << i << " of " << n;
    }
    EXPECT_LE(parts.load(), pool.threads());
    EXPECT_FALSE(small.load());
}

TEST(ThreadPool, CoversEveryIndexOnceForAnySizeAndThreadCount) {
    for (std::size_t threads : {1U, 2U, 3U, 8U}) {
        for (bool spin : {true, false}) {
            ThreadPool pool(threads, spin);
            EXPECT_EQ(pool.threads(), threads);
            for (std::size_t n : {0U, 1U, 2U, 7U, 64U, 1000U, 151936U}) {
                for (std::size_t grain : {1U, 16U}) {
                    check(pool, n, grain);
                }
            }
        }
    }
}

// Many short jobs back to back, as a forward pass issues them: no job is lost or run twice.
TEST(ThreadPool, ManyJobsInARow) {
    for (bool spin : {true, false}) {
        ThreadPool pool(4, spin);
        std::atomic<std::size_t> total{0};
        for (int job = 0; job < 5000; ++job) {
            pool.run(8, [&](std::size_t begin, std::size_t end) { total += end - begin; });
        }
        EXPECT_EQ(total.load(), 5000U * 8U);
    }
}

TEST(ThreadPool, ZeroThreadsMeansTheCallerAlone) {
    ThreadPool pool(0, true);
    EXPECT_EQ(pool.threads(), 1U);
    check(pool, 100, 1);
}

}  // namespace
