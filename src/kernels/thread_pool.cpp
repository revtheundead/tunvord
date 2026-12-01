#include "tunvord/kernels/thread_pool.hpp"

#include <algorithm>
#include <chrono>

namespace tunvord::kernels {

namespace {

void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield");
#endif
}

// Waits until `value` differs from `old`: spins for about 50 microseconds if asked to, then sleeps.
template <typename T>
T wait_change(const std::atomic<T>& value, T old, bool spin) {
    if (spin) {
        constexpr auto kSpin = std::chrono::microseconds(50);
        const auto until = std::chrono::steady_clock::now() + kSpin;
        for (unsigned i = 0;; ++i) {
            const T now = value.load(std::memory_order_acquire);
            if (now != old) {
                return now;
            }
            cpu_relax();
            if ((i & 63U) == 63U && std::chrono::steady_clock::now() >= until) {
                break;
            }
        }
    }
    for (;;) {
        value.wait(old, std::memory_order_acquire);
        const T now = value.load(std::memory_order_acquire);
        if (now != old) {
            return now;
        }
    }
}

}  // namespace

ThreadPool::ThreadPool(std::size_t threads, bool spin) : spin_(spin) {
    const std::size_t n = std::max<std::size_t>(threads, 1);
    workers_.reserve(n - 1);
    for (std::size_t i = 1; i < n; ++i) {
        workers_.emplace_back([this, i] { work(i); });
    }
}

ThreadPool::~ThreadPool() {
    stop_ = true;
    generation_.fetch_add(1, std::memory_order_release);
    generation_.notify_all();
    for (auto& t : workers_) {
        t.join();
    }
}

void ThreadPool::part(std::size_t index) const {
    if (index >= parts_) {
        return;
    }
    // Part i is [i * n / parts, (i + 1) * n / parts): sizes differ by at most one.
    const std::size_t begin = index * n_ / parts_;
    const std::size_t end = (index + 1) * n_ / parts_;
    if (begin < end) {
        call_(ctx_, begin, end);
    }
}

void ThreadPool::dispatch(std::size_t n, std::size_t grain, void* ctx, Call call) {
    if (n == 0) {
        return;
    }
    const std::size_t parts =
        std::min(threads(), std::max<std::size_t>(n / std::max<std::size_t>(grain, 1), 1));
    if (parts == 1) {
        call(ctx, 0, n);  // not worth waking anyone
        return;
    }
    ctx_ = ctx;
    call_ = call;
    n_ = n;
    parts_ = parts;
    pending_.store(workers_.size(), std::memory_order_relaxed);
    generation_.fetch_add(1, std::memory_order_release);
    generation_.notify_all();
    part(0);
    for (std::size_t left = pending_.load(std::memory_order_acquire); left != 0;) {
        left = wait_change(pending_, left, spin_);
    }
}

void ThreadPool::work(std::size_t index) {
    std::uint64_t seen = 0;
    for (;;) {
        seen = wait_change(generation_, seen, spin_);
        if (stop_) {
            return;
        }
        part(index);
        if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            pending_.notify_one();
        }
    }
}

}  // namespace tunvord::kernels
