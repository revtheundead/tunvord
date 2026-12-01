#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <type_traits>
#include <vector>

// The thread pool the kernels run on: fork-join over a range, split into equal contiguous parts,
// one per thread. The caller's thread takes the first part, so a pool of N threads starts N - 1
// workers.
//
// Splitting is always over independent outputs (a matrix's rows, attention's heads), never over
// a sum: each output is computed by the same code in the same order whichever thread runs it, so
// results are bit-identical for any thread count.
//
// Waiting threads spin for about 50 microseconds and then sleep (std::atomic::wait, a futex on
// Linux). Spinning catches the next job of a forward pass without a wake-up; under a CPU quota it
// only burns the quota, so it can be turned off.
namespace tunvord::kernels {

class ThreadPool {
  public:
    // `threads` counts the caller; 0 is treated as 1.
    ThreadPool(std::size_t threads, bool spin);
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    ThreadPool(ThreadPool&&) = delete;
    ThreadPool& operator=(ThreadPool&&) = delete;
    ~ThreadPool();

    [[nodiscard]] std::size_t threads() const noexcept { return workers_.size() + 1; }
    [[nodiscard]] bool spins() const noexcept { return spin_; }

    // Calls f(begin, end) on contiguous parts of [0, n) and returns once all have finished. Parts
    // hold at least `grain` items, so a small range uses fewer threads (or runs on the caller
    // alone). f must not throw. One caller at a time.
    template <typename F>
    void run(std::size_t n, F&& f, std::size_t grain = 1) {
        using Fn = std::remove_reference_t<F>;
        dispatch(n, grain, const_cast<void*>(static_cast<const void*>(&f)),
                 [](void* ctx, std::size_t begin, std::size_t end) { (*static_cast<Fn*>(ctx))(begin, end); });
    }

  private:
    using Call = void (*)(void* ctx, std::size_t begin, std::size_t end);
    void dispatch(std::size_t n, std::size_t grain, void* ctx, Call call);
    void work(std::size_t index);
    void part(std::size_t index) const;

    bool spin_;
    std::vector<std::thread> workers_;

    // The current job, written by the caller before it bumps generation_ (release) and read by
    // workers after they see the new generation (acquire).
    void* ctx_ = nullptr;
    Call call_ = nullptr;
    std::size_t n_ = 0;
    std::size_t parts_ = 0;
    bool stop_ = false;
    std::atomic<std::uint64_t> generation_{0};
    std::atomic<std::size_t> pending_{0};  // workers still on the current job
};

}  // namespace tunvord::kernels
