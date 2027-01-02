// src/ngram/table_file_cache.hpp - a table's rows from the system's file cache. A thread of its own reads the table
// through that cache, and `read` copies a row out of it while the system still keeps its page. The pages are the
// system's: they are no memory of this process, and it takes them back as it needs them. The reading has no claim on the
// drive: it waits while rows are asked for, and until the model is loaded where the drive cannot keep up with both.
#pragma once

#include "basalt/log.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <utility>

namespace basalt::ngram {

class TableFileCache {
public:
    static constexpr size_t STEP = 8u << 20;       ///< bytes read between two looks at whether to go on
    static constexpr size_t AHEAD = STEP;          ///< bytes the system is told of before they are read
    static constexpr int MAX_RESTS = 16;           ///< how much longer than the first a rest gets

    /// What the reading asks before every step.
    struct Pace {
        std::function<bool(bool)> room;  ///< whether to begin (true) or to go on (false)
        std::function<bool()> asked;     ///< whether rows are being asked for: it waits
        std::function<bool()> loading;   ///< whether the model is still being read; empty: it is not
        uint64_t judged = 1u << 30;      ///< bytes read beside the load whose speed is judged together
        double least = 350e6;            ///< bytes a second below which it waits for the end of the load
        std::chrono::steady_clock::duration rest = std::chrono::minutes(1);   ///< before it reads again the first time
    };

    /// The speed of the reading beside the load. Each stretch is judged alone: one the system held already says nothing
    /// about the drive. It is long enough that the load's own bursts do not make a fast drive a slow one.
    struct Beside {
        uint64_t bytes = 0;
        double seconds = 0;
        bool slow = false;
        void add(uint64_t n, double s, const Pace& pace) {
            bytes += n;
            seconds += s;
            if (bytes < pace.judged && seconds * pace.least < (double) pace.judged) return;   // neither complete nor late
            slow = (double) bytes < pace.least * seconds;
            bytes = 0;
            seconds = 0;
        }
    };

    TableFileCache() = default;
    TableFileCache(const TableFileCache&) = delete;
    TableFileCache& operator=(const TableFileCache&) = delete;
    ~TableFileCache() { stop(); }

    /// Starts reading bytes [begin, end) of `file`, as `pace` says. False when it cannot: no such descriptor on
    /// this platform, or no thread to be had.
    bool start(const platform::DirectFile& file, uint64_t begin, uint64_t end, Pace pace) {
        if (fd_ >= 0 || begin >= end) return false;
        fd_ = file.open_cached();
        try {
            if (fd_ >= 0) {
                end_ = end;
                thread_ = std::thread([this, begin, end, p = std::move(pace)] { fill(begin, end, p); });
                return true;
            }
        } catch (const std::exception&) {}
        stop();
        return false;
    }

    /// Ends the reading within one step and forgets the file. No `read` may be running.
    void stop() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
        }
        wake_.notify_all();
        if (thread_.joinable()) thread_.join();
        stop_ = false;
        filled_ = 0;
        end_ = 0;
        platform::close_fd(std::exchange(fd_, -1));
    }

    /// The file offset the reading has come to; 0 before its first step.
    uint64_t filled() const { return filled_.load(std::memory_order_acquire); }

    /// Copies `n` bytes at `at` when the system holds all of them, and does not wait for those it does not. For bytes
    /// below `filled`.
    bool read(uint8_t* dst, uint32_t n, uint64_t at) const {
        return platform::pread_cached(fd_, dst, n, at) == (int64_t) n;
    }

    /// Whether the reading was begun and has not come to the end yet.
    bool unfinished() const { return filled() < end_; }

    /// Says that rows are asked for which the system does not hold.
    void missed() {
        if (missed_) return;
        {
            std::lock_guard<std::mutex> lk(m_);
            missed_ = true;
        }
        wake_.notify_all();
    }

    static constexpr size_t FEW_ROWS = 1024;   ///< rows up to which one read from the drive decides the time of all
    static constexpr size_t GONE_ROWS = 4;     ///< rows the system no longer held before it is asked for no more

    /// What `take` did with a run of rows.
    struct Taken {
        bool few = false;   ///< whether the run has at most FEW_ROWS
        size_t left = 0;    ///< the rows not copied
        size_t asked = 0, gone = 0;   ///< those the system was asked for, and those of them it no longer held
        /// Of the rows it no longer held, those that count against asking: asking for a page that is not there makes the
        /// system read it, which takes time here. Where the rows are many, a quarter of those asked for may be gone.
        size_t in_vain() const { return few ? gone : gone - std::min(gone, asked / 4); }
    };

    /// Copies each of the `n` rows of `bytes` bytes at `miss` that the system holds to its `dst`, on the calling thread
    /// and, when they are many, on THREADS - 1 beside it. The rows not copied are `miss`'s first then.
    template <size_t THREADS, class Miss>
    Taken take(Miss* miss, size_t n, uint32_t bytes, bool many) const {
        const uint64_t to = filled();
        const auto copy = [&](Miss* run, size_t rows, Taken& p) {
            for (size_t i = 0; i < rows; ++i) {
                const uint64_t at = run[i].first + run[i].in_page;
                bool found = false;
                if (at + bytes <= to && p.in_vain() < GONE_ROWS) {
                    found = read(run[i].dst, bytes, at);
                    ++p.asked;
                    p.gone += !found;
                }
                if (!found) std::swap(run[p.left++], run[i]);
            }
        };
        const size_t parts = many ? THREADS : 1;
        std::array<Taken, THREADS> part;
        std::array<std::thread, THREADS> beside;
        const auto run = [&](size_t k) { return miss + n * k / parts; };
        const auto copy_part = [&](size_t k) { copy(run(k), (size_t) (run(k + 1) - run(k)), part[k]); };
        part.fill({.few = n <= FEW_ROWS});
        for (size_t k = 1; k < parts; ++k) {
            try {
                beside[k] = std::thread([&, k] { copy_part(k); });
            } catch (const std::exception&) {   // no thread to be had, or no memory for one
                copy_part(k);
            }
        }
        copy_part(0);
        Taken all{.few = n <= FEW_ROWS};
        for (size_t k = 0; k < parts; ++k) {
            if (beside[k].joinable()) beside[k].join();
            for (size_t i = 0; i < part[k].left; ++i) std::swap(miss[all.left++], run(k)[i]);
            all.asked += part[k].asked;
            all.gone += part[k].gone;
        }
        return all;
    }

private:
    using Clock = std::chrono::steady_clock;

    // Reads the table, rests, and reads it again once rows were missed since. The rests grow: where the pages do not
    // stay, reading them is no use. A file that cannot be read this way ends it: its rows are read from the drive, which
    // reports an error to the ticket that meets it.
    void fill(uint64_t begin, uint64_t end, const Pace& pace) noexcept {
        try {
            const auto buf = std::make_unique_for_overwrite<uint8_t[]>(STEP);
            for (Clock::duration rest = pace.rest;; rest = std::min(2 * rest, MAX_RESTS * pace.rest)) {
                uint64_t at = begin;
                const bool readable = read_all(at, begin, end, buf.get(), pace);
                if (stop_) return;
                (readable ? log::info : log::warn)(
                    "basalt", "n-gram table: %.2f of %.2f GiB read into the system's file cache%s",
                    (double) (at - begin) / 1073741824.0, (double) (end - begin) / 1073741824.0,
                    at == end ? "" : readable ? "; too little RAM is free for the rest" : "; the file cannot be read this way");
                if (!readable) return;
                do {
                    if (rest_then_missed(rest)) return;
                } while (!pace.room(true));
            }
        } catch (const std::exception&) {}   // no buffer, or `pace` threw
    }

    /// Waits for `rest`, and until rows were missed in it or are after it; true when it is to stop.
    bool rest_then_missed(Clock::duration rest) {
        std::unique_lock<std::mutex> lk(m_);
        missed_ = false;   // those of the reading are over
        if (wake_.wait_for(lk, rest, [&] { return stop_.load(); })) return true;
        wake_.wait(lk, [&] { return stop_ || missed_; });
        return stop_;
    }

    /// Reads from `at` on while there is room. False when the file cannot be read this way.
    bool read_all(uint64_t& at, uint64_t begin, uint64_t end, uint8_t* buf, const Pace& pace) {
        uint64_t told = at;
        Beside beside;
        while (at < end && !stop_) {
            const bool loading = pace.loading && pace.loading();
            if ((loading && beside.slow) || pace.asked()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                continue;
            }
            if (!pace.room(at == begin)) return true;
            const Clock::time_point t0 = Clock::now();
            const size_t n = (size_t) std::min<uint64_t>(STEP, end - at);
            if (!loading) {   // beside the load it leaves the drive's queue to that
                const uint64_t from = std::max(told, at);
                told = std::max(from, std::min<uint64_t>(at + n + AHEAD, end));
                platform::advise_willneed(fd_, from, told - from);
            }
            if (!platform::pread_all(fd_, buf, n, at) || (at == begin && platform::pread_cached(fd_, buf, 1, at) < 0))
                return false;
            at += n;
            if (loading) beside.add(n, std::chrono::duration<double>(Clock::now() - t0).count(), pace);
            if (at > filled_) filled_.store(at, std::memory_order_release);
        }
        return true;
    }

    int fd_ = -1;
    std::atomic<uint64_t> filled_{0};   // the descriptor is set before it leaves 0
    std::atomic<uint64_t> end_{0};
    std::mutex m_;                      // for `wake_`
    std::condition_variable wake_;
    std::atomic<bool> missed_{false};
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

}  // namespace basalt::ngram
