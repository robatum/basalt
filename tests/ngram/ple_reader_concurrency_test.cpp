// tests/ngram/ple_reader_concurrency_test.cpp - CPU test for PleReader's direct mode under concurrent callers:
// several threads issue and collect window-shaped and prompt-shaped tickets while the worker submits and reaps
// reads (with the keep-alive and injected delays mixed in). Every row must equal its single-row read and the
// table's own bytes, every ticket must be collected exactly once, and closing with tickets in flight must return.
// The same holds for rows taken from the system's file cache, whatever the system has kept of it.
#include "basalt/ngram/ple_reader.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"
#include "../../src/ngram/table_file_cache.hpp"

#include "basalt/core/progress.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <new>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace ng = basalt::ngram;
namespace pf = basalt::platform;

// The allocations of this thread from now on until one fails; 0: none does. The compiler does not pair a delete through
// a pointer with a new it sees.
static thread_local int t_fail_at = 0;
static void free_new(void* p) { std::free(p); }
static void (*volatile t_release)(void*) = free_new;
void* operator new(size_t n) {
    if (t_fail_at > 0 && --t_fail_at == 0) throw std::bad_alloc();
    if (void* p = std::malloc(n == 0 ? 1 : n)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { t_release(p); }
void operator delete(void* p, size_t) noexcept { t_release(p); }

namespace {

int g_fail = 0;
std::mutex g_fail_mu;
#define CHECK(c, ...)                                                     \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::lock_guard<std::mutex> g_lk(g_fail_mu);                  \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);     \
            std::fprintf(stderr, __VA_ARGS__);                            \
            std::fprintf(stderr, "\n");                                   \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

constexpr uint64_t kHeader = 192;   // misaligned offset so rows straddle 4 KiB pages
constexpr uint32_t kRows = 300000;
constexpr int kHeads = 16;
constexpr int kMinTickets = 8;   // per hammer thread, whatever the host's scheduling

void expected_row(uint32_t row, uint32_t rb, uint8_t* out) {
    for (uint32_t b = 0; b < rb; ++b) out[b] = (uint8_t) ((row * 2654435761u + b * 97u) >> 7);
    if (rb >= 4) std::memcpy(out, &row, 4);
}

bool make_table(const std::filesystem::path& path, uint32_t rows, uint32_t rb) {
    std::ofstream f(path, std::ios::binary);
    std::vector<uint8_t> head(kHeader, 0xAB);
    f.write((const char*) head.data(), (std::streamsize) head.size());
    std::vector<uint8_t> r(rb);
    for (uint32_t i = 0; i < rows; ++i) {
        expected_row(i, rb, r.data());
        f.write((const char*) r.data(), (std::streamsize) rb);
    }
    return (bool) f;
}

bool rows_match(const std::vector<uint32_t>& rows, const uint8_t* got, uint32_t rb, const char* what) {
    std::vector<uint8_t> want(rb);
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i] >= kRows) std::memset(want.data(), 0, rb);
        else expected_row(rows[i], rb, want.data());
        if (std::memcmp(want.data(), got + i * rb, rb) != 0) {
            CHECK(false, "%s: row %u (index %zu) differs", what, rows[i], i);
            return false;
        }
    }
    return true;
}

struct Pending {
    ng::PleReader::Ticket t;
    std::vector<uint32_t> rows;
    std::vector<uint8_t> out;
};

// A window's tokens (16 rows each), a few neighbours and duplicates, and now and then an out-of-range row.
std::vector<uint32_t> window_rows(std::mt19937_64& rng, size_t tokens) {
    std::vector<uint32_t> rows(tokens * kHeads);
    for (auto& r : rows) {
        const uint64_t x = rng();
        r = (x & 63) == 0 ? kRows + (uint32_t) (x >> 40) % 7 : (uint32_t) ((x >> 8) % kRows);
    }
    if (rows.size() > 3) rows[rows.size() - 1] = rows[0];
    return rows;
}

// Threads that each keep up to three tickets in flight and collect them in a random order, for `secs` and at least
// kMinTickets tickets each: a thread the host starts after `secs` still issues its share, so every call reads, and
// a later call's thread `w` (the same seed) asks again for the rows an earlier one cached. Returns the number of
// tickets collected; `ids` receives every ticket id seen, so a duplicate shows.
uint64_t hammer(ng::PleReader& rd, uint32_t rb, int threads, double secs, std::set<uint32_t>& ids, const char* what) {
    std::atomic<bool> stop{secs <= 0};   // 0 s: the timer has ended before any thread runs
    std::atomic<uint64_t> issued{0}, collected{0};
    std::mutex ids_mu;
    std::vector<std::thread> ts;
    for (int w = 0; w < threads; ++w) {
        ts.emplace_back([&, w] {
            std::mt19937_64 rng(1000 + (uint64_t) w);
            std::vector<Pending> live;
            std::vector<uint32_t> mine;
            auto collect_one = [&](size_t k) {
                Pending p = std::move(live[k]);
                live.erase(live.begin() + (ptrdiff_t) k);
                std::string err;
                if (!rd.collect(p.t, err)) { CHECK(false, "%s: collect: %s", what, err.c_str()); return; }
                std::string again;
                CHECK(!rd.collect(p.t, again), "%s: ticket %u collected twice", what, p.t.id);
                rows_match(p.rows, p.out.data(), rb, what);
                mine.push_back(p.t.id);
                ++collected;
            };
            for (int k = 0; k < kMinTickets || !stop.load(std::memory_order_relaxed); ++k) {
                Pending p;
                // mostly decode windows (1..8 tokens), sometimes a prompt chunk much larger than the in-flight window
                const size_t tokens = (rng() % 16) == 0 ? 64 + rng() % 128 : 1 + rng() % 8;
                p.rows = window_rows(rng, tokens);
                p.out.assign(p.rows.size() * rb, 0xCC);
                p.t = rd.issue(p.rows.data(), p.rows.size(), p.out.data());
                ++issued;
                live.push_back(std::move(p));
                if (live.size() >= 1 + rng() % 3) collect_one(rng() % live.size());
            }
            while (!live.empty()) collect_one(live.size() - 1);
            std::lock_guard<std::mutex> lk(ids_mu);
            for (uint32_t id : mine) {
                CHECK(ids.insert(id).second, "%s: ticket id %u handed out twice", what, id);
            }
        });
    }
    std::this_thread::sleep_for(std::chrono::duration<double>(secs));
    stop.store(true);
    for (auto& t : ts) t.join();
    CHECK(issued.load() == collected.load(), "%s: %llu tickets issued, %llu collected", what,
          (unsigned long long) issued.load(), (unsigned long long) collected.load());
    return collected.load();
}

bool within(double secs, const std::function<bool()>& done) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(secs);
    while (!done()) {
        if (std::chrono::steady_clock::now() > end) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

// Makes the system give back its pages of bytes [off, off + bytes), which must be on the drive first.
bool drop_pages(int fd, uint64_t off, uint64_t bytes) {
    return within(20, [&] {
        pf::advise_dontneed(fd, off, bytes);
        uint8_t b;
        bool gone = true;
        for (uint64_t k = 1; k < 8; ++k) gone = pf::pread_cached(fd, &b, 1, off + bytes / 8 * k) != 1 && gone;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        pf::advise_dontneed(fd, off, bytes);   // what the looks above brought back
        return gone;
    });
}

// Rows from the system's file cache: the table's bytes and the count of them, for narrow and wide tickets, while the
// reading is under way, stopped or failed, and after the system has taken pages back.
void file_cache(const std::filesystem::path& dir, const std::filesystem::path& path, uint32_t rb) {
    const uint64_t table = (uint64_t) kRows * rb;
    std::mt19937_64 rng(11);
    const auto always = [](bool) { return true; };
    std::string err;
    const auto open = [&](ng::PleReader& rd, const std::filesystem::path& p, uint64_t cache) {
        CHECK(rd.open(p.string(), kHeader, kRows, 64, cache, err, rb), "open: %s", err.c_str());
    };
    const auto distinct = [&](size_t n, uint32_t below) {
        std::set<uint32_t> s;
        while (s.size() < n) s.insert((uint32_t) (rng() % below));
        std::vector<uint32_t> v(s.begin(), s.end());
        std::shuffle(v.begin(), v.end(), rng);
        return v;
    };
    // reads `rows` and returns what that added to the counts
    const auto read = [&](ng::PleReader& rd, const std::vector<uint32_t>& rows, const char* what) {
        rd.reset_stats();
        std::vector<uint8_t> out(rows.size() * rb, 0xCC);
        std::string e;
        CHECK(rd.collect(rd.issue(rows.data(), rows.size(), out.data()), e), "%s: %s", what, e.c_str());
        rows_match(rows, out.data(), rb, what);
        return rd.snapshot();
    };
    pf::DirectFile direct;
    CHECK(direct.open(path.string(), err, 1), "open: %s", err.c_str());
    const int fd = direct.open_cached();   // no read-ahead: a page asked for comes alone
    std::vector<uint8_t> bytes(1 << 20);
    const auto read_all = [&] {   // waits for pages on their way in as well: one that lands later is not given back
        for (uint64_t at = 0; at < kHeader + table; at += bytes.size()) (void) pf::pread(fd, bytes.data(), bytes.size(), at);
    };
    // Whether the system still holds `percent` of these rows: short of memory it takes pages back at any moment.
    const auto holds = [&](const std::vector<uint32_t>& rows, size_t percent) {
        size_t held = 0;
        for (uint32_t r : rows) held += pf::pread_cached(fd, bytes.data(), rb, kHeader + (uint64_t) r * rb) == (int64_t) rb;
        return held * 100 >= rows.size() * percent;
    };
    read_all();
    if (pf::pread_cached(fd, bytes.data(), 1, 0) < 0) {
        ng::PleReader rd;   // nothing to ask here: every row comes from the drive
        open(rd, path, 0);
        (void) rd.fill_file_cache(always);
        for (size_t n : {64, 20000})
            CHECK(read(rd, distinct(n, kRows), "no such reads").file_cache_rows == 0, "rows from a cache nobody can ask");
        std::printf("ple_reader file cache: this file system cannot say what it holds; only the reads were tested\n");
        pf::close_fd(fd);
        return;
    }
    if (rb == ng::ROW_BYTES) return pf::close_fd(fd);   // the other row size runs the rest
    {
        ng::PleReader rd;
        open(rd, path, 1ull << 16);
        const std::vector<uint32_t> first = distinct(512, kRows), second = distinct(512, kRows);
        CHECK(read(rd, first, "before the fill").file_cache_rows == 0, "the file cache was asked before the fill");
        CHECK(rd.fill_file_cache(always), "the fill did not start");
        CHECK(!rd.fill_file_cache(always), "a second fill started");
        if (!within(20, [&] { return rd.file_cache_bytes() == table; })) {
            CHECK(false, "the fill did not end");
            pf::close_fd(fd);
            return;   // everything below waits for one
        }
        const std::vector<uint32_t> fresh = [&] {   // rows the row cache cannot have
            std::vector<uint32_t> v;
            for (uint32_t r : second)
                if (std::find(first.begin(), first.end(), r) == first.end()) v.push_back(r);
            return v;
        }();
        ng::ReaderStats s = read(rd, fresh, "narrow");
        CHECK((s.file_cache_rows == fresh.size() && s.reads == 0) || !holds(fresh, 100), "narrow: %llu of %zu rows from the "
              "file cache, %llu reads", (unsigned long long) s.file_cache_rows, fresh.size(), (unsigned long long) s.reads);
        s = read(rd, fresh, "narrow again");
        CHECK(s.cache_hits == fresh.size() && s.file_cache_rows == 0, "rows from the file cache are not in the row cache");
        rd.set_injected_delay_us(50);
        s = read(rd, distinct(64, kRows), "delayed");
        CHECK(s.file_cache_rows == 0 && s.reads > 0, "a delayed read came from the file cache");
        rd.set_injected_delay_us(0);
        CHECK(read(rd, {0, kRows - 1, kRows, 5, 5, 6}, "edges").file_cache_rows >= 4 || !holds({0, kRows - 1, 5, 6}, 100),
              "edges: not from the file cache");
        rd.close();
        CHECK(rd.file_cache_bytes() == 0, "a closed reader keeps its fill");
        open(rd, path, 0);
        CHECK(read(rd, first, "opened again").file_cache_rows == 0, "the last file's fill counts for this one");
        CHECK(rd.fill_file_cache(always), "no fill after opening again");
    }
    {   // wide; then with a part of the pages gone, then with all of them
        ng::PleReader rd;
        open(rd, path, 0);
        CHECK(rd.fill_file_cache(always), "the fill did not start");
        CHECK(within(20, [&] { return rd.file_cache_bytes() == table; }), "the fill did not end");
        const std::vector<uint32_t> rows = distinct(20000, kRows);
        ng::ReaderStats s = read(rd, rows, "wide");
        CHECK((s.file_cache_rows == rows.size() && s.reads == 0) || !holds(rows, 100), "wide: %llu of %zu rows from the file "
              "cache, %llu reads", (unsigned long long) s.file_cache_rows, rows.size(), (unsigned long long) s.reads);
        CHECK(drop_pages(fd, 0, kHeader + table), "the pages stay");   // written in large pieces, a single page does not go
        read_all();
        const auto asked = [&](const std::vector<uint32_t>& some, const char* what) {   // short of memory, the last ticket may have met a pause
            const ng::ReaderStats first = read(rd, some, what);
            if (first.file_cache_rows > 0) return first;
            std::this_thread::sleep_for(std::chrono::milliseconds(1100));
            return read(rd, some, what);
        };
        for (const size_t n : {4096, 3999, 2000, 2000, 2000, 2000, 2000, 2000}) {   // a page in fifty gone: threads or not, each asks on
            for (uint64_t at = 0; at < kHeader + table; at += 50 * ng::PAGE) pf::advise_dontneed(fd, at, ng::PAGE);
            const std::vector<uint32_t> some = distinct(n, kRows);
            s = asked(some, "a few gone");
            CHECK(s.file_cache_rows > n * 9 / 10 || !holds(some, 90), "a few gone: %llu of %zu rows from the file cache",
                  (unsigned long long) s.file_cache_rows, n);
        }
        for (int k = 0; k < 12; ++k) {   // an eighth gone: a few of those at the front of a run do not end its asking
            CHECK(drop_pages(fd, 0, table / 8), "the pages stay");
            const std::vector<uint32_t> some = distinct(8000, kRows);
            s = asked(some, "an eighth gone");
            CHECK(s.file_cache_rows > some.size() * 3 / 4 || !holds(some, 80), "an eighth gone: %llu of %zu rows from the "
                  "file cache", (unsigned long long) s.file_cache_rows, some.size());
        }
        CHECK(drop_pages(fd, 0, kHeader + table), "the pages stay");
        std::vector<uint32_t> apart;   // each on a page of its own
        for (uint64_t at = kHeader; at + rb < kHeader + table; at += ng::PAGE) apart.push_back((uint32_t) ((at - kHeader) / rb));
        std::shuffle(apart.begin(), apart.end(), rng);
        s = read(rd, apart, "wide, all gone");
        CHECK(s.file_cache_rows < apart.size() / 4 && s.reads > apart.size() / 2, "all gone: %llu of %zu rows from the file "
              "cache, %llu reads", (unsigned long long) s.file_cache_rows, apart.size(), (unsigned long long) s.reads);
        const auto brought_back = [&](size_t from, size_t to) {   // how many of these rows' pages the system holds
            size_t held = 0;
            for (size_t k = from; k < to; ++k) held += pf::pread_cached(fd, bytes.data(), 1, kHeader + (uint64_t) apart[k] * rb) == 1;
            return held;
        };
        size_t held = brought_back(0, apart.size());
        CHECK(held < apart.size() / 4 || !direct.bypasses_cache(), "a ticket whose pages are gone asked for %zu of %zu", held,
              apart.size());
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        read_all();
        CHECK(drop_pages(fd, 0, kHeader + table), "the pages stay");
        CHECK(read(rd, {apart.begin(), apart.begin() + 128}, "narrow, all gone").reads > 0, "no read, and no page held");
        held = brought_back(0, 128);
        CHECK(held <= 8 || !direct.bypasses_cache(), "a window whose pages are gone asked for %zu of 128", held);
        // With a page of every sixth row gone, a window asks until it has met a few of them, then reads the rest.
        for (const size_t n : {128, 1000}) {
            read_all();
            std::this_thread::sleep_for(std::chrono::milliseconds(1100));
            for (size_t k = 128; k < 128 + n; k += 6) pf::advise_dontneed(fd, (kHeader + (uint64_t) apart[k] * rb) / ng::PAGE * ng::PAGE, ng::PAGE);
            s = read(rd, {apart.begin() + 128, apart.begin() + 128 + (long) n}, "narrow, a sixth gone");
            CHECK(s.file_cache_rows < n / 2 || !direct.bypasses_cache(), "a sixth gone: %llu of %zu rows from the file cache",
                  (unsigned long long) s.file_cache_rows, n);
        }
        // Many small tickets after that: what one of them learned, the next ones know. Once in a while they ask again.
        for (const size_t n : {8, 3, 1}) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1100));
            read_all();
            CHECK(drop_pages(fd, 0, kHeader + table), "the pages stay");
            uint64_t from_cache = 0;
            const size_t rows_asked = std::min<size_t>(apart.size(), 400 * n) / n * n;
            for (size_t k = 0; k < rows_asked; k += n)
                from_cache += read(rd, {apart.begin() + (long) k, apart.begin() + (long) (k + n)}, "small, all gone").file_cache_rows;
            held = brought_back(0, rows_asked);
            CHECK(from_cache + held < rows_asked / 4 || !direct.bypasses_cache(), "%zu rows whose pages are gone, %zu a ticket: "
                  "%llu from the file cache, %zu pages brought back", rows_asked, n, (unsigned long long) from_cache, held);
        }
        read_all();
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        const std::vector<uint32_t> back = distinct(4096, kRows);
        CHECK(read(rd, back, "back again").file_cache_rows == 4096 || !holds(back, 100), "the file cache is not asked again");
        // A row gone now and then does not add up to a pause, nor does the first one after a pause bring the next.
        CHECK(drop_pages(fd, 0, kHeader + table), "the pages stay");
        for (size_t k = 0; k < 256; k += 8) (void) read(rd, {apart.begin() + (long) k, apart.begin() + (long) (k + 8)}, "until a pause");
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        CHECK(drop_pages(fd, 0, kHeader + table), "the pages stay");
        read_all();
        uint64_t found = 0;
        for (size_t k = 256; k < 256 + 1600; k += 8) {
            if (k % 32 == 0) pf::advise_dontneed(fd, (kHeader + (uint64_t) apart[k] * rb) / ng::PAGE * ng::PAGE, ng::PAGE);
            found += read(rd, {apart.begin() + (long) k, apart.begin() + (long) (k + 8)}, "now and then").file_cache_rows;
        }
        CHECK(found > 1600 * 9 / 10 || !holds({apart.begin() + 256, apart.begin() + 256 + 1600}, 90), "a row gone now and "
              "then: %llu of 1600 rows from the file cache", (unsigned long long) found);
        // No memory at any one point of a wide ticket: the rows come all the same, or the caller hears of it.
        const std::vector<uint32_t> some = distinct(5000, kRows);
        std::vector<uint8_t> out(some.size() * rb);
        for (int at = 1, rest = 1; rest > 0 && at < 100; ++at) {
            std::fill(out.begin(), out.end(), 0xCC);
            ng::PleReader::Ticket t;
            t_fail_at = at;
            bool got = true;
            try { t = rd.issue(some.data(), some.size(), out.data()); } catch (const std::bad_alloc&) { got = false; }
            rest = t_fail_at == 0;   // it came to this allocation
            t_fail_at = 0;
            if (!got) continue;
            CHECK(rd.collect(t, err), "allocation %d: %s", at, err.c_str());
            rows_match(some, out.data(), rb, "without memory");
        }
        read(rd, some, "after them");
    }
    {   // stopped for want of room: what it has come to is used, the rest is read, and not asked for
        ng::PleReader rd;
        open(rd, path, 0);
        read_all();
        std::atomic<int> asked{0};
        CHECK(rd.fill_file_cache([&](bool) { return ++asked <= 2; }), "the fill did not start");
        CHECK(within(20, [&] { return asked == 3; }), "room was asked %d times", asked.load());
        const uint64_t to = rd.file_cache_bytes();
        CHECK(to > 0 && to < table, "stopped after two steps at %llu of %llu bytes", (unsigned long long) to,
              (unsigned long long) table);
        std::vector<uint32_t> rows = distinct(3000, kRows);
        std::sort(rows.begin(), rows.end(), std::greater<>());   // those past the end of the fill first
        const auto below = (uint64_t) std::count_if(rows.begin(), rows.end(), [&](uint32_t r) { return (r + 1ull) * rb <= to; });
        const ng::ReaderStats s = read(rd, rows, "filled in part");
        CHECK((s.file_cache_rows == below && s.reads > 0) || !holds({rows.end() - (long) below, rows.end()}, 100), "filled in "
              "part: %llu rows from the file cache, not %llu", (unsigned long long) s.file_cache_rows, (unsigned long long) below);
        rd.close();
        CHECK(asked == 3, "room was asked again");
        open(rd, path, 0);
        asked = 0;
        CHECK(rd.fill_file_cache([&](bool) { return ++asked > 1000; }), "the fill did not start");
        CHECK(within(20, [&] { return asked == 1; }), "room was not asked");
        CHECK(read(rd, rows, "no room").file_cache_rows == 0, "rows from a table there was no room for");
    }
    {   // closing ends the fill at its next step
        ng::PleReader rd;
        open(rd, path, 0);
        std::atomic<int> asked{0};
        CHECK(rd.fill_file_cache([&](bool) {
            ++asked;
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            return true;
        }), "the fill did not start");
        CHECK(within(20, [&] { return asked == 1; }), "room was not asked");
        rd.close();
        CHECK(asked == 1, "closing let the fill ask %d times", asked.load());
        for (int k = 0; k < 12; ++k) {   // closed while the fill looks for tickets
            open(rd, path, 0);
            read(rd, distinct(9000, kRows), "wide before closing");
            CHECK(rd.fill_file_cache(always), "the fill did not start");
            std::this_thread::sleep_for(std::chrono::milliseconds(k));
            rd.close();
        }
    }
    for (const size_t n : {16, 9000}) {   // rows nobody collects, as after a reply that was cancelled: the fill goes on
        ng::PleReader rd;
        open(rd, path, 0);
        const std::vector<uint32_t> rows = distinct(n, kRows);
        std::vector<uint8_t> out(n * rb);
        const auto left = rd.issue(rows.data(), n, out.data());
        CHECK(rd.fill_file_cache(always), "the fill did not start");
        CHECK(within(20, [&] { return rd.file_cache_bytes() == table; }), "the fill waits for %zu rows nobody collects", n);
        CHECK(rd.collect(left, err), "%s", err.c_str());
        rows_match(rows, out.data(), rb, "collected late");
    }
    {   // a wide ticket of which only a lane's part is still out: the fill waits for that too
        ng::PleReader rd;
        open(rd, path, 0);
        rd.set_injected_delay_us(60e6);   // held until the delay is taken back below
        std::vector<uint32_t> rows;
        for (uint32_t r = 0; rows.size() < 5000; r += 7)
            if ((kHeader + (uint64_t) r * rb) / ng::PAGE % 4 == 1) rows.push_back(r);
        std::vector<uint8_t> out(rows.size() * rb);
        const auto t = rd.issue(rows.data(), rows.size(), out.data());
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        CHECK(rd.fill_file_cache(always), "the fill did not start");
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        CHECK(rd.file_cache_bytes() == 0, "the fill did not wait for a lane");
        rd.set_injected_delay_us(0);
        CHECK(rd.collect(t, err), "%s", err.c_str());
        rows_match(rows, out.data(), rb, "a lane's part beside the fill");
        CHECK(within(20, [&] { return rd.file_cache_bytes() == table; }), "the fill did not go on after the lane");
    }
    {   // callers beside the fill, while pages come and go
        ng::PleReader rd;
        open(rd, path, 1ull << 12);
        std::atomic<bool> end{false};
        std::thread taker([&] {
            for (uint64_t k = 0; !end; ++k) {
                pf::advise_dontneed(fd, k % 7 * (table / 7), table / 7);
                std::this_thread::sleep_for(std::chrono::milliseconds(3));
            }
        });
        std::atomic<int> steps{0};
        CHECK(rd.fill_file_cache([&](bool) {
            ++steps;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            return true;
        }), "the fill did not start");
        CHECK(within(20, [&] { return steps > 0; }), "the fill did not begin");
        std::set<uint32_t> ids;
        hammer(rd, rb, 4, 0.4, ids, "beside the fill");
        CHECK(steps <= 2, "the fill took %d steps while rows were asked for", steps.load());
        const std::vector<uint32_t> wide = distinct(9000, kRows);
        for (int k = 0; k < 4; ++k) read(rd, wide, "wide beside the fill");
        CHECK(within(20, [&] { return rd.file_cache_bytes() == table; }), "the fill did not end after its callers");
        for (int k = 0; k < 4; ++k) read(rd, wide, "wide after the fill");
        end = true;
        taker.join();
    }
    {   // pages the system held already do not hide a slow drive behind them, and a burst of the load does not make one
        const ng::TableFileCache::Pace pace;
        ng::TableFileCache::Beside beside;
        const auto reads = [&](uint64_t bytes, double bytes_a_second) {
            for (uint64_t n = 0; n < bytes; n += 8u << 20) {
                beside.add(8u << 20, (8u << 20) / bytes_a_second, pace);
                if (beside.slow) return true;
            }
            return false;
        };
        constexpr uint64_t GiB = 1ull << 30;
        for (int k = 0; k < 20; ++k)
            CHECK(!reads(3 * GiB / 4, 550e6) && !reads(GiB / 4, 250e6), "a burst beside it makes a fast drive a slow one");
        beside = {};
        CHECK(!reads(5 * GiB, 5e9), "pages the system held count as slow");
        CHECK(reads((uint64_t) (4 * 110e6), 110e6), "a slow drive behind held pages is read for longer than a fast one");
    }
    // The load goes first where the drive cannot keep up with both, and only there.
    for (const bool slow : {false, true}) {
        pf::DirectFile file;
        CHECK(file.open(path.string(), err, 1), "open: %s", err.c_str());
        std::atomic<bool> loading{true};
        std::atomic<int> looks{0};
        ng::TableFileCache fill;
        CHECK(fill.start(file, kHeader, kHeader + table, {
            .room = always,
            .asked = [] { return false; },
            .loading = [&] { ++looks; return loading.load(); },
            .judged = 1,
            .least = slow ? 1e18 : 1.0,
        }), "the fill did not start");
        if (slow) {
            CHECK(within(20, [&] { return looks >= 5; }), "the fill does not look whether the load is over");
            CHECK(fill.filled() == kHeader + std::min<uint64_t>(table, ng::TableFileCache::STEP), "beside a load on a slow "
                  "drive it read up to %llu", (unsigned long long) fill.filled());
            loading = false;
        }
        CHECK(within(20, [&] { return fill.filled() == kHeader + table; }), "the fill did not end");
    }
    // Pages the system took back are read again once their rows are asked for after a rest: once, however long a reply
    // goes on missing them, and also where a ticket misses only some of its rows.
    std::vector<uint32_t> apart;   // each on a page of its own
    for (uint64_t at = kHeader; at + rb < kHeader + table; at += ng::PAGE) apart.push_back((uint32_t) ((at - kHeader) / rb));
    std::shuffle(apart.begin(), apart.end(), std::mt19937(3));
    {
        ng::PleReader rd;
        open(rd, path, 0);
        std::atomic<int> steps{0};
        CHECK(rd.fill_file_cache([&](bool begin) { steps += !begin; return true; }, {}, 20e3), "the fill did not start");
        CHECK(within(20, [&] { return rd.file_cache_bytes() == table; }), "the fill did not end");
        const int once = steps;
        CHECK(drop_pages(fd, 0, kHeader + table), "the pages stay");
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        CHECK(steps == once, "the table is read again though nobody asked for a row");
        for (size_t k = 0; k < 150; ++k) {
            read(rd, {apart.begin() + (long) k * 8, apart.begin() + (long) (k + 1) * 8}, "taken back");
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(steps == once, "%d steps while rows were asked for", steps - once);
        CHECK(within(20, [&] { return steps == 2 * once; }) || !direct.bypasses_cache(), "the pages are not read again");
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));   // the rows missed above have stopped the asking for a second
        CHECK(steps == 2 * once || !direct.bypasses_cache(), "%d steps of %d a reading after one loss", steps.load(), once);
        const ng::ReaderStats s = read(rd, apart, "read again");
        CHECK(s.file_cache_rows == apart.size() || !holds(apart, 100), "read again: %llu of %zu rows from the file cache",
              (unsigned long long) s.file_cache_rows, apart.size());
        for (const size_t n : {16, 3000}) {
            for (uint64_t at = 0; at < kHeader + table; at += 50 * ng::PAGE) pf::advise_dontneed(fd, at, ng::PAGE);
            const int before = steps;
            size_t k = 0;
            CHECK(within(20, [&] {
                read(rd, {apart.begin() + (long) k, apart.begin() + (long) (k + n)}, "a page in fifty gone");
                if ((k += n) + n > apart.size()) k = 0;
                std::this_thread::sleep_for(std::chrono::milliseconds(150));
                return steps > before;
            }) || holds(apart, 100), "a page in fifty is gone, and tickets of %zu rows do not bring it back", n);
            CHECK(within(20, [&] { return steps % once == 0; }), "the reading did not end");
        }
    }
    {   // what is missed during a rest is not forgotten: the table is read again when the rest is over
        ng::PleReader rd;
        open(rd, path, 0);
        std::atomic<int> steps{0};
        CHECK(rd.fill_file_cache([&](bool begin) { steps += !begin; return true; }, {}, 1e6), "the fill did not start");
        CHECK(within(20, [&] { return rd.file_cache_bytes() == table; }), "the fill did not end");
        const int once = steps;
        CHECK(drop_pages(fd, 0, kHeader + table), "the pages stay");
        read(rd, {apart.begin(), apart.begin() + 8}, "missed during the rest");
        CHECK(within(20, [&] { return steps == 2 * once; }) || !direct.bypasses_cache(), "a row missed during the rest is forgotten");
    }
    {   // each rest is longer than the last, up to a limit
        pf::DirectFile file;
        CHECK(file.open(path.string(), err, 1), "open: %s", err.c_str());
        using Clock = std::chrono::steady_clock;
        using std::chrono::milliseconds;
        std::vector<Clock::time_point> begun;
        std::atomic<size_t> readings{0};
        ng::TableFileCache fill;
        CHECK(fill.start(file, kHeader, kHeader + table, {
            .room = [&](bool begin) {
                if (begin && begun.size() <= 40) begun.push_back(Clock::now());
                readings = begun.size() / 2;   // asked twice for each after the first
                return true;
            },
            .asked = [] { return false; },
            .loading = {},
            .rest = milliseconds(1),
        }), "the fill did not start");
        uint64_t come_to = 0;
        CHECK(within(20, [&] {
            fill.missed();
            const uint64_t to = fill.filled();
            CHECK(to >= come_to, "reading again forgets what was read: %llu", (unsigned long long) to);
            come_to = to;
            return readings >= 16;
        }), "%zu readings: the rests grow without a limit", readings.load());
        fill.stop();
        std::atomic<int> looks{0};   // without room it only looks again, and that not ever more seldom
        CHECK(fill.start(file, kHeader, kHeader + table, {
            .room = [&](bool) { ++looks; return false; },
            .asked = [] { return false; },
            .loading = {},
            .rest = milliseconds(20),
        }), "the fill did not start");
        CHECK(within(5, [&] { fill.missed(); return looks >= 24; }), "%d looks for room in five seconds", looks.load());
        for (size_t k = 1; k <= 16; ++k)
            CHECK(begun[2 * k - 1] - begun[2 * k - 2] >= milliseconds(std::min(1 << (k - 1), ng::TableFileCache::MAX_RESTS)),
                  "reading %zu came too soon", k);
    }
    for (const int first : {0, 3}) {   // no room, or not for all: nothing is read until rows are missed and there is room, then all of it
        ng::PleReader rd;
        open(rd, path, 0);
        std::atomic<int> looks{0};
        std::atomic<bool> room{false}, asked_to_begin{false};
        CHECK(rd.fill_file_cache([&](bool begin) {
            if (looks == 0) asked_to_begin = begin;
            return ++looks <= first || room;
        }, {}, 20e3), "the fill did not start");
        CHECK(within(20, [&] { return looks == first + 1; }), "the fill did not come to its end");
        CHECK(asked_to_begin, "the first look asks for room to go on, not to begin");
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        CHECK(looks == first + 1, "room was asked again though nobody missed a row");
        const uint64_t part = rd.file_cache_bytes();
        CHECK(drop_pages(fd, 0, kHeader + table), "the pages stay");
        read(rd, apart, "no room");
        CHECK(within(20, [&] { return looks > first + 1; }), "room was not asked again");
        CHECK(rd.file_cache_bytes() == part && part < table, "read without room: %llu", (unsigned long long) rd.file_cache_bytes());
        room = true;
        CHECK(within(20, [&] {
            read(rd, apart, "room again");
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            return rd.file_cache_bytes() == table;
        }), "the table is not read once there is room again");
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        CHECK(read(rd, apart, "all of it").file_cache_rows == apart.size() || !holds(apart, 100), "the first part is not read again");
    }
    // A file cut short, before the fill and after it: the lost rows fail their ticket, the others are read.
    for (const bool filled : {false, true}) {
        const std::filesystem::path cut = dir / "cut_cached.bin";
        std::error_code ec;
        std::filesystem::copy_file(path, cut, std::filesystem::copy_options::overwrite_existing, ec);
        CHECK(!ec, "copy: %s", ec.message().c_str());
        ng::PleReader rd;
        open(rd, cut, 0);
        std::atomic<int> asked{0};
        const auto count = [&](bool) { return ++asked > 0; };
        if (filled) {
            CHECK(rd.fill_file_cache(count), "the fill did not start");
            CHECK(within(20, [&] { return rd.file_cache_bytes() == table; }), "the fill did not end");
        }
        const uint64_t end = (kHeader + table) / 2 / ng::PAGE * ng::PAGE;
        // the steps of a whole fill; of one that ends at the cut, with the step that fails there
        const int steps = (int) ((filled ? table - 1 : end - kHeader) / ng::TableFileCache::STEP) + 1;
        std::filesystem::resize_file(cut, end, ec);
        if (ec) break;
        if (!filled) {
            CHECK(rd.fill_file_cache(count), "the fill did not start");
            CHECK(within(20, [&] { return asked == steps; }), "the fill did not come to the cut");
        }
        const uint32_t inside = (uint32_t) ((end - kHeader) / rb);
        for (size_t n : {64, 9000}) {
            const std::vector<uint32_t> some = distinct(n, inside - 1);
            const ng::ReaderStats s = read(rd, some, "before the cut");
            CHECK(filled ? s.file_cache_rows == n || !holds(some, 100) : s.file_cache_rows > 0, "before the cut: %llu of %zu rows from the file "
                  "cache", (unsigned long long) s.file_cache_rows, n);
        }
        CHECK(filled || rd.file_cache_bytes() <= end, "the fill went on past the cut");
        CHECK(asked == steps, "the fill asked %d times, not %d", asked.load(), steps);
        std::vector<uint32_t> rows = distinct(64, inside - 1);
        rows[7] = inside + 100;
        std::vector<uint8_t> out(rows.size() * rb);
        err.clear();
        CHECK(!rd.collect(rd.issue(rows.data(), rows.size(), out.data()), err) && !err.empty(), "a lost row was not reported");
        rd.close();
        std::filesystem::remove(cut, ec);
    }
    pf::close_fd(fd);
}

int run(const std::filesystem::path& dir, uint32_t rb) {
    const std::filesystem::path path = dir / ("table_" + std::to_string(rb) + ".bin");
    if (!make_table(path, kRows, rb)) { std::fprintf(stderr, "cannot write %s\n", path.string().c_str()); return 2; }
    std::mt19937_64 rng(7);

    // One set. Touch the oldest row, then insert a ninth. Round-robin would evict the row we touched.
    {
        ng::PleReader rd;
        std::string err;
        CHECK(!rd.open(path.string(), kHeader, kRows, 16, UINT64_MAX, err, rb), "oversized cache accepted");
        CHECK(rd.open(path.string(), kHeader, kRows, 16, 8, err, rb), "open: %s", err.c_str());
        auto read = [&](uint32_t row, bool hit) {
            const auto before = rd.snapshot().cache_hits;
            std::vector<uint8_t> out(rb);
            auto ticket = rd.issue(&row, 1, out.data());
            CHECK(rd.collect(ticket, err), "collect: %s", err.c_str());
            rows_match({row}, out.data(), rb, "LRU");
            CHECK(rd.snapshot().cache_hits == before + hit, "unexpected cache status for row %u", row);
        };
        for (uint32_t i = 0; i < 8; ++i) read(i, false);
        read(0, true);
        read(8, false);
        read(0, true);
        read(1, false);
        CHECK(rd.cache_size() == 8, "eviction changed occupancy");
        rd.close();
        CHECK(rd.cache_size() == 0 && rd.cache_capacity() == 0, "close retained cache entries");
    }

    // A window as one request, as one request per token and one per row: the same bytes.
    for (uint64_t cache : {0ull, 1ull << 14}) {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path.string(), kHeader, kRows, 64, cache, err, rb), "open: %s", err.c_str());
        for (int it = 0; it < 50; ++it) {
            const size_t T = 1 + rng() % 16;
            const std::vector<uint32_t> rows = window_rows(rng, T);
            std::vector<uint8_t> whole(rows.size() * rb, 0x11), per_token(rows.size() * rb, 0x22), per_row(rows.size() * rb, 0x33);
            const auto tw = rd.issue(rows.data(), rows.size(), whole.data());
            std::vector<ng::PleReader::Ticket> tt, tr;
            for (size_t t = 0; t < T; ++t) tt.push_back(rd.issue(rows.data() + t * kHeads, kHeads, per_token.data() + t * kHeads * rb));
            for (size_t i = 0; i < rows.size(); ++i) tr.push_back(rd.issue(&rows[i], 1, per_row.data() + i * rb));
            CHECK(rd.collect(tw, err), "whole: %s", err.c_str());
            for (auto t : tt) CHECK(rd.collect(t, err), "per token: %s", err.c_str());
            for (auto t : tr) CHECK(rd.collect(t, err), "per row: %s", err.c_str());
            rows_match(rows, per_row.data(), rb, "per row");
            CHECK(whole == per_row, "a window read as one request differs from its rows read one by one");
            CHECK(per_token == per_row, "a window read token by token differs from its rows read one by one");
        }
    }

    // Concurrent callers, the worker and the keep-alive; then injected delays below and above the collect spin.
    std::set<uint32_t> ids;
    uint64_t total = 0;
    for (uint32_t inflight : {8u, 256u}) {
        for (uint64_t cache : {0ull, 1ull << 14}) {
            ng::PleReader rd;
            std::string err;
            CHECK(rd.open(path.string(), kHeader, kRows, inflight, cache, err, rb), "open: %s", err.c_str());
            rd.set_keepalive(1.0, 5.0);
            ids.clear();
            total += hammer(rd, rb, 4, 0.0, ids, "timer ended first");
            CHECK(rd.snapshot().reads > 0, "the hammer issued nothing when its timer ended first");
            ids.clear();
            total += hammer(rd, rb, 4, 0.4, ids, "concurrent");
            rd.set_injected_delay_us(300);
            ids.clear();
            total += hammer(rd, rb, 4, 0.3, ids, "delay 0.3 ms");
            rd.set_injected_delay_us(4000);
            ids.clear();
            total += hammer(rd, rb, 3, 0.3, ids, "delay 4 ms");
            rd.set_injected_delay_us(0);
            // the hammer's random rows need not repeat in a short run on a slow host: read one window twice
            if (cache > 0) {
                std::vector<uint32_t> rows(kHeads);
                for (int i = 0; i < kHeads; ++i) rows[i] = 1000u + 7u * (uint32_t) i;
                std::vector<uint8_t> out(rows.size() * rb);
                for (int pass = 0; pass < 2; ++pass) {
                    const auto t = rd.issue(rows.data(), rows.size(), out.data());
                    CHECK(rd.collect(t, err), "repeat window: %s", err.c_str());
                    rows_match(rows, out.data(), rb, "repeat window");
                }
            }
            const ng::ReaderStats s = rd.snapshot();
            CHECK(s.reads > 0, "no SSD read went out");
            if (cache > 0) CHECK(s.cache_hits > 0, "the row cache never hit");
            CHECK(rd.cache_size() <= rd.cache_capacity(), "row cache exceeded its bound");
        }
    }

    // Each row read that lands beats the watchdog and a keep-alive read does not; the stall line counts what is out.
    {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.stall_line().empty(), "a closed reader has a stall line");
        CHECK(rd.open(path.string(), kHeader, kRows, 16, 0, err, rb), "open: %s", err.c_str());
        CHECK(basalt::core::diag_reads_fn().load() != nullptr, "the stall report does not know the reader");
        const auto beats = [] { return basalt::core::progress().beats.load(); };
        const uint64_t idle = beats();
        rd.set_keepalive(1.0, 60.0);
        for (int i = 0; i < 5000 && rd.snapshot().keepalive_reads == 0; ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(rd.snapshot().keepalive_reads > 0, "no keep-alive read went out");
        CHECK(beats() == idle, "a keep-alive read beat the watchdog");
        rd.set_keepalive(0, 0);
        rd.set_injected_delay_us(60e6);   // held until the delay is taken back below
        std::vector<uint32_t> rows(40);
        for (size_t i = 0; i < rows.size(); ++i) rows[i] = 1000u * (uint32_t) i;   // a page or two of its own each
        std::vector<uint8_t> out(rows.size() * rb);
        const auto t = rd.issue(rows.data(), rows.size(), out.data());
        std::string line;
        const auto line_has = [&](const std::string& want) {   // the worker may hold the lock at a look, or not be there yet
            for (int i = 0; i < 5000 && line.find(want) == std::string::npos; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                line = rd.stall_line();
            }
            return line.find(want) != std::string::npos;
        };
        CHECK(line_has(" 16 out (0 being submitted), 0 finished\n"), "held reads: %s", line.c_str());
        CHECK(line.find(" 0 queued") == std::string::npos, "the reads past the window are not queued: %s", line.c_str());
        CHECK(beats() == idle, "a read that has not landed beat the watchdog");
        rd.set_injected_delay_us(0);
        CHECK(rd.collect(t, err), "collect: %s", err.c_str());
        const uint64_t reads = rd.snapshot().reads;
        CHECK(beats() - idle == reads, "%llu beats for %llu reads", (unsigned long long) (beats() - idle),
              (unsigned long long) reads);
        CHECK(line_has(" 0 queued, 0 out (0 being submitted), " + std::to_string(reads) + " finished, the last "),
              "finished reads: %s", line.c_str());
        rows_match(rows, out.data(), rb, "held reads");
    }

    // The lanes' reads beat the watchdog and are in the stall line.
    {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path.string(), kHeader, kRows, 16, 0, err, rb), "open: %s", err.c_str());
        const auto beats = [] { return basalt::core::progress().beats.load(); };
        const uint64_t idle = beats();
        rd.set_injected_delay_us(60e6);   // held until the delay is taken back below
        std::vector<uint32_t> rows(5000);
        for (size_t i = 0; i < rows.size(); ++i) rows[i] = 60u * (uint32_t) i;
        std::vector<uint8_t> out(rows.size() * rb);
        const auto t = rd.issue(rows.data(), rows.size(), out.data());
        std::string line;
        for (int i = 0; i < 5000 && line.find(" 64 out (0 being submitted), 0 finished\n") == std::string::npos; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            line = rd.stall_line();
        }
        CHECK(line.find(" 64 out (0 being submitted), 0 finished\n") != std::string::npos, "held wide reads: %s", line.c_str());
        CHECK(beats() == idle, "a read that has not landed beat the watchdog");
        rd.set_injected_delay_us(0);
        CHECK(rd.collect(t, err), "collect: %s", err.c_str());
        rows_match(rows, out.data(), rb, "held wide reads");
        CHECK(beats() - idle == rd.snapshot().reads, "%llu beats for %llu reads", (unsigned long long) (beats() - idle),
              (unsigned long long) rd.snapshot().reads);
    }

    // Prompt chunks wide enough to be divided over the reader's lanes, from two threads, with windows between them.
    for (double delay : {0.0, 300.0}) {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path.string(), kHeader, kRows, 64, 1ull << 20, err, rb), "open: %s", err.c_str());
        rd.set_injected_delay_us(delay);
        std::vector<std::thread> ts;
        for (int w = 0; w < 2; ++w) {
            ts.emplace_back([&, w] {
                std::mt19937_64 mine(50 + (uint64_t) w);
                for (int k = 0; k < 4; ++k) {
                    Pending wide, window;
                    for (Pending* p : {&wide, &window}) {
                        p->rows = window_rows(mine, p == &wide ? 300 + mine() % 900 : 2);
                        p->out.assign(p->rows.size() * rb, 0xCC);
                        p->t = rd.issue(p->rows.data(), p->rows.size(), p->out.data());
                    }
                    std::string e;
                    CHECK(rd.collect(window.t, e), "window beside a wide ticket: %s", e.c_str());
                    rows_match(window.rows, window.out.data(), rb, "window beside a wide ticket");
                    if (k & 1) while (!rd.ready(wide.t)) std::this_thread::yield();
                    CHECK(rd.collect(wide.t, e), "wide: %s", e.c_str());
                    rows_match(wide.rows, wide.out.data(), rb, "wide");
                }
            });
        }
        for (auto& t : ts) t.join();
        // every row a lane read is in the one row cache
        const std::vector<uint32_t> rows = window_rows(rng, 1000);
        std::vector<uint8_t> out(rows.size() * rb);
        for (int pass = 0; pass < 2; ++pass) {
            rd.reset_stats();
            const auto t = rd.issue(rows.data(), rows.size(), out.data());
            CHECK(rd.collect(t, err), "wide twice: %s", err.c_str());
            rows_match(rows, out.data(), rb, "wide twice");
            const ng::ReaderStats s = rd.snapshot();
            CHECK(pass == 0 ? s.reads > 0 : s.reads == 0, "pass %d of a wide ticket went to the SSD %llu times", pass,
                  (unsigned long long) s.reads);
        }
        // a part reads each of its pages once, and every read is counted; the page a row runs on into belongs to the part
        // of the row's first page, so two parts may both read it
        ng::PleReader plain;
        CHECK(plain.open(path.string(), kHeader, kRows, 64, 0, err, rb), "open: %s", err.c_str());
        CHECK(plain.collect(plain.issue(rows.data(), rows.size(), out.data()), err), "counted: %s", err.c_str());
        std::set<std::pair<uint64_t, uint64_t>> pages;   // the part (one of 4), the page
        for (const uint32_t r : rows) {
            if (r >= kRows) continue;
            const uint64_t first = (kHeader + (uint64_t) r * rb) / ng::PAGE;
            pages.insert({first % 4, first});
            pages.insert({first % 4, (kHeader + (uint64_t) r * rb + rb - 1) / ng::PAGE});
        }
        CHECK(plain.snapshot().reads == pages.size(), "%llu reads for %zu pages",
              (unsigned long long) plain.snapshot().reads, pages.size());
        rd.set_injected_delay_us(20000);   // closing with a wide ticket in flight
        const std::vector<uint32_t> last = window_rows(rng, 1500);
        std::vector<uint8_t> left(last.size() * rb);
        rd.issue(last.data(), last.size(), left.data());
        rd.close();
        CHECK(!rd.is_open(), "closed reader reports open");
    }

    // A read that fails in any part of a wide ticket fails the ticket and the reader, until it is opened again; and a
    // file that took the table's name is not read. Neither can be set up where an open file is locked against both.
    for (uint64_t part = 0; part < 4; ++part) {
        const std::filesystem::path cut = dir / "cut.bin";
        std::error_code ec;
        std::filesystem::copy_file(path, cut, std::filesystem::copy_options::overwrite_existing, ec);
        CHECK(!ec, "copy: %s", ec.message().c_str());
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(cut.string(), kHeader, kRows, 64, 0, err, rb), "open: %s", err.c_str());
        {   // the lanes open with the first wide ticket, and not on a file already cut
            const std::vector<uint32_t> first = window_rows(rng, 1000);
            std::vector<uint8_t> o(first.size() * rb);
            CHECK(rd.collect(rd.issue(first.data(), first.size(), o.data()), err), "before the cut: %s", err.c_str());
        }
        const uint64_t end = (3000 + part) * ng::PAGE;   // the page that is gone; its number decides which part reads it
        std::filesystem::resize_file(cut, end, ec);
        if (ec) break;
        const uint32_t inside = (uint32_t) ((end - kHeader) / rb) - 1;
        std::vector<uint32_t> rows(12000);
        for (uint32_t& r : rows) r = (uint32_t) (rng() % inside);
        std::vector<uint8_t> out(rows.size() * rb);
        CHECK(rd.collect(rd.issue(rows.data(), rows.size(), out.data()), err), "wide before the cut: %s", err.c_str());
        rows_match(rows, out.data(), rb, "wide before the cut");
        rows[777] = inside + 3;                          // starts on that page
        CHECK(!rd.collect(rd.issue(rows.data(), rows.size(), out.data()), err), "part %d: a lost page was not reported",
              (int) part);
        CHECK(!rd.collect(rd.issue(rows.data(), 16, out.data()), err), "part %d: the reader went on after it", (int) part);
    }
    {
        const std::filesystem::path held = dir / "held.bin", other = dir / "other.bin";
        std::error_code ec;
        std::filesystem::copy_file(path, held, std::filesystem::copy_options::overwrite_existing, ec);
        CHECK(!ec, "copy: %s", ec.message().c_str());
        {
            std::ofstream f(other, std::ios::binary);
            const std::vector<char> zero((size_t) (kHeader + (uint64_t) kRows * rb), 0);
            f.write(zero.data(), (std::streamsize) zero.size());
        }
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(held.string(), kHeader, kRows, 64, 1ull << 16, err, rb), "open: %s", err.c_str());
        std::filesystem::rename(other, held, ec);
        const std::vector<uint32_t> rows = window_rows(rng, 1000);
        std::vector<uint8_t> out(rows.size() * rb);
        CHECK(rd.collect(rd.issue(rows.data(), rows.size(), out.data()), err), "after the rename: %s", err.c_str());
        rows_match(rows, out.data(), rb, "after the rename");
    }

    // Closing with tickets in flight (reads held back, nobody collecting) returns, and the reader opens again.
    {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path.string(), kHeader, kRows, 16, 0, err, rb), "open: %s", err.c_str());
        rd.set_keepalive(1.0, 5.0);
        rd.set_injected_delay_us(20000);
        std::vector<Pending> live(6);
        for (auto& p : live) {
            p.rows = window_rows(rng, 1 + rng() % 40);
            p.out.assign(p.rows.size() * rb, 0);
            p.t = rd.issue(p.rows.data(), p.rows.size(), p.out.data());
        }
        const auto t0 = std::chrono::steady_clock::now();
        rd.close();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(ms < 5000, "close with tickets in flight took %.0f ms", ms);
        CHECK(!rd.is_open(), "closed reader reports open");
        CHECK(rd.open(path.string(), kHeader, kRows, 16, 0, err, rb), "reopen: %s", err.c_str());
        std::vector<uint32_t> rows = window_rows(rng, 4);
        std::vector<uint8_t> out(rows.size() * rb);
        const auto t = rd.issue(rows.data(), rows.size(), out.data());
        CHECK(rd.collect(t, err), "after reopen: %s", err.c_str());
        rows_match(rows, out.data(), rb, "after reopen");
    }

    file_cache(dir, path, rb);
    std::filesystem::remove(path);
    std::printf("ple_reader concurrency (row_bytes=%u): %llu tickets, %s\n", rb, (unsigned long long) total,
                g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}

}  // namespace

int main() {
    const auto tag = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    // The second row size straddles pages more often. It runs in the working directory: the temporary one is often a file
    // system in RAM, which cannot say what the file cache holds.
    const std::pair<std::filesystem::path, uint32_t> runs[] = {{std::filesystem::temp_directory_path(), ng::ROW_BYTES},
                                                               {std::filesystem::current_path(), 176}};
    for (const auto& [base, row_bytes] : runs) {
        const std::filesystem::path dir = base / ("basalt_ple_conc_" + tag);
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (ec) {
            std::fprintf(stderr, "cannot create temp dir %s: %s\n", dir.string().c_str(), ec.message().c_str());
            return 2;
        }
        const int rc = run(dir, row_bytes);
        std::filesystem::remove_all(dir, ec);
        if (rc != 0) return rc;
    }
    return 0;
}
