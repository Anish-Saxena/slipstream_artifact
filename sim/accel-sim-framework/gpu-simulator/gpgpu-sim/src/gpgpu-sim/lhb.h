// LHB (Local High-bandwidth Buffer) — page-level staging cache between GPU and HBF.
// Shared by H3 (LRU, 80MB full / 10MB scaled) and Tactile (FIFO, 20MB full / 2.5MB scaled).
// One LHB instance per HBM stack. Multiple memory partitions (channels) share the same LHB.
//
// Supports both fully-associative (assoc=0) and set-associative (assoc>0) modes.
// Set-associative: num_sets = capacity / assoc, set = page_addr % num_sets, LRU within set.

#ifndef LHB_H
#define LHB_H

#include <cstdio>
#include <cstdlib>
#include <cstdarg>
#include <deque>
#include <list>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// ========== Global page lifecycle trace ==========
// Auto-discovers first N NACKed pages and logs every event across all modules.
// Enable: PAGE_TRACE_COUNT=10 (env var, default 0 = disabled)
struct page_trace_t {
  std::unordered_set<unsigned long long> pages;
  FILE *file = nullptr;
  unsigned max_pages = 0;
  bool enabled = false;

  void init() {
    const char *env = getenv("PAGE_TRACE_COUNT");
    if (!env) return;
    max_pages = (unsigned)atoi(env);
    if (max_pages == 0) return;
    file = fopen("page_trace.csv", "w");
    if (file) {
      fprintf(file, "cycle,event,page,sm_or_partition,detail\n");
      enabled = true;
    }
  }
  void close() {
    if (file) { fflush(file); fclose(file); file = nullptr; }
  }
  bool is_traced(unsigned long long page) const {
    return enabled && !pages.empty() && pages.count(page);
  }
  // Add a page to the traced set. Returns true if added (or already present).
  bool add_page(unsigned long long page) {
    if (!enabled) return false;
    if (pages.count(page)) return true;
    if (pages.size() >= max_pages) return false;
    pages.insert(page);
    return true;
  }
  void log(unsigned long long cycle, const char *event,
           unsigned long long page, int id, const char *fmt, ...) {
    if (!file || pages.empty() || !pages.count(page)) return;
    fprintf(file, "%llu,%s,0x%llx,%d,", cycle, event, page, id);
    va_list ap;
    va_start(ap, fmt);
    vfprintf(file, fmt, ap);
    va_end(ap);
    fprintf(file, "\n");
    fflush(file);
  }
};

extern page_trace_t g_page_trace;

enum lhb_policy_t { LHB_LRU = 0, LHB_FIFO = 1 };

class lhb_t {
 public:
  lhb_t(unsigned capacity_pages, lhb_policy_t policy, unsigned stack_id,
         unsigned assoc = 0);
  ~lhb_t() {}

  // Check if a 4KB page is present in the LHB.
  bool lookup(unsigned long long page_addr) const;

  // Install a page in the LHB. Evicts if full.
  // Returns true if an eviction occurred.
  bool install(unsigned long long page_addr, unsigned long long cycle);

  // Update LRU timestamp on access (no-op for FIFO).
  void touch_access(unsigned long long page_addr, unsigned long long cycle);

  // Remove a specific page (for NACK recovery or explicit invalidation).
  void invalidate(unsigned long long page_addr);

  // Flush all entries (called at GRID_BARRIER — old sub-kernel's pages are useless).
  void flush();

  // Check if a page was ever installed (for eviction stall detection).
  bool was_ever_installed(unsigned long long page_addr) const;

  // --- Demand-gated prefetch ---
  // Returns how many prefetches can be launched (= num_accessed - inflight_prefetches).
  unsigned prefetch_slots_available() const;
  // Install a prefetch page by evicting the oldest accessed page.
  // Returns true if installed, false if no accessed victim available.
  bool install_prefetch(unsigned long long page_addr, unsigned long long cycle);
  // S36 backpressure: evict the oldest-installed unconsumed page (demand must fill).
  bool evict_oldest_unconsumed(unsigned long long current_cycle);
  unsigned long long get_fill_drops() const { return m_fill_drops; }
  unsigned long long get_demand_forced_evicts() const { return m_demand_forced_evicts; }
  unsigned get_num_accessed() const { return m_num_accessed; }
  unsigned get_inflight_prefetches() const { return m_inflight_prefetches; }
  void inc_inflight_prefetches() { m_inflight_prefetches++; }

  // --- Stack-wide in-flight page tracking ---
  bool is_page_inflight(unsigned long long page_addr) const;
  unsigned long long mark_inflight(unsigned long long page_addr,
                                   unsigned long long ready_cycle);
  void mark_inflight_demand_touched(unsigned long long page_addr);
  // --- S48 forward-at-install: a partition that parks a demand on an in-flight
  // page asks to be told when that page is actually installed. Only pages
  // registered here are tracked, so flag-off behaviour is untouched.
  void want_install_notice(unsigned long long page_addr);
  bool has_install_notice(unsigned long long page_addr) const {
    return m_install_notice.count(page_addr) > 0;
  }
  void schedule_install(unsigned long long page_addr,
                        unsigned long long ready_cycle,
                        bool is_demand = false);
  unsigned process_pending_installs(unsigned long long current_cycle,
                                    bool demand_gated = false,
                                    unsigned live_evict = 0,
                                    bool h3_backpressure = false);

  // --- Live-aware eviction (S30) ---
  // Install evicting only a dead page. Mode 1: dead = accessed (first demand
  // touch). Mode 2: dead = fully consumed (lines_seen >= dead-lines threshold,
  // default 128 32B sectors/page); hardware = 7-bit counter per entry.
  // Victim = oldest dead entry in FIFO order (hardware: head of a dead-page
  // queue, one list-move when the entry crosses the dead test). Returns
  // false = no dead victim, caller defers the install (page stays pending;
  // PN held; the SM window backpressures the touch stream). FA mode only;
  // SA falls back to install().
  bool install_live_aware(unsigned long long page_addr, unsigned long long cycle,
                          unsigned mode, bool is_retry = false);
  void set_live_evict_timeout(unsigned t) { m_live_evict_timeout = t; }
  void set_dead_lines(unsigned n) { m_dead_lines = n; }
  // Mode 3 (drop-and-refetch): retry flight time for a dropped arrival
  void set_retry_latency(unsigned long long t) { m_retry_latency = t; }
  void set_stage_slots(unsigned k) { m_stage_slots = k; }

  // --- S54-S3 shared-page priority eviction ---
  // A page is SHARED once STAGEs from two different SMs reach the buffer
  // (the second coalesces with the in-flight fetch or hits the resident
  // page; the buffer ACKs each requester anyway). Record = first requester
  // SM + shared bit, from the first STAGE until the page is evicted. The
  // live-aware victim is the oldest dead UNSHARED page; a dead shared page
  // only when no unshared page is dead (hardware: two dead-page FIFOs). A
  // NACK re-touch comes from the same SM, so it never marks.
  void set_shared_priority(bool on) { m_shared_priority = on; }
  void note_stage(unsigned long long page_addr, unsigned sm) {
    if (!m_shared_priority) return;
    auto r = m_share.emplace(page_addr, share_t{sm, false});
    if (!r.second && !r.first->second.shared && r.first->second.first_sm != sm) {
      r.first->second.shared = true;
      m_shared_marks++;
    }
  }
  // S54-S4: resident composition {unaccessed, partial (accessed, not dead),
  // dead unshared, dead shared} (shared known only with shared priority on).
  void composition(unsigned c[4]) const {
    c[0] = c[1] = c[2] = c[3] = 0;
    for (const auto &kv : m_fa_entries) {
      const entry_t &e = kv.second;
      if (e.lines_seen >= m_dead_lines) c[is_shared(kv.first) ? 3 : 2]++;
      else if (e.accessed) c[1]++;
      else c[0]++;
    }
  }
  bool is_shared(unsigned long long page_addr) const {
    auto it = m_share.find(page_addr);
    return it != m_share.end() && it->second.shared;
  }
  unsigned long long get_stage_installs() const { return m_stage_installs; }
  unsigned get_stage_hwm() const { return m_stage_hwm2; }
  unsigned long long get_live_evict_deferrals() const { return m_live_evict_deferrals; }
  unsigned long long get_live_evict_forced() const { return m_live_evict_forced; }
  unsigned long long get_drops() const { return m_drops; }
  unsigned get_drop_unique() const { return (unsigned)m_retry_counts.size(); }
  unsigned get_retry_max() const { return m_retry_max; }
  unsigned long long get_preempts() const { return m_preempts; }
  bool is_retry_outstanding(unsigned long long page) const {
    return m_retry_outstanding.count(page) > 0;
  }
  void clear_retry_outstanding(unsigned long long page) {
    m_retry_outstanding.erase(page);
  }
  unsigned get_pending_hwm() const { return m_pending_hwm; }
  // Staging = pending installs whose HBF flight completed but that wait for a
  // dead victim (the honest SRAM cost of deferral). Sampled from DIAG.
  void sample_staging(unsigned long long now) {
    unsigned overdue = 0;
    for (const auto &q : m_pending_install_queues)
      for (const auto &pr : q)
        if (pr.second <= now) overdue++;
    if (overdue > m_staging_hwm) m_staging_hwm = overdue;
  }
  unsigned get_staging_hwm() const { return m_staging_hwm; }

  // Rate-limit installs: one page per interval per channel (models HBF→LHB write BW).
  void set_install_interval(unsigned interval) { m_install_interval = interval; }

  // Rate-limit reads: one 128B line per interval per channel (models LHB read BW).
  void set_read_interval(unsigned interval) { m_read_interval = interval; }

  // Configure banked BW (N channels). Must be called before set_read/install_interval.
  void set_num_channels(unsigned n) {
    m_num_channels = n;
    m_next_read_cycle.assign(n, 0);
    m_next_install_cycle.assign(n, 0);
    m_pending_install_queues.resize(n);
    m_ch_xfers.assign(n, 0);
    m_ch_reads.assign(n, 0);
    m_hash_bits = 1;
    while ((1u << m_hash_bits) < n) m_hash_bits++;
  }
  unsigned get_num_channels() const { return m_num_channels; }

  // S54-S2: channel (install) / bank (read) of a key: a page number for
  // installs, a 128B line number for reads. 0 = key % N (legacy); 1 = XOR
  // fold of the key's ceil(log2 N)-bit fields, then % N, so page or line
  // strides that are multiples of N still spread over all channels.
  void set_channel_hash(unsigned h) { m_channel_hash = h; }
  unsigned channel_of(unsigned long long key) const {
    if (!m_channel_hash) return (unsigned)(key % m_num_channels);
    unsigned long long h = 0, mask = (1ULL << m_hash_bits) - 1;
    for (; key; key >>= m_hash_bits) h ^= key & mask;
    return (unsigned)(h % m_num_channels);
  }

  // Returns the ready cycle for a read on the channel determined by page_addr.
  // Uses page_addr directly (which is addr >> 12) — different pages map to different
  // channels, but all lines within a page share one channel (correct: same SRAM bank).
  // To spread lines within a page across channels, callers can pass the line address
  // instead (addr >> 7) for read operations.
  unsigned long long bw_throttle_read(unsigned long long now, unsigned long long addr_key) {
    unsigned ch = channel_of(addr_key);
    m_ch_reads[ch]++;  // S54 telemetry (print-only)
    unsigned long long ready = (now > m_next_read_cycle[ch]) ? now : m_next_read_cycle[ch];
    m_next_read_cycle[ch] = ready + m_read_interval;
    return ready;
  }

  // Check if a page is still waiting for BW-limited install.
  bool is_install_pending(unsigned long long page_addr) const {
    return m_pending_install_set.count(page_addr) > 0;
  }

  unsigned get_pending_install_count() const {
    return (unsigned)m_pending_install_set.size();
  }
  unsigned get_inflight_count() const {
    return (unsigned)m_inflight_pages.size();
  }

  // Purge inflight entries whose ready_cycle has passed (for HBF-naive
  // where schedule_install is skipped and process_pending_installs won't clean up).
  void purge_expired_inflight(unsigned long long current_cycle) {
    auto it = m_inflight_pages.begin();
    while (it != m_inflight_pages.end()) {
      if (it->second <= current_cycle)
        it = m_inflight_pages.erase(it);
      else
        ++it;
    }
  }

  // Stats
  unsigned long long get_hits() const { return m_hits; }
  unsigned long long get_misses() const { return m_misses; }
  unsigned long long get_evictions() const { return m_evictions; }
  unsigned long long get_installs() const { return m_installs; }
  unsigned long long get_prefetch_gated() const { return m_prefetch_gated; }
  unsigned get_occupancy() const { return m_total_entries; }
  unsigned get_capacity() const { return m_capacity; }

  void dump_stats(FILE *fp) const;
  void dump_residence_stats(FILE *fp) const;
  void dump_channel_stats(FILE *fp) const;  // S54 per-channel balance

 private:
  unsigned m_capacity;       // max number of 4KB pages
  unsigned m_assoc;          // 0 = fully-associative, >0 = N-way set-associative
  unsigned m_num_sets;       // capacity / assoc (1 for FA)
  lhb_policy_t m_policy;
  unsigned m_stack_id;
  unsigned m_total_entries;  // current total occupancy across all sets

  struct entry_t {
    unsigned long long page_addr;
    unsigned long long install_cycle;
    unsigned long long last_access_cycle;  // for LRU
    bool accessed;  // true if any demand load has touched this page
    unsigned lines_seen = 0;  // 32B sectors served (live-evict mode 2 dead test)
  };

  // --- Fully-associative mode (assoc == 0) ---
  std::unordered_map<unsigned long long, entry_t> m_fa_entries;  // page_addr → entry
  std::deque<unsigned long long> m_fa_fifo_order;  // FIFO insertion order

  // --- Set-associative mode (assoc > 0) ---
  // Each set is a list of entries (front = MRU for LRU / oldest for FIFO).
  // m_sa_sets[set_idx] = list of entries. m_sa_index maps page_addr → (set, iterator).
  struct sa_set_t {
    std::list<entry_t> entries;
  };
  std::vector<sa_set_t> m_sa_sets;
  std::unordered_map<unsigned long long, std::list<entry_t>::iterator> m_sa_index;

  unsigned get_set_idx(unsigned long long page_addr) const {
    return (unsigned)(page_addr % m_num_sets);
  }

  // FA helpers
  unsigned long long find_lru_victim_fa() const;

  // Tracking
  std::unordered_set<unsigned long long> m_ever_installed;
  std::unordered_map<unsigned long long, unsigned long long> m_inflight_pages;
  // Per-channel FIFO install queues: pages installed in touch order per channel.
  // Ensures pages that are touched first get installed first on each channel,
  // aligning install order with demand order.
  std::vector<std::deque<std::pair<unsigned long long, unsigned long long>>> m_pending_install_queues;  // [channel] → deque of (page_addr, ready_cycle)
  std::unordered_set<unsigned long long> m_pending_install_set;  // O(1) membership check
  std::unordered_set<unsigned long long> m_pending_demand;  // S36: pending installs that came from demand misses
  std::unordered_map<unsigned long long, unsigned> m_inflight_demand_touched;  // page -> sectors served while inflight
  std::unordered_set<unsigned long long> m_notice_wanted;                    // S48: parked pages awaiting install
  std::unordered_map<unsigned long long, unsigned long long> m_install_notice;  // S48: page -> install cycle
  void note_install(unsigned long long page_addr, unsigned long long cycle) {
    if (m_notice_wanted.erase(page_addr)) m_install_notice[page_addr] = cycle;
  }

  // Demand-gated prefetch counters
  unsigned m_num_accessed;         // pages in LHB with accessed=true
  unsigned m_inflight_prefetches;  // prefetches launched but not yet installed

  // Banked BW rate-limiting: N channels, each with independent counters.
  // Channel = channel_of(page_addr) (page_addr % m_num_channels unless S2 hash).
  unsigned m_num_channels = 1;
  unsigned m_channel_hash = 0;  // S54-S2: 0 = mod, 1 = XOR fold
  unsigned m_hash_bits = 1;     // ceil(log2 m_num_channels), >= 1
  std::vector<unsigned long long> m_ch_xfers;  // S54: link transfers per channel
  std::vector<unsigned long long> m_ch_reads;  // S54: sector reads per bank

  // Install rate-limiting (models HBF→LHB write BW for page fills)
  unsigned m_install_interval = 0;                    // per-channel DRAM cycles between installs
  std::vector<unsigned long long> m_next_install_cycle;  // [m_num_channels]

  // Read rate-limiting (models LHB read BW for demand reads)
  unsigned m_read_interval = 1;                       // per-channel DRAM cycles between 128B reads
  std::vector<unsigned long long> m_next_read_cycle;     // [m_num_channels]

  // Stats
  unsigned long long m_hits;
  unsigned long long m_misses;
  unsigned long long m_evictions;
  unsigned long long m_evictions_unaccessed;  // evicted before any demand load accessed
  unsigned long long m_installs;
  unsigned long long m_prefetch_gated;  // prefetch stalls due to no accessed pages
  unsigned long long m_fill_drops = 0;           // S36: prefetch arrivals dropped at fill (no slot)
  unsigned long long m_demand_forced_evicts = 0; // S36: unconsumed pages evicted for demand fills

  // Live-aware eviction (S30)
  unsigned m_live_evict_timeout = 0;             // 0 = never force
  unsigned m_dead_lines = 128;                   // sectors for mode-2 dead test
  unsigned long long m_live_evict_deferrals = 0; // install attempts deferred (no dead victim)
  unsigned long long m_live_evict_forced = 0;    // timeout-forced baseline evictions
  unsigned m_pending_hwm = 0;                    // pending-install HWM (flight + staging)
  unsigned m_staging_hwm = 0;                    // overdue-pending HWM (sampled)
  // Mode 3: drop-and-refetch (arrival with no dead victim is DISCARDED and
  // its read re-enqueued with a fresh flight; wasted link slot is charged).
  // Demand-order priority (v2, prevents retry livelock): deaths are BANKED
  // for outstanding retries (fresh arrivals only claim deaths in excess of
  // the retry count), and a returning retry that still finds none PREEMPTS
  // the youngest unaccessed live resident, which re-flies as a retry itself
  // (wound-wait: oldest-need wins, youngest-future re-flies; NACK-free via
  // the inflight-coalesce path). All state below is tag-scale, no data held.
  unsigned long long m_retry_latency = 30240;    // DRAM cy; set from hbf_latency
  unsigned long long m_drops = 0;                // discarded arrivals
  unsigned long long m_preempts = 0;             // youngest-live preemptions
  unsigned m_retry_max = 0;                      // worst retries for one page
  unsigned m_num_dead = 0;                       // resident entries past the dead test
  std::unordered_map<unsigned long long, unsigned> m_retry_counts;  // page -> drops (stats only)
  std::unordered_set<unsigned long long> m_retry_outstanding;  // dropped, not yet installed
  std::unordered_map<unsigned long long, unsigned> m_evicted_partial;  // preempted page -> sectors already served (rides the tag in HW)

  // Mode 3 + staging (S30): a BOUNDED K-slot landing buffer (the link's RX
  // slots; K x 4KB of declared SRAM). An arrival with no available death
  // stages if a slot is free — the channel unblocks behind it — else drops.
  // Staged pages install with priority as deaths occur (FIFO among staged).
  unsigned m_stage_slots = 0;                    // K; 0 = pure drop-and-refetch
  std::deque<unsigned long long> m_staged;       // staged pages, FIFO
  std::unordered_set<unsigned long long> m_staged_set;
  unsigned long long m_stage_installs = 0;       // installs served from staging
  unsigned m_stage_hwm2 = 0;                     // max staged occupancy

  // S54-S3 shared-page records (only with m_shared_priority)
  struct share_t {
    unsigned first_sm;
    bool shared;
  };
  bool m_shared_priority = false;
  std::unordered_map<unsigned long long, share_t> m_share;
  unsigned long long m_shared_marks = 0;     // pages marked shared
  unsigned long long m_evict_dead_shared = 0;    // live-aware victims, shared
  unsigned long long m_evict_dead_unshared = 0;  // live-aware victims, unshared
  void forget_share(unsigned long long page_addr) {
    if (m_shared_priority) m_share.erase(page_addr);
  }

  // Common install bookkeeping: credit wire-served sectors + preserved
  // partial counts, maintain accessed/dead counters.
  void seed_entry(entry_t &e, unsigned long long page_addr);
  // Remove-side bookkeeping for the dead counter.
  void note_entry_removed(const entry_t &e) {
    if (e.lines_seen >= m_dead_lines && m_num_dead > 0) m_num_dead--;
  }

  // Residence time tracking (install → eviction, 1K-cycle buckets)
  std::map<unsigned, unsigned> m_residence_hist;          // all evictions
  std::map<unsigned, unsigned> m_residence_hist_accessed;  // evictions of accessed pages
  std::map<unsigned, unsigned> m_residence_hist_unaccessed; // evictions of unaccessed pages
  unsigned long long m_residence_total = 0;
  unsigned long long m_residence_max = 0;
  unsigned long long m_residence_min = ~0ULL;
};

#endif  // LHB_H
