// Ramulator2-backed DRAM controller adapter for GPGPU-Sim.
// Subclasses dram_t, delegates memory requests to Ramulator2 via C wrapper.

#ifndef RAMULATOR_DRAM_H
#define RAMULATOR_DRAM_H

#include <deque>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>
#include "dram.h"
#include "ramulator2_wrapper.h"

class mem_fetch;
class memory_config;
class memory_stats_t;
class memory_partition_unit;
class gpgpu_sim;

class ramulator_dram : public dram_t {
 public:
  ramulator_dram(unsigned partition_id, const memory_config *config,
                 memory_stats_t *stats, memory_partition_unit *mp,
                 gpgpu_sim *gpu);
  ~ramulator_dram() override;

  void push(mem_fetch *mf) override;
  void cycle() override;
  bool h3_fair_turn(const mem_fetch *pf) const;  // S55 fair H3 drain
  bool full(bool is_write) const override;
  bool returnq_full() const override;
  mem_fetch *return_queue_top() override;
  mem_fetch *return_queue_pop() override;
  void set_dram_power_stats(unsigned &cmd, unsigned &activity, unsigned &nop,
                            unsigned &act, unsigned &pre, unsigned &rd,
                            unsigned &wr, unsigned &wr_WB,
                            unsigned &req) const override;

  void dump_stats() const;       // write per-partition stats to file
  ramulator2_handle m_ramulator;  // public for atexit handler access

 private:
  static void completion_callback(long long addr, void *payload);
  bool try_send(mem_fetch *mf);  // attempt ramulator2_send, return success
  void write_csv_sample();       // write one row to CSV trace file
  std::deque<mem_fetch *> m_return_queue;
  std::deque<mem_fetch *> m_retry_buffer;  // requests rejected by Ramulator2
  unsigned m_queue_limit;
  unsigned m_returnq_limit;  // max return queue size (backpressure, matches dram_t)

  // Stats
  unsigned long long m_n_rd;
  unsigned long long m_n_wr;
  unsigned long long m_n_nop;
  unsigned long long m_n_act;
  unsigned long long m_n_cycles;       // total dram cycles (cycle() calls)
  unsigned long long m_n_retries;      // times a request was retried
  unsigned long long m_n_retry_cycles; // cycles with non-empty retry buffer
  unsigned long long m_n_callbacks;    // total completion callbacks received

  // Per-window stats (reset each CSV sample interval)
  unsigned long long m_window_rd;
  unsigned long long m_window_wr;

  // Response delay staging queue (page-level delay)
  // When a page is first delayed, all subsequent responses to the same page
  // are held until the page's release cycle. Timer starts on first hit.
  std::deque<std::pair<mem_fetch *, unsigned long long>> m_staging_queue;
  // S48 forward-at-install (-gpgpu_hbf_forward_at_install): demands parked on
  // a page that has not been installed yet, released when it installs.
  struct parked_page_t {
    class lhb_t *lhb;
    std::vector<mem_fetch *> mfs;
  };
  std::unordered_map<unsigned long long, parked_page_t> m_parked;
  unsigned long long m_park_n = 0, m_park_released = 0, m_park_reissued = 0,
                     m_park_wait_sum = 0;
  void park_until_install(mem_fetch *mf, unsigned long long page, class lhb_t *lhb);
  void release_parked();
  std::unordered_map<unsigned long long, unsigned long long> m_delayed_pages;
  // m_delayed_pages: page_number → release_cycle
  unsigned long long m_delay_dram_cycles;
  unsigned m_delay_page_shift;  // log2(page_size), default 12 for 4KB
  float m_delay_prob;
  std::mt19937 m_delay_rng;
  std::uniform_real_distribution<float> m_delay_dist;
  unsigned long long m_n_delayed;       // total delayed responses
  unsigned long long m_n_delayed_pages; // distinct pages delayed
  unsigned long long m_window_delayed;

  // HBF (High-Bandwidth Flash) page-level delay
  // Deterministic: ALL weight (MEM_HBF) responses get fixed latency.
  // Page-level coalescing: first line triggers fetch, subsequent lines
  // to same page see the same release cycle (not current + latency).
  bool m_hbf_enabled;
  unsigned long long m_hbf_latency_dram_cycles;  // 20us in DRAM ticks
  // HBF stats
  unsigned long long m_hbf_page_fetches;    // unique HBF page fetches
  unsigned long long m_hbf_line_responses;  // total HBF cache line responses
  unsigned long long m_hbf_coalesced;       // lines that coalesced with existing page fetch
  unsigned long long m_hbf_window_fetches;
  unsigned long long m_hbf_window_responses;

  // LHB (Local High-bandwidth Buffer) — per-stack, shared across channels
  class lhb_t *m_stack_lhb;       // read buffer (demand reads from here)
  class lhb_t *m_stack_lhb_fill;  // fill buffer (prefetch writes here; NULL if single-buffer)
  unsigned m_stack_id;

  // LHB read BW is now per-stack (on lhb_t::m_next_read_cycle / m_read_interval).

  // LHB stats (three-way classification for demand weight loads)
  unsigned long long m_lhb_hits;          // page in LHB → no delay
  unsigned long long m_access_stalls;     // page being fetched (prefetch in flight) → wait
  unsigned long long m_eviction_stalls;   // page not in LHB or in-flight → was evicted or never prefetched

  // Queuing delay telemetry: tracks how long BW-limited responses wait in staging queue
  unsigned long long m_total_queue_delay;  // sum of (ready_cycle - current_cycle) for all BW-limited responses
  unsigned long long m_max_queue_delay;    // max single response delay
  unsigned long long m_bw_limited_count;   // number of responses that waited (ready > current)

  // H3 prefetch queue pointer (points to gpu->m_prefetch_queues[partition_id])
  std::deque<class mem_fetch *> *m_prefetch_queue;
  unsigned m_prefetch_interval;          // DRAM cycles between prefetch drains (BW-limited)
  unsigned long long m_next_prefetch_cycle;  // next cycle a prefetch can drain

  // Tactile: pending PRESENT notifications to generate when LHB install completes
  struct present_notify_t {
    unsigned long long page_addr;
    unsigned sm_id;
    unsigned tpc_id;
    unsigned long long ready_cycle;
  };
  std::deque<present_notify_t> m_pending_present_notifications;
  unsigned long long m_touch_requests;  // stat: total touch requests handled
  unsigned long long m_touch_lhb_hits;  // touch requests satisfied from LHB (no Ramulator2)
  unsigned long long m_nack_recoveries; // Tactile NACKs sent (page evicted before demand)

  // HBF lifecycle window counters (reset every CSV_SAMPLE_INTERVAL)
  unsigned long long m_window_hbf_arrivals = 0;   // weight reqs entering staging_queue
  unsigned long long m_window_hbf_drains = 0;     // staging_queue → return_queue
  unsigned long long m_window_return_pops = 0;    // return_queue → L2
  unsigned long long m_window_hbf_installs = 0;   // pages installed into LHB
  unsigned m_window_returnq_peak = 0;             // max return_queue depth in window

  void write_hbf_trace_row(mem_fetch *mf, unsigned long long drain_cycle);
};

#endif  // RAMULATOR_DRAM_H
