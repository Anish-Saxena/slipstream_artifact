// Ramulator2-backed DRAM controller adapter for GPGPU-Sim.

#include "ramulator_dram.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "gpu-sim.h"
#include "l2cache.h"
#include "lhb.h"
#include "mem_fetch.h"
#include "mem_latency_stat.h"

// Static registry of all ramulator_dram instances for atexit stats dump.
// GPGPU-Sim calls exit() on completion, so heap object destructors never run.
// We register an atexit handler (once) to dump stats for all partitions.
static std::vector<ramulator_dram *> s_all_instances;
static bool s_atexit_registered = false;

// CSV trace file (opened once by partition 0, shared across all partitions)
static FILE *s_csv_file = NULL;

// H3 timeline telemetry log (opened once by partition 0)
static FILE *s_h3_timeline = NULL;
static unsigned long long s_h3_events = 0;

// Per-request HBF lifecycle trace (opened once by partition 0, env-gated)
static FILE *s_hbf_trace_file = NULL;
static int s_hbf_trace_mode = -1;  // -1=off
static const unsigned CSV_SAMPLE_INTERVAL = 1000;  // sample every N DRAM cycles
// Sample partitions spread across 40 controllers
static const unsigned CSV_SAMPLE_PARTITIONS[] = {0, 1, 2, 3};
static const unsigned CSV_NUM_SAMPLE = 4;


static void ramulator_dram_atexit() {
  if (s_hbf_trace_file) {
    fflush(s_hbf_trace_file);
    fclose(s_hbf_trace_file);
    s_hbf_trace_file = NULL;
  }
  if (s_h3_timeline) {
    fclose(s_h3_timeline);
    s_h3_timeline = NULL;
  }
  if (s_csv_file) {
    fclose(s_csv_file);
    s_csv_file = NULL;
  }
  for (auto *inst : s_all_instances) {
    inst->dump_stats();
    if (inst->m_ramulator) {
      ramulator2_finalize(inst->m_ramulator);
    }
  }
}

ramulator_dram::ramulator_dram(unsigned partition_id,
                               const memory_config *config,
                               memory_stats_t *stats,
                               memory_partition_unit *mp, gpgpu_sim *gpu)
    : dram_t(partition_id, config, stats, mp, gpu),
      m_ramulator(NULL),
      m_queue_limit(0),
      m_n_rd(0),
      m_n_wr(0),
      m_n_nop(0),
      m_n_act(0),
      m_n_cycles(0),
      m_n_retries(0),
      m_n_retry_cycles(0),
      m_n_callbacks(0),
      m_window_rd(0),
      m_window_wr(0),
      m_delay_dram_cycles(0),
      m_delay_page_shift(12),
      m_delay_prob(0.0f),
      m_delay_rng(42 + partition_id),
      m_delay_dist(0.0f, 1.0f),
      m_n_delayed(0),
      m_n_delayed_pages(0),
      m_window_delayed(0),
      m_hbf_enabled(false),
      m_hbf_latency_dram_cycles(0),
      m_hbf_page_fetches(0),
      m_hbf_line_responses(0),
      m_hbf_coalesced(0),
      m_hbf_window_fetches(0),
      m_hbf_window_responses(0) {
  assert(config->m_use_ramulator2);
  assert(config->m_ramulator2_config && config->m_ramulator2_config[0] != '\0');

  // Tell Ramulator2 which partition this is, so per-request channel tracing
  // can filter to the correct instance (each instance is a single-channel system).
  char buf[32];
  snprintf(buf, sizeof(buf), "%u", partition_id);
  setenv("RAMULATOR2_THIS_PARTITION", buf, 1);

  m_ramulator = ramulator2_create(config->m_ramulator2_config);
  if (!m_ramulator) {
    fprintf(stderr,
            "RAMULATOR2: Failed to create instance for partition %u "
            "with config %s\n",
            partition_id, config->m_ramulator2_config);
    abort();
  }

  // Queue limit: how many requests GPGPU-Sim can have in-flight to Ramulator2
  // before the partition reports full. Must not exceed Ramulator2's internal
  // ReqBuffer::max_size (per read/write buffer). Requests rejected by R2
  // go into a retry buffer and are re-sent on subsequent cycles.
  m_queue_limit = 512;

  // Return queue limit: match dram_t's returnq size for backpressure.
  // dram_t::cycle() stops processing when returnq is full, preventing
  // completed responses from piling up faster than they can drain.
  // When HBF is enabled, the staging queue can hold thousands of responses
  // waiting for 20us+ HBF delay, so we must not count staging entries
  // against the backpressure limit (they'll drain when ready).
  m_returnq_limit = config->gpgpu_dram_return_queue_size;
  if (m_returnq_limit == 0) m_returnq_limit = 1024;

  // Response delay configuration
  m_delay_prob = config->m_ramulator2_response_delay_prob;
  if (m_delay_prob > 0.0f && config->m_ramulator2_response_delay_ns > 0) {
    // Convert ns to gpgpu-sim DRAM clock ticks (m_n_cycles counts these).
    // dram_period is in seconds (e.g. 1/1512MHz = 6.614e-10s = 0.6614 ns).
    double dram_period_ns = gpu->get_config().get_dram_period() * 1e9;
    m_delay_dram_cycles =
        (unsigned long long)((double)config->m_ramulator2_response_delay_ns / dram_period_ns);
    if (partition_id == 0) {
      fprintf(stdout,
              "RAMULATOR2: Page-level response delay enabled: prob=%.4f ns=%u "
              "dram_period_ns=%.4f dram_cycles=%llu page_size=%uB\n",
              m_delay_prob, config->m_ramulator2_response_delay_ns,
              dram_period_ns, m_delay_dram_cycles,
              1u << m_delay_page_shift);
    }
  }

  // HBF configuration
  m_hbf_enabled = config->m_hbf_enabled;
  if (m_hbf_enabled && config->m_hbf_latency_ns > 0) {
    double dram_period_ns = gpu->get_config().get_dram_period() * 1e9;
    m_hbf_latency_dram_cycles =
        (unsigned long long)((double)config->m_hbf_latency_ns / dram_period_ns);
    if (partition_id == 0) {
      fprintf(stdout,
              "HBF: Enabled with latency=%uns (%llu dram_cycles), "
              "%zu weight range(s)\n",
              config->m_hbf_latency_ns, m_hbf_latency_dram_cycles,
              config->m_weight_ranges.size());
    }
  }

  // LHB setup: point to this partition's stack LHB
  m_stack_lhb = NULL;
  m_stack_lhb_fill = NULL;
  m_stack_id = 0;
  m_lhb_hits = 0;
  m_access_stalls = 0;
  m_eviction_stalls = 0;
  m_total_queue_delay = 0;
  m_max_queue_delay = 0;
  m_bw_limited_count = 0;
  m_prefetch_queue = NULL;
  if ((config->m_lhb_enabled || config->m_hbf_ideal || config->m_hbf_enabled) &&
      !gpu->m_stack_lhb.empty()) {
    unsigned cps = config->m_channels_per_stack;
    if (cps == 0) cps = 1;
    m_stack_id = partition_id / cps;
    if (m_stack_id < gpu->m_stack_lhb.size()) {
      m_stack_lhb = gpu->m_stack_lhb[m_stack_id];
    }
    if (config->m_lhb_double_buffer && m_stack_id < gpu->m_stack_lhb_fill.size()) {
      m_stack_lhb_fill = gpu->m_stack_lhb_fill[m_stack_id];
    }
    if (partition_id == 0) {
      fprintf(stdout, "LHB: Partition %u -> Stack %u (channels_per_stack=%u)%s\n",
              partition_id, m_stack_id, cps,
              config->m_lhb_double_buffer ? " [DOUBLE-BUFFERED]" : "");
    }
  }
  if (config->m_h3_prefetch_enabled &&
      partition_id < gpu->m_prefetch_queues.size()) {
    m_prefetch_queue = &gpu->m_prefetch_queues[partition_id];
  }
  m_touch_requests = 0;
  m_touch_lhb_hits = 0;
  m_nack_recoveries = 0;
  m_prefetch_interval = 1;
  m_next_prefetch_cycle = 0;

  // Compute per-partition prefetch queue drain interval.
  // LHB read BW is now per-stack (on lhb_t), not per-partition.
  if (config->m_h3_prefetch_enabled || config->m_tactile_enabled ||
      config->m_lhb_enabled || config->m_hbf_enabled) {
    double dram_period_ns = gpu->get_config().get_dram_period() * 1e9;
    unsigned total_bw_gbps = config->m_total_hbf_bw_gbps;
    if (total_bw_gbps == 0) total_bw_gbps = 250;
    double bw_per_partition = (double)total_bw_gbps * 1e9 / (double)config->m_n_mem;

    // Prefetch queue drain: one 4KB page per interval (per partition)
    double page_transfer_ns = 4096.0 / bw_per_partition * 1e9;
    m_prefetch_interval = (unsigned)(page_transfer_ns / dram_period_ns);
    if (m_prefetch_interval == 0) m_prefetch_interval = 1;

    if (partition_id == 0) {
      fprintf(stdout,
              "HBF_BW: total=%u GB/s, per_partition=%.1f GB/s, "
              "prefetch_drain_interval=%u dram_cycles (LHB read BW is per-stack)\n",
              total_bw_gbps, bw_per_partition / 1e9, m_prefetch_interval);
    }
  }

  // Register for atexit stats dump
  s_all_instances.push_back(this);
  if (!s_atexit_registered) {
    atexit(ramulator_dram_atexit);
    s_atexit_registered = true;
  }

  // Open CSV trace file (partition 0 only)
  if (partition_id == 0 && !s_csv_file) {
    s_csv_file = fopen("ramulator2_trace.csv", "w");
    if (s_csv_file) {
      // Header: global metrics + per-sample-partition metrics
      fprintf(s_csv_file, "dram_cycle,gpu_cycle,gpu_insn,ipc");
      for (unsigned i = 0; i < CSV_NUM_SAMPLE; i++) {
        unsigned p = CSV_SAMPLE_PARTITIONS[i];
        fprintf(s_csv_file,
                ",p%u_bw_util,p%u_pending,p%u_retryq,p%u_returnq"
                ",p%u_rd,p%u_wr"
                ",p%u_mshr_occ,p%u_icnt_l2q,p%u_l2_dramq"
                ",p%u_dram_l2q,p%u_l2_icntq"
                ",p%u_delayed,p%u_stagingq"
                ",p%u_hbf_arrivals,p%u_hbf_drains,p%u_return_pops"
                ",p%u_hbf_installs,p%u_returnq_peak",
                p, p, p, p, p, p, p, p, p, p, p, p, p,
                p, p, p, p, p);
      }
      fprintf(s_csv_file, "\n");
      fflush(s_csv_file);
    }
  }

  // Open H3 timeline telemetry log (partition 0 only, gated by flag)
  if (partition_id == 0 && !s_h3_timeline && config->m_hbf_timeline_enabled) {
    s_h3_timeline = fopen("h3_timeline.log", "w");
    if (s_h3_timeline) {
      fprintf(s_h3_timeline,
              "event,dram_cycle,partition,page_hex,detail\n");
      fflush(s_h3_timeline);
    }
  }

  // Open per-request HBF lifecycle trace (partition 0 only, env-gated)
  if (partition_id == 0 && !s_hbf_trace_file) {
    const char *hbf_env = getenv("HBF_REQ_TRACE");
    if (hbf_env) {
      s_hbf_trace_mode = atoi(hbf_env);  // 0=all partitions, N=specific
      s_hbf_trace_file = fopen("hbf_req_trace.csv", "w");
      if (s_hbf_trace_file) {
        fprintf(s_hbf_trace_file,
                "push_cycle,ready_cycle,drain_cycle,partition,page,line_addr,"
                "path,bw_delay,staging_wait,total_delay,staging_q_depth,return_q_depth\n");
        fflush(s_hbf_trace_file);
        fprintf(stdout, "HBF_REQ_TRACE: Tracing to hbf_req_trace.csv (mode=%d)\n",
                s_hbf_trace_mode);
      }
    }
  }

  fprintf(stdout,
          "RAMULATOR2: Partition %u initialized (queue_limit=%u, config=%s)\n",
          partition_id, m_queue_limit, config->m_ramulator2_config);
}

ramulator_dram::~ramulator_dram() {
  // Stats are dumped via atexit handler (ramulator_dram_atexit) since GPGPU-Sim
  // typically calls exit() before heap destructors run. If the destructor does
  // run, finalize and destroy here; atexit handler checks m_ramulator for NULL.
  if (m_ramulator) {
    dump_stats();
    ramulator2_finalize(m_ramulator);
    ramulator2_destroy(m_ramulator);
    m_ramulator = NULL;
  }
}

void ramulator_dram::completion_callback(long long addr, void *payload) {
  mem_fetch *mf = static_cast<mem_fetch *>(payload);
  extern thread_local ramulator_dram *g_current_ramulator_dram;
  assert(g_current_ramulator_dram != NULL);
  ramulator_dram *self = g_current_ramulator_dram;

  // Match dram_t::cycle() behavior (dram.cc:306-313):
  // Writebacks (L1_WRBK_ACC, L2_WRBK_ACC) are completed directly via set_done()
  // and never enter the return queue. Reads get set_reply() and go to return queue.
  if (self->m_n_callbacks == 0) {
    fprintf(stdout, "RAMULATOR2: First callback fired for partition %u (addr=0x%llx, type=%d)\n",
            self->id, (long long)addr, mf->get_access_type());
  }
  self->m_n_callbacks++;

  if (mf->get_access_type() == L1_WRBK_ACC ||
      mf->get_access_type() == L2_WRBK_ACC) {
    self->m_memory_partition_unit->set_done(mf);
    delete mf;
  } else if (mf->get_access_type() == TOUCH_ACC) {
    // Touch/prefetch request: apply 20us HBF delay, schedule LHB install.
    unsigned long long lhb_page = mf->get_touch_phys_page();
    unsigned long long hta_page = lhb_page;
    unsigned long long ready_cycle;
    // Double-buffer: prefetch installs go to fill buffer
    lhb_t *target_lhb = (self->m_config->m_lhb_double_buffer && self->m_stack_lhb_fill)
                             ? self->m_stack_lhb_fill : self->m_stack_lhb;
    // LHB always exists for hbf_enabled modes
    if (target_lhb) {
      unsigned long long existing = target_lhb->mark_inflight(
          lhb_page, self->m_n_cycles + self->m_hbf_latency_dram_cycles);
      target_lhb->note_stage(lhb_page, mf->get_sid());  // S54-S3 (no-op off)
      if (existing > 0) {
        ready_cycle = existing;  // coalesce with existing fetch
      } else {
        ready_cycle = self->m_n_cycles + self->m_hbf_latency_dram_cycles;
        self->m_hbf_page_fetches++;
      }
      target_lhb->schedule_install(lhb_page, ready_cycle);
    } else {
      ready_cycle = self->m_n_cycles + self->m_hbf_latency_dram_cycles;
      self->m_hbf_page_fetches++;
    }
    // Tactile only: schedule PRESENT notification back to the originating SM.
    // Use hta_page (full physical) so SM's HTA recognizes the page.
    if (self->m_config->m_tactile_enabled) {
      present_notify_t pn;
      pn.page_addr = hta_page;
      pn.sm_id = mf->get_sid();
      pn.tpc_id = mf->get_tpc();
      pn.ready_cycle = ready_cycle;
      self->m_pending_present_notifications.push_back(pn);
      // DIAG: log PN creation for cross-reference with HTA events
      {
        static FILE *s_pn_log = nullptr;
        static bool s_pn_checked = false;
        if (!s_pn_checked) {
          s_pn_checked = true;
          if (getenv("PAGETRACE"))
            s_pn_log = fopen("pn_create.txt", "w");
        }
        if (s_pn_log)
          fprintf(s_pn_log, "PN_CREATE %u %llx @%llu partition=%u tpc=%u mf=%p\n",
                  pn.sm_id, pn.page_addr, self->m_n_cycles, self->id, pn.tpc_id, (void*)mf);
      }
    }
    self->m_touch_requests++;
    g_page_trace.log(self->m_n_cycles, "TOUCH_HBF_DONE", hta_page, self->id,
                      "sid=%u ready=%llu lhb_page=0x%llx",
                      mf->get_sid(), ready_cycle, lhb_page);
    // H3 timeline telemetry: prefetch completed Ramulator2, 20us delay starts
    if (s_h3_timeline) {
      fprintf(s_h3_timeline, "PREFETCH_DONE,%llu,%u,0x%llx,ready=%llu\n",
              self->m_n_cycles, self->id, lhb_page, ready_cycle);
      if (++s_h3_events % 200 == 0) fflush(s_h3_timeline);
    }
    // Touch/prefetch consumed here — does not go to return queue.
    // 32B touch = single DRAM transaction, safe to delete.
    delete mf;
  } else {
    mf->set_reply();
    // Route through staging queue with page-level delay.
    unsigned long long ready_cycle = self->m_n_cycles;

    // NOTE: MEM_HBF weight demands no longer reach Ramulator2 — all handled
    // in push() via the LHB model.  Only non-HBF (activation) reads reach here.

    // Probabilistic delay (original mechanism, independent of HBF)
    if (self->m_delay_prob > 0.0f && self->m_delay_dram_cycles > 0) {
      unsigned long long page =
          mf->get_addr() >> self->m_delay_page_shift;
      auto it = self->m_delayed_pages.find(page);
      if (it != self->m_delayed_pages.end()) {
        ready_cycle = it->second;
        self->m_n_delayed++;
        self->m_window_delayed++;
      } else if (self->m_delay_dist(self->m_delay_rng) <
                 self->m_delay_prob) {
        ready_cycle = self->m_n_cycles + self->m_delay_dram_cycles;
        self->m_delayed_pages[page] = ready_cycle;
        self->m_n_delayed++;
        self->m_n_delayed_pages++;
        self->m_window_delayed++;
      }
    }
    mf->m_hbf_push_cycle = self->m_n_cycles;
    mf->m_hbf_ready_cycle = ready_cycle;
    snprintf(mf->m_hbf_path, sizeof(mf->m_hbf_path), "CALLBACK");
    self->m_staging_queue.push_back(std::make_pair(mf, ready_cycle));
    self->m_window_hbf_arrivals++;
  }
}

// Thread-local pointer set during cycle() so callbacks can find us
thread_local ramulator_dram *g_current_ramulator_dram = NULL;

bool ramulator_dram::try_send(mem_fetch *mf) {
  int is_write = mf->get_is_write() ? 1 : 0;
  long long addr = static_cast<long long>(mf->get_partition_addr());

  int accepted =
      ramulator2_send(m_ramulator, is_write, addr, static_cast<void *>(mf),
                      completion_callback);

  if (accepted) {
    if (is_write) {
      m_n_wr++;
      m_window_wr++;
    } else {
      m_n_rd++;
      m_window_rd++;
    }
    m_n_act++;
    return true;
  }
  return false;
}

void ramulator_dram::write_hbf_trace_row(mem_fetch *mf, unsigned long long drain_cycle) {
  if (!s_hbf_trace_file) return;
  if (s_hbf_trace_mode > 0 && (int)id != s_hbf_trace_mode) return;
  unsigned long long bw_delay = mf->m_hbf_ready_cycle - mf->m_hbf_push_cycle;
  unsigned long long staging_wait = drain_cycle - mf->m_hbf_ready_cycle;
  unsigned long long total_delay = drain_cycle - mf->m_hbf_push_cycle;
  unsigned long long page = mf->get_touch_phys_page();
  unsigned long long line = mf->get_addr() >> 7;
  fprintf(s_hbf_trace_file,
          "%llu,%llu,%llu,%u,0x%llx,0x%llx,%s,%llu,%llu,%llu,%zu,%zu\n",
          mf->m_hbf_push_cycle, mf->m_hbf_ready_cycle, drain_cycle,
          id, page, line, mf->m_hbf_path,
          bw_delay, staging_wait, total_delay,
          m_staging_queue.size(), m_return_queue.size());
  static unsigned long long s_hbf_trace_count = 0;
  if (++s_hbf_trace_count % 50000 == 0) fflush(s_hbf_trace_file);
}

void ramulator_dram::push(mem_fetch *mf) {
  // HBF-ideal mode: all weight loads bypass Ramulator2 entirely.
  // Served from infinite LHB at per-stack BW (250 GB/s).
  if (m_config->m_hbf_ideal && mf->get_memory_tier() == MEM_HBF &&
      mf->get_access_type() != TOUCH_ACC && m_stack_lhb) {
    static unsigned s_ideal_count = 0;
    s_ideal_count++;
    mf->set_reply();
    unsigned long long page = mf->get_touch_phys_page();
    unsigned long long line_key = mf->get_addr() >> 7;  // 128B line for channel selection
    unsigned long long ready = m_stack_lhb->bw_throttle_read(m_n_cycles, line_key);
    unsigned long long delay = ready - m_n_cycles;
    mf->m_hbf_push_cycle = m_n_cycles;
    mf->m_hbf_ready_cycle = ready;
    snprintf(mf->m_hbf_path, sizeof(mf->m_hbf_path), "IDEAL_HIT");
    m_staging_queue.push_back(std::make_pair(mf, ready));
    m_window_hbf_arrivals++;
    m_lhb_hits++;
    m_hbf_line_responses++;
    m_hbf_window_responses++;
    if (delay > 0) {
      m_total_queue_delay += delay;
      m_bw_limited_count++;
      if (delay > m_max_queue_delay) m_max_queue_delay = delay;
    }
    if (s_ideal_count <= 5 || s_ideal_count % 10000 == 0)
      fprintf(stdout, "HBF_IDEAL_BYPASS: #%u uid=%u partition=%u cycle=%llu ready=%llu\n",
              s_ideal_count, mf->get_request_uid(), id, m_n_cycles, ready);
    if (s_h3_timeline) {
      // S48: trailing va= field (virtual 4KB page) lets a recording run be
      // mapped back to the VA-keyed weight-pages JSON (logging only).
      fprintf(s_h3_timeline, "DEMAND_PUSH,%llu,%u,0x%llx,IDEAL_HIT delay=%llu,va=0x%llx\n",
              m_n_cycles, id, page, delay,
              (unsigned long long)(mf->get_original_va() >> 12));
      if (++s_h3_events % 200 == 0) fflush(s_h3_timeline);
    }
    return;
  }

  // Tactile touch LHB-hit fast-path: if touch request hits in LHB,
  // send PRESENT_NOTIFY immediately — skip Ramulator2 + 20μs delay.
  if (m_config->m_tactile_enabled && mf->get_access_type() == TOUCH_ACC &&
      m_stack_lhb) {
    unsigned long long lhb_page = mf->get_touch_phys_page();  // original physical page for LHB
    unsigned long long hta_page = mf->get_touch_phys_page()
                                      ? mf->get_touch_phys_page()
                                      : lhb_page;
    if (m_stack_lhb->lookup(lhb_page)) {
      m_stack_lhb->note_stage(lhb_page, mf->get_sid());  // S54-S3 (no-op off)
      present_notify_t pn;
      pn.page_addr = hta_page;  // full physical for HTA
      pn.sm_id = mf->get_sid();
      pn.tpc_id = mf->get_tpc();
      pn.ready_cycle = m_n_cycles;  // immediate
      m_pending_present_notifications.push_back(pn);
      m_touch_lhb_hits++;
      g_page_trace.log(m_n_cycles, "TOUCH_LHB_HIT", hta_page, id,
                        "sid=%u immediate_pn", mf->get_sid());
      // DEBUG: skip delete to test use-after-free hypothesis
      // delete mf;
      return;
    }
  }

  // For HBF weight requests: check LHB and in-flight prefetches BEFORE Ramulator2.
  // If page is already available or being fetched, skip Ramulator2 (no BW consumed).
  if (m_hbf_enabled && mf->get_memory_tier() == MEM_HBF &&
      mf->get_access_type() != TOUCH_ACC) {  // don't intercept prefetch/touch requests
    unsigned long long page = mf->get_touch_phys_page();  // original physical page, consistent with LHB

    // Lazy init LHB pointer (partitions created before gpgpu_sim::init)
    if (!m_stack_lhb && m_config->m_lhb_enabled &&
        !m_gpu->m_stack_lhb.empty()) {
      unsigned cps = m_config->m_channels_per_stack;
      if (cps == 0) cps = 1;
      m_stack_id = id / cps;
      if (m_stack_id < m_gpu->m_stack_lhb.size())
        m_stack_lhb = m_gpu->m_stack_lhb[m_stack_id];
      if (m_config->m_lhb_double_buffer && m_stack_id < m_gpu->m_stack_lhb_fill.size())
        m_stack_lhb_fill = m_gpu->m_stack_lhb_fill[m_stack_id];
    }
    // Double-buffer: re-sync pointers (gpu-sim may have swapped them)
    if (m_config->m_lhb_double_buffer && m_stack_lhb) {
      m_stack_lhb = m_gpu->m_stack_lhb[m_stack_id];
      m_stack_lhb_fill = m_gpu->m_stack_lhb_fill[m_stack_id];
    }

    // LHB HIT: page is installed in LHB → serve at BW-limited rate, no DRAM access
    if (m_stack_lhb && m_stack_lhb->lookup(page)) {
      mf->set_reply();
      unsigned long long line_key = mf->get_addr() >> 7;
      unsigned long long ready = m_stack_lhb->bw_throttle_read(m_n_cycles, line_key);
      unsigned long long delay = ready - m_n_cycles;
      mf->m_hbf_push_cycle = m_n_cycles;
      mf->m_hbf_ready_cycle = ready;
      snprintf(mf->m_hbf_path, sizeof(mf->m_hbf_path), "LHB_HIT");
      m_staging_queue.push_back(std::make_pair(mf, ready));
      m_window_hbf_arrivals++;
      m_stack_lhb->touch_access(page, m_n_cycles);
      g_page_trace.log(m_n_cycles, "DEMAND_LHB_HIT", page, id,
                        "uid=%u sid=%u delay=%llu", mf->get_request_uid(),
                        mf->get_sid(), delay);
      m_lhb_hits++;
      m_hbf_line_responses++;
      m_hbf_window_responses++;
      if (delay > 0) {
        m_total_queue_delay += delay;
        m_bw_limited_count++;
        if (delay > m_max_queue_delay) m_max_queue_delay = delay;
      }
      if (s_h3_timeline) {
        fprintf(s_h3_timeline, "DEMAND_PUSH,%llu,%u,0x%llx,LHB_HIT delay=%llu\n",
                m_n_cycles, id, page, delay);
        if (++s_h3_events % 200 == 0) fflush(s_h3_timeline);
      }
      return;
    }

    // ACCESS STALL: check in-flight tracking in read buffer AND fill buffer.
    // The page is being fetched — coalesce. Ready when HBF delay completes AND
    // BW is available (whichever is later).
    lhb_t *inflight_lhb = nullptr;
    if (m_stack_lhb && m_stack_lhb->is_page_inflight(page)) {
      inflight_lhb = m_stack_lhb;
    } else if (m_stack_lhb_fill && m_stack_lhb_fill->is_page_inflight(page)) {
      inflight_lhb = m_stack_lhb_fill;
    }
    if (inflight_lhb) {
      unsigned long long hbf_ready = inflight_lhb->mark_inflight(page, 0);
      // Mark that demand touched this page while inflight — when it installs,
      // it should be marked accessed (prevents zombie pages in continuous stream).
      inflight_lhb->mark_inflight_demand_touched(page);
      // Access stalls don't consume LHB read BW — data arrives from HBF,
      // not from a buffer data read. Schedule at HBF ready time only.
      unsigned long long ready = std::max(hbf_ready, m_n_cycles);
      mf->set_reply();
      mf->m_hbf_push_cycle = m_n_cycles;
      mf->m_hbf_ready_cycle = ready;
      snprintf(mf->m_hbf_path, sizeof(mf->m_hbf_path), "ACCESS_STALL");
      if (m_config->m_hbf_forward_at_install)
        park_until_install(mf, page, inflight_lhb);  // S48: wait for the real install
      else
        m_staging_queue.push_back(std::make_pair(mf, ready));
      m_window_hbf_arrivals++;
      m_hbf_coalesced++;
      g_page_trace.log(m_n_cycles, "DEMAND_ACCESS_STALL", page, id,
                        "uid=%u sid=%u ready=%llu", mf->get_request_uid(),
                        mf->get_sid(), ready);
      m_access_stalls++;
      m_hbf_line_responses++;
      m_hbf_window_responses++;
      if (s_h3_timeline) {
        fprintf(s_h3_timeline, "DEMAND_PUSH,%llu,%u,0x%llx,ACCESS_STALL ready=%llu\n",
                m_n_cycles, id, page, ready);
        if (++s_h3_events % 200 == 0) fflush(s_h3_timeline);
      }
      return;
    }

    // Tactile: page not in LHB and not inflight — NACK the demand load.
    // The SM's touch engine will retrigger the touch for this page.
    // NACK goes back through L2 (nack_abort cleans up MSHR) → ICNT → SM.
    if (m_config->m_tactile_enabled) {
      {
        const char *cls = (m_stack_lhb && m_stack_lhb->was_ever_installed(page))
                              ? "EVICTION" : "COLD_MISS";
        fprintf(stderr, "NACK_GEN: uid=%u page=0x%llx va_page=0x%llx partition=%u tpc=%u sid=%u cycle=%llu "
                "reason=%s inflight_rd=%d inflight_fill=%d lhb_occ=%u/%u\n",
                mf->get_request_uid(), (unsigned long long)page,
                (unsigned long long)(mf->get_original_va() >> 12), id,
                mf->get_tpc(), mf->get_sid(), m_n_cycles,
                cls,
                m_stack_lhb ? (int)m_stack_lhb->is_page_inflight(page) : -1,
                m_stack_lhb_fill ? (int)m_stack_lhb_fill->is_page_inflight(page) : -1,
                m_stack_lhb ? m_stack_lhb->get_occupancy() : 0,
                m_stack_lhb ? m_stack_lhb->get_capacity() : 0);
      }
      mf->set_reply();
      mf->set_type(NACK_RESPONSE);
      m_return_queue.push_back(mf);
      m_nack_recoveries++;
      m_eviction_stalls++;
      // Auto-discover NACKed pages for lifecycle trace
      if (g_page_trace.add_page(page)) {
        const char *reason = (m_stack_lhb && m_stack_lhb->was_ever_installed(page))
                                 ? "EVICTION" : "COLD_MISS";
        g_page_trace.log(m_n_cycles, "NACK_GEN", page, id,
                          "uid=%u sid=%u reason=%s lhb_occ=%u/%u",
                          mf->get_request_uid(), mf->get_sid(), reason,
                          m_stack_lhb ? m_stack_lhb->get_occupancy() : 0,
                          m_stack_lhb ? m_stack_lhb->get_capacity() : 0);
      }
      if (s_h3_timeline) {
        const char *cls = (m_stack_lhb && m_stack_lhb->was_ever_installed(page))
                              ? "EVICTION_STALL" : "COLD_MISS";
        fprintf(s_h3_timeline, "DEMAND_PUSH,%llu,%u,0x%llx,NACK_%s\n",
                m_n_cycles, id, page, cls);
        if (++s_h3_events % 200 == 0) fflush(s_h3_timeline);
      }
      return;
    }

    // Demand misses LHB — fetch from HBF (20μs), install, serve at read BW.
    // All HBF modes bypass Ramulator2 (m_stack_lhb always exists for hbf_enabled).
    m_eviction_stalls++;
    unsigned long long install_ready = m_n_cycles + m_hbf_latency_dram_cycles;
    m_stack_lhb->mark_inflight(page, install_ready);
    // Only schedule LHB install for configs with a real LHB (H3/Tactile).
    // HBF-naive has no physical LHB — data comes from flash directly.
    if (m_config->m_lhb_enabled) {
      m_stack_lhb->schedule_install(page, install_ready,
                                    m_config->m_h3_prefetch_backpressure);
      // S36: demand fetches join the same slot-reservation pool the launch
      // credit checks, so prefetch launches pause while demand fills are
      // outstanding (demand has priority; credit can transiently exhaust).
      if (m_config->m_h3_prefetch_backpressure)
        m_stack_lhb->inc_inflight_prefetches();
    }
    const bool park = m_config->m_hbf_forward_at_install && m_config->m_lhb_enabled;
    unsigned long long line_key = mf->get_addr() >> 7;
    unsigned long long read_ready =
        park ? install_ready : m_stack_lhb->bw_throttle_read(install_ready, line_key);
    mf->set_reply();
    mf->m_hbf_push_cycle = m_n_cycles;
    mf->m_hbf_ready_cycle = read_ready;
    snprintf(mf->m_hbf_path, sizeof(mf->m_hbf_path), "DEMAND_MISS");
    if (park)
      park_until_install(mf, page, m_stack_lhb);  // S48: forward when installed
    else
      m_staging_queue.push_back(std::make_pair(mf, read_ready));
    m_window_hbf_arrivals++;
    m_hbf_line_responses++;
    m_hbf_window_responses++;
    m_hbf_page_fetches++;
    m_hbf_window_fetches++;
    if (s_h3_timeline) {
      const char *cls = m_stack_lhb->was_ever_installed(page)
                            ? "EVICTION_STALL" : "COLD_MISS";
      fprintf(s_h3_timeline, "DEMAND_PUSH,%llu,%u,0x%llx,%s (hbf_bypass)\n",
              m_n_cycles, id, page, cls);
      if (++s_h3_events % 200 == 0) fflush(s_h3_timeline);
    }
    return;
  }

  // Normal path: send to Ramulator2 for bandwidth modeling
  if (!try_send(mf)) {
    m_retry_buffer.push_back(mf);
  }
}

// S55 fair drain: true if no other partition holds an older queued prefetch whose
// link cadence is ready this cycle (all partitions share m_n_cycles).
bool ramulator_dram::h3_fair_turn(const mem_fetch *pf) const {
  const auto &qs = m_gpu->m_prefetch_queues;
  const auto &nc = m_gpu->m_pf_next_cycle;
  for (unsigned q = 0; q < qs.size() && q < nc.size(); q++) {
    if (q == id || qs[q].empty()) continue;
    if (qs[q].front()->m_pf_seq < pf->m_pf_seq && nc[q] <= m_n_cycles) return false;
  }
  return true;
}

void ramulator_dram::cycle() {
  // Lazy init LHB pointer (partitions created before gpgpu_sim::init).
  // Must happen before anything else in cycle() since completion_callback
  // (called from ramulator2_tick) also uses m_stack_lhb.
  // Init for all HBF/LHB modes.
  if (!m_stack_lhb && (m_config->m_lhb_enabled || m_config->m_hbf_ideal ||
      m_config->m_hbf_enabled) && !m_gpu->m_stack_lhb.empty()) {
    unsigned cps = m_config->m_channels_per_stack;
    if (cps == 0) cps = 1;
    m_stack_id = id / cps;
    if (m_stack_id < m_gpu->m_stack_lhb.size())
      m_stack_lhb = m_gpu->m_stack_lhb[m_stack_id];
    if (m_config->m_lhb_double_buffer && m_stack_id < m_gpu->m_stack_lhb_fill.size())
      m_stack_lhb_fill = m_gpu->m_stack_lhb_fill[m_stack_id];
  }
  // Double-buffer: re-sync pointers after potential swap by gpu-sim
  if (m_config->m_lhb_double_buffer && m_stack_lhb) {
    m_stack_lhb = m_gpu->m_stack_lhb[m_stack_id];
    m_stack_lhb_fill = m_gpu->m_stack_lhb_fill[m_stack_id];
  }

  // === Double-buffer mid-kernel swap ===
  // When all pages in the read buffer have been accessed by demand, swap buffers.
  // The fill buffer (with prefetched next pages) becomes the new read buffer.
  if (m_config->m_lhb_double_buffer && m_stack_lhb && id == 0) {
    unsigned occ = m_stack_lhb->get_occupancy();
    unsigned acc = m_stack_lhb->get_num_accessed();
    if (acc == occ && occ == m_stack_lhb->get_capacity()) {
      fprintf(stdout, "MID_KERNEL_SWAP: cycle=%llu occ=%u acc=%u cap=%u fill_occ=%u pend_rd=%u pend_fill=%u\n",
              m_n_cycles, occ, acc, m_stack_lhb->get_capacity(),
              m_stack_lhb_fill ? m_stack_lhb_fill->get_occupancy() : 0,
              m_stack_lhb->get_pending_install_count(),
              m_stack_lhb_fill ? m_stack_lhb_fill->get_pending_install_count() : 0);
      m_gpu->swap_lhb_buffers();
      // Re-sync local pointers
      m_stack_lhb = m_gpu->m_stack_lhb[m_stack_id];
      m_stack_lhb_fill = m_gpu->m_stack_lhb_fill[m_stack_id];
      // Clear the new fill buffer (old read, fully consumed)
      m_stack_lhb_fill->flush();
    }
  }

  // === Phase 1: Install pending LHB pages BEFORE Ramulator2 tick ===
  // This ensures pages are in LHB before completion callbacks fire,
  // so demand loads in the same cycle can see freshly installed pages.
  // Stack-wide: process_pending_installs is idempotent (each page installed once),
  // so it's safe for multiple partitions to call it per cycle.
  // Double-buffer: install into the FILL buffer (prefetch target).
  // Demand fills into read buffer happen via the normal install() path in callback.
  if (m_config->m_lhb_double_buffer && m_stack_lhb_fill) {
    unsigned installed = m_stack_lhb_fill->process_pending_installs(
        m_n_cycles, m_config->m_lhb_demand_gated, m_config->m_lhb_live_evict,
        m_config->m_h3_prefetch_backpressure);
    m_window_hbf_installs += installed;
    if (installed > 0 && s_h3_timeline) {
      fprintf(s_h3_timeline, "LHB_INSTALL_BATCH,%llu,%u,count=%u,fill_occ=%u/%u\n",
              m_n_cycles, id, installed,
              m_stack_lhb_fill->get_occupancy(), m_stack_lhb_fill->get_capacity());
      if (++s_h3_events % 200 == 0) fflush(s_h3_timeline);
    }
  } else if (m_stack_lhb) {
    unsigned installed = m_stack_lhb->process_pending_installs(
        m_n_cycles, m_config->m_lhb_demand_gated, m_config->m_lhb_live_evict,
        m_config->m_h3_prefetch_backpressure);
    m_window_hbf_installs += installed;
    if (installed > 0 && s_h3_timeline) {
      fprintf(s_h3_timeline, "LHB_INSTALL_BATCH,%llu,%u,count=%u,occ=%u/%u\n",
              m_n_cycles, id, installed,
              m_stack_lhb->get_occupancy(), m_stack_lhb->get_capacity());
      if (++s_h3_events % 200 == 0) fflush(s_h3_timeline);
    }
  }

  // S48: forward parked demands whose page has now been installed.
  if (!m_parked.empty()) release_parked();

  // HBF-naive: no installs, just purge stale inflight entries so future
  // demands to the same page correctly take a fresh 20μs miss.
  if (m_stack_lhb && !m_config->m_lhb_enabled && !m_config->m_hbf_ideal) {
    m_stack_lhb->purge_expired_inflight(m_n_cycles);
  }

  // === Phase 2: Tick Ramulator2 (fires completion callbacks) ===
  g_current_ramulator_dram = this;

  // Backpressure: only tick if return queue has room.
  // When HBF enabled, staging queue entries are timer-waiting, not real pressure.
  bool can_tick;
  if (m_hbf_enabled) {
    can_tick = m_return_queue.size() < m_returnq_limit;
  } else {
    can_tick = (m_return_queue.size() + m_staging_queue.size()) < m_returnq_limit;
  }
  if (can_tick) {
    ramulator2_tick(m_ramulator);
  }

  // Drain retry buffer after tick (completions free internal buffer slots)
  while (!m_retry_buffer.empty()) {
    if (try_send(m_retry_buffer.front())) {
      m_retry_buffer.pop_front();
      m_n_retries++;
    } else {
      break;
    }
  }

  g_current_ramulator_dram = NULL;

  // === Phase 3: Drain staging queue (ready → return) ===
  {
    auto it = m_staging_queue.begin();
    while (it != m_staging_queue.end()) {
      if (it->second <= m_n_cycles) {
        write_hbf_trace_row(it->first, m_n_cycles);
        m_window_hbf_drains++;
        m_return_queue.push_back(it->first);
        it = m_staging_queue.erase(it);
      } else {
        ++it;
      }
    }
  }

  // Purge expired probabilistic delay entries
  if (!m_delayed_pages.empty()) {
    auto it = m_delayed_pages.begin();
    while (it != m_delayed_pages.end()) {
      if (it->second <= m_n_cycles) {
        it = m_delayed_pages.erase(it);
      } else {
        ++it;
      }
    }
  }

  // Tactile: create PRESENT_NOTIFY mem_fetch packets and push to return queue.
  // PN is sent only AFTER the page is actually installed in LHB (BW-limited),
  // not when ready_cycle is reached. This ensures the SM doesn't release demands
  // before the data is physically present in the buffer.
  // Routes: return_queue → dram_L2_queue → L2 bypass (PN) → ICNT → SM
  if (!m_pending_present_notifications.empty()) {
    lhb_t *pn_lhb = (m_config->m_lhb_double_buffer && m_stack_lhb_fill)
                         ? m_stack_lhb_fill : m_stack_lhb;
    auto it = m_pending_present_notifications.begin();
    while (it != m_pending_present_notifications.end()) {
      // Wait until page is installed: ready_cycle passed AND no longer pending install
      if (it->ready_cycle <= m_n_cycles &&
          !(pn_lhb && pn_lhb->is_install_pending(it->page_addr))) {
        // Create lightweight PN packet (8B ctrl, streamID=0xDEAD skips VA→PA)
        new_addr_type addr = it->page_addr << 12;
        mem_access_t access(TOUCH_ACC, addr, 8, false,
                            m_gpu->gpgpu_ctx);
        mem_fetch *notify = new mem_fetch(
            access, NULL, 0xDEAD, 8, 0, it->sm_id, it->tpc_id,
            m_config, m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
        notify->set_type(PRESENT_NOTIFY);
        notify->set_touch_phys_page(it->page_addr);
        m_return_queue.push_back(notify);
        { extern unsigned long long g_pn_created; g_pn_created++; }
        it = m_pending_present_notifications.erase(it);
      } else {
        ++it;
      }
    }
  }

  // Lazy init prefetch queue pointer (partitions created before gpgpu_sim::init)
  if (!m_prefetch_queue && m_config->m_h3_prefetch_enabled &&
      id < m_gpu->m_prefetch_queues.size()) {
    m_prefetch_queue = &m_gpu->m_prefetch_queues[id];
  }

  // H3 prefetch: drain prefetch queue through Ramulator2 (BW-limited).
  // Send one prefetch mem_fetch per m_prefetch_interval DRAM cycles.
  // Ramulator2 handles bandwidth, completion callback handles 20us delay + LHB install.
  if (m_config->m_h3_prefetch_backpressure && m_prefetch_queue &&
      !m_prefetch_queue->empty()) {
    // S36 backpressure launch: L1 work / L2 link cadence / L3 dedup / L4 credit.
    // Credit exhausted => WAIT (no pop, no cadence advance). Dedup pops are
    // free (tag lookup, no cadence). Cadence advances only on a real launch.
    mem_fetch *pf = m_prefetch_queue->front();
    unsigned long long page = pf->get_touch_phys_page();
    lhb_t *pf_target = (m_config->m_lhb_double_buffer && m_stack_lhb_fill)
                            ? m_stack_lhb_fill : m_stack_lhb;
    bool already = false;
    if (m_stack_lhb &&
        (m_stack_lhb->lookup(page) || m_stack_lhb->is_page_inflight(page)))
      already = true;
    if (pf_target && pf_target != m_stack_lhb &&
        (pf_target->lookup(page) || pf_target->is_page_inflight(page)))
      already = true;
    if (already) {
      if (s_h3_timeline) {
        fprintf(s_h3_timeline, "PREFETCH_SKIP,%llu,%u,0x%llx,already_handled\n",
                m_n_cycles, id, page);
        if (++s_h3_events % 200 == 0) fflush(s_h3_timeline);
      }
      delete pf;
      m_prefetch_queue->pop_front();
    } else if (m_n_cycles >= m_next_prefetch_cycle) {
      bool credit_ok = true;
      if (m_config->m_lhb_demand_gated && pf_target)
        credit_ok = pf_target->prefetch_slots_available() > 0;
      // S55 fair drain: the shared credit goes to the oldest queued prefetch among
      // partitions whose link cadence is ready (partitions tick 0..N-1 in fixed
      // order, so otherwise the low-numbered partitions win every scarce slot).
      if (credit_ok && m_config->m_h3_fair_drain && !h3_fair_turn(pf))
        credit_ok = false;
      if (credit_ok) {
        unsigned long long ready = m_n_cycles + m_hbf_latency_dram_cycles;
        if (pf_target) {
          pf_target->mark_inflight(page, ready);
          pf_target->schedule_install(page, ready);
          if (m_config->m_lhb_demand_gated)
            pf_target->inc_inflight_prefetches();
        }
        m_hbf_page_fetches++;
        m_hbf_window_fetches++;
        delete pf;
        m_prefetch_queue->pop_front();
        m_next_prefetch_cycle = m_n_cycles + m_prefetch_interval;
        if (m_config->m_h3_fair_drain && id < m_gpu->m_pf_next_cycle.size())
          m_gpu->m_pf_next_cycle[id] = m_next_prefetch_cycle;
        if (s_h3_timeline) {
          fprintf(s_h3_timeline,
                  "PREFETCH_SEND,%llu,%u,0x%llx,qremain=%zu ready=%llu (bp)\n",
                  m_n_cycles, id, page, m_prefetch_queue->size(), ready);
          if (++s_h3_events % 200 == 0) fflush(s_h3_timeline);
        }
      }
      // else: credit exhausted -> wait (head stays, cadence not advanced)
    }
  } else if (m_prefetch_queue && !m_prefetch_queue->empty() &&
      m_n_cycles >= m_next_prefetch_cycle) {
    mem_fetch *pf = m_prefetch_queue->front();
    unsigned long long page = pf->get_touch_phys_page();  // original physical page (consistent with LHB)

    // Skip if page already in LHB (read or fill) or already in-flight
    bool need_prefetch = true;
    lhb_t *pf_target = (m_config->m_lhb_double_buffer && m_stack_lhb_fill)
                            ? m_stack_lhb_fill : m_stack_lhb;
    if (m_stack_lhb) {
      if (m_stack_lhb->lookup(page)) need_prefetch = false;  // in read buffer
      if (m_stack_lhb->is_page_inflight(page)) need_prefetch = false;
    }
    if (pf_target && pf_target != m_stack_lhb) {
      if (pf_target->lookup(page)) need_prefetch = false;  // in fill buffer
      if (pf_target->is_page_inflight(page)) need_prefetch = false;
    }

    // Demand-gated prefetch: gate on read buffer's consumed pages (for single-buffer)
    // or fill buffer's available slots (for double-buffer)
    if (need_prefetch && m_config->m_lhb_demand_gated) {
      if (m_config->m_lhb_double_buffer && m_stack_lhb_fill) {
        // Double-buffer: gate on fill buffer capacity + read buffer's accessed count
        // Fill buffer has free slots, or read buffer has consumed pages that will
        // open slots at the next mid-kernel swap
        if (m_stack_lhb_fill->prefetch_slots_available() == 0) {
          need_prefetch = false;
        }
      } else if (m_stack_lhb) {
        // Single-buffer: gate on num_accessed - inflight_prefetches
        if (m_stack_lhb->prefetch_slots_available() == 0) {
          need_prefetch = false;
        }
      }
    }

    if (need_prefetch) {
      // Bypass Ramulator2: schedule LHB install directly.
      // Install ready = now + 20μs HBF latency.  Install BW rate-limited by
      // lhb_t::process_pending_installs() (per-stack install_interval).
      unsigned long long ready = m_n_cycles + m_hbf_latency_dram_cycles;
      if (pf_target) {
        pf_target->mark_inflight(page, ready);
        pf_target->schedule_install(page, ready);
        if (m_config->m_lhb_demand_gated) {
          pf_target->inc_inflight_prefetches();
        }
      } else if (m_stack_lhb) {
        m_stack_lhb->mark_inflight(page, ready);
        m_stack_lhb->schedule_install(page, ready);
      }
      m_hbf_page_fetches++;
      m_hbf_window_fetches++;
      delete pf;
      m_prefetch_queue->pop_front();
      m_next_prefetch_cycle = m_n_cycles + m_prefetch_interval;
      if (s_h3_timeline) {
        fprintf(s_h3_timeline, "PREFETCH_SEND,%llu,%u,0x%llx,qremain=%zu ready=%llu (bypass)\n",
                m_n_cycles, id, page, m_prefetch_queue->size(), ready);
        if (++s_h3_events % 200 == 0) fflush(s_h3_timeline);
      }
    } else {
      // Page already handled — discard prefetch request
      if (s_h3_timeline) {
        fprintf(s_h3_timeline, "PREFETCH_SKIP,%llu,%u,0x%llx,already_handled\n",
                m_n_cycles, id, page);
        if (++s_h3_events % 200 == 0) fflush(s_h3_timeline);
      }
      delete pf;
      m_prefetch_queue->pop_front();
      m_next_prefetch_cycle = m_n_cycles + m_prefetch_interval;
    }
  }

  // Track return_queue peak depth for this window
  if (m_return_queue.size() > m_window_returnq_peak)
    m_window_returnq_peak = (unsigned)m_return_queue.size();

  m_n_cycles++;

  // S54-S4: buffer composition at the DIAG cadence (S54 per-CTA-stream runs
  // only; separate line so the DIAG format is untouched). DRAM-domain cycles.
  if (id == 0 && m_n_cycles % 10000 == 0 && m_stack_lhb &&
      m_config->m_tactile_cta_streams && m_config->m_tactile_cta_streams[0]) {
    unsigned c[4];
    m_stack_lhb->composition(c);
    fprintf(stdout,
            "LHB_COMP cycle=%llu occ=%u unaccessed=%u partial=%u "
            "dead_unshared=%u dead_shared=%u inflight=%u pending=%u\n",
            m_n_cycles, m_stack_lhb->get_occupancy(), c[0], c[1], c[2], c[3],
            m_stack_lhb->get_inflight_count(),
            m_stack_lhb->get_pending_install_count());
  }

  // Periodic diagnostic (partition 0 only, every 10000 cycles)
  if (id == 0 && m_n_cycles % 10000 == 0) {
    int pending = ramulator2_pending_count(m_ramulator);
    double bw = (m_n_cycles > 0) ? (double)(m_n_rd + m_n_wr) / (double)m_n_cycles : 0.0;
    fprintf(stdout,
            "RAMULATOR2_DIAG[%u] cycle=%llu bw_util=%.4f pending=%d retq=%zu "
            "retryq=%zu stagingq=%zu rd=%llu wr=%llu cb=%llu delayed=%llu",
            id, m_n_cycles, bw, pending, m_return_queue.size(),
            m_retry_buffer.size(), m_staging_queue.size(),
            m_n_rd, m_n_wr, m_n_callbacks, m_n_delayed);
    if (m_hbf_enabled) {
      fprintf(stdout, " hbf_pages=%llu hbf_lines=%llu hbf_coal=%llu",
              m_hbf_page_fetches, m_hbf_line_responses, m_hbf_coalesced);
    }
    if (m_stack_lhb) {
      fprintf(stdout, " lhb_rd=%u/%u acc=%u lhb_hits=%llu acc_stall=%llu evict_stall=%llu",
              m_stack_lhb->get_occupancy(), m_stack_lhb->get_capacity(),
              m_stack_lhb->get_num_accessed(),
              m_lhb_hits, m_access_stalls, m_eviction_stalls);
      if (m_stack_lhb_fill) {
        fprintf(stdout, " fill=%u/%u fill_inf=%u fill_pend=%u",
                m_stack_lhb_fill->get_occupancy(), m_stack_lhb_fill->get_capacity(),
                m_stack_lhb_fill->get_inflight_count(),
                m_stack_lhb_fill->get_pending_install_count());
      } else {
        fprintf(stdout, " inflight=%u pending=%u pf_inflight=%u",
                m_stack_lhb->get_inflight_count(),
                m_stack_lhb->get_pending_install_count(),
                m_stack_lhb->get_inflight_prefetches());
        if (m_config->m_h3_prefetch_backpressure)
          fprintf(stdout, " h3bp_drops=%llu h3bp_fevict=%llu",
                  m_stack_lhb->get_fill_drops(),
                  m_stack_lhb->get_demand_forced_evicts());
      }
    }
    if (m_config->m_hbf_forward_at_install) {
      size_t parked_now = 0;
      for (const auto &kv : m_parked) parked_now += kv.second.mfs.size();
      fprintf(stdout, " park=%llu park_rel=%llu park_reiss=%llu park_now=%zu park_wait_avg=%.1f",
              m_park_n, m_park_released, m_park_reissued, parked_now,
              m_park_released ? (double)m_park_wait_sum / m_park_released : 0.0);
    }
    if (m_bw_limited_count > 0) {
      fprintf(stdout, " qdelay_avg=%.1f qdelay_max=%llu qdelay_n=%llu",
              (double)m_total_queue_delay / m_bw_limited_count,
              m_max_queue_delay, m_bw_limited_count);
    }
    if (m_config->m_tactile_enabled) {
      fprintf(stdout, " pn_pending=%zu touch_req=%llu touch_lhb_hit=%llu nack=%llu",
              m_pending_present_notifications.size(),
              m_touch_requests, m_touch_lhb_hits, m_nack_recoveries);
      if (m_config->m_lhb_live_evict && m_stack_lhb) {
        m_stack_lhb->sample_staging(m_n_cycles);
        fprintf(stdout, " lv_defer=%llu lv_forced=%llu pend_hwm=%u stg_hwm=%u",
                m_stack_lhb->get_live_evict_deferrals(),
                m_stack_lhb->get_live_evict_forced(),
                m_stack_lhb->get_pending_hwm(),
                m_stack_lhb->get_staging_hwm());
        if (m_config->m_lhb_live_evict >= 3) {
          fprintf(stdout,
                  " drops=%llu drop_pages=%u retry_max=%u preempts=%llu"
                  " stg_inst=%llu stage_hwm=%u",
                  m_stack_lhb->get_drops(),
                  m_stack_lhb->get_drop_unique(),
                  m_stack_lhb->get_retry_max(),
                  m_stack_lhb->get_preempts(),
                  m_stack_lhb->get_stage_installs(),
                  m_stack_lhb->get_stage_hwm());
        }
      }
    }
    fprintf(stdout, "\n");
    // flush stdout
    fflush(stdout);
  }

  // CSV trace logging (partition 0 drives the sampling for all sample partitions)
  if (id == 0 && s_csv_file && m_n_cycles % CSV_SAMPLE_INTERVAL == 0) {
    write_csv_sample();
  }

  // Track idle cycles (nothing pending and nothing waiting to retry)
  int pending = ramulator2_pending_count(m_ramulator);
  if (pending == 0 && m_retry_buffer.empty()) {
    m_n_nop++;
  }

  // Track cycles where retry buffer was non-empty
  if (!m_retry_buffer.empty()) {
    m_n_retry_cycles++;
  }
}

void ramulator_dram::write_csv_sample() {
  // Global metrics from GPU
  unsigned long long gpu_cycle = m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle;
  unsigned long long gpu_insn = m_gpu->gpu_sim_insn + m_gpu->gpu_tot_sim_insn;
  double ipc = (gpu_cycle > 0) ? (double)gpu_insn / (double)gpu_cycle : 0.0;

  fprintf(s_csv_file, "%llu,%llu,%llu,%.4f", m_n_cycles, gpu_cycle, gpu_insn, ipc);

  unsigned n_sub = m_config->m_n_sub_partition_per_memory_channel;

  for (unsigned i = 0; i < CSV_NUM_SAMPLE; i++) {
    unsigned p = CSV_SAMPLE_PARTITIONS[i];
    if (p >= s_all_instances.size()) {
      // Partition not yet created; write zeros (13 base + 5 HBF lifecycle cols)
      fprintf(s_csv_file, ",0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0");
      continue;
    }
    ramulator_dram *inst = s_all_instances[p];

    // BW util for this window
    double window_bw = (double)(inst->m_window_rd + inst->m_window_wr) / (double)CSV_SAMPLE_INTERVAL;
    int pend = ramulator2_pending_count(inst->m_ramulator);

    // MSHR and queue stats from sub-partitions (sum across sub-partitions for this partition)
    unsigned mshr_occ = 0, icnt_l2q = 0, l2_dramq = 0, dram_l2q = 0, l2_icntq = 0;
    for (unsigned s = 0; s < n_sub; s++) {
      memory_sub_partition *sp = inst->m_memory_partition_unit->get_sub_partition(s);
      mshr_occ += sp->get_L2_mshr_occupancy();
      icnt_l2q += sp->get_icnt_L2_queue_size();
      l2_dramq += sp->get_L2_dram_queue_size();
      dram_l2q += sp->get_dram_L2_queue_size();
      l2_icntq += sp->get_L2_icnt_queue_size();
    }

    fprintf(s_csv_file,
            ",%.4f,%d,%zu,%zu,%llu,%llu,%u,%u,%u,%u,%u,%llu,%zu"
            ",%llu,%llu,%llu,%llu,%u",
            window_bw, pend,
            inst->m_retry_buffer.size(), inst->m_return_queue.size(),
            inst->m_window_rd, inst->m_window_wr,
            mshr_occ, icnt_l2q, l2_dramq, dram_l2q, l2_icntq,
            inst->m_window_delayed, inst->m_staging_queue.size(),
            inst->m_window_hbf_arrivals, inst->m_window_hbf_drains,
            inst->m_window_return_pops, inst->m_window_hbf_installs,
            inst->m_window_returnq_peak);

    // Reset window counters
    inst->m_window_rd = 0;
    inst->m_window_wr = 0;
    inst->m_window_delayed = 0;
    inst->m_window_hbf_arrivals = 0;
    inst->m_window_hbf_drains = 0;
    inst->m_window_return_pops = 0;
    inst->m_window_hbf_installs = 0;
    inst->m_window_returnq_peak = 0;
  }

  fprintf(s_csv_file, "\n");
  // Flush periodically (every 100 samples = every 100K cycles)
  if ((m_n_cycles / CSV_SAMPLE_INTERVAL) % 100 == 0) {
    fflush(s_csv_file);
  }
}

bool ramulator_dram::full(bool is_write) const {
  // Total outstanding = inflight in Ramulator2 + waiting in retry buffer
  int pending = ramulator2_pending_count(m_ramulator);
  unsigned total = (unsigned)pending + (unsigned)m_retry_buffer.size();
  return total >= m_queue_limit;
}

bool ramulator_dram::returnq_full() const {
  if (m_hbf_enabled) {
    return m_return_queue.size() >= m_returnq_limit;
  }
  return (m_return_queue.size() + m_staging_queue.size()) >= m_returnq_limit;
}

mem_fetch *ramulator_dram::return_queue_top() {
  if (m_return_queue.empty()) return NULL;
  return m_return_queue.front();
}

mem_fetch *ramulator_dram::return_queue_pop() {
  if (m_return_queue.empty()) return NULL;
  mem_fetch *mf = m_return_queue.front();
  m_return_queue.pop_front();
  m_window_return_pops++;
  return mf;
}

void ramulator_dram::set_dram_power_stats(unsigned &cmd, unsigned &activity,
                                          unsigned &nop, unsigned &act,
                                          unsigned &pre, unsigned &rd,
                                          unsigned &wr, unsigned &wr_WB,
                                          unsigned &req) const {
  cmd = 0;
  activity = (unsigned)m_n_act;
  nop = (unsigned)m_n_nop;
  act = 0;
  pre = 0;
  rd = (unsigned)m_n_rd;
  wr = (unsigned)m_n_wr;
  wr_WB = 0;
  req = (unsigned)(m_n_rd + m_n_wr);
}

void ramulator_dram::dump_stats() const {
  // BW utilization: fraction of DRAM cycles the data bus was transferring data.
  // HBM2 burst length = 4, dual data rate => each request uses bus for BL/2 = 2 cycles.
  unsigned long long total_reqs = m_n_rd + m_n_wr;
  unsigned long long bus_busy_cycles = total_reqs;  // match dram_t: 1 command slot per request
  double bw_util = 0.0;
  if (m_n_cycles > 0) {
    bw_util = (double)bus_busy_cycles / (double)m_n_cycles;
  }

  // Print to stdout (captured in sim_output.txt)
  fprintf(stdout,
          "\n=== RAMULATOR2 Partition %u Stats ===\n"
          "  reads:          %llu\n"
          "  writes:         %llu\n"
          "  total_requests: %llu\n"
          "  idle_cycles:    %llu\n"
          "  bw_util:        %.6f\n"
          "  retries:        %llu\n"
          "  retry_cycles:   %llu\n"
          "  retry_buf_cur:  %zu\n"
          "  return_q_cur:   %zu\n"
          "  delayed_resp:   %llu\n"
          "  delayed_pages:  %llu\n"
          "  staging_q_cur:  %zu\n",
          id, m_n_rd, m_n_wr, total_reqs,
          m_n_nop, bw_util, m_n_retries, m_n_retry_cycles,
          m_retry_buffer.size(), m_return_queue.size(),
          m_n_delayed, m_n_delayed_pages, m_staging_queue.size());

  if (m_hbf_enabled) {
    fprintf(stdout,
            "  hbf_page_fetches:   %llu\n"
            "  hbf_line_responses: %llu\n"
            "  hbf_coalesced:      %llu\n",
            m_hbf_page_fetches, m_hbf_line_responses, m_hbf_coalesced);
  }
  if (m_stack_lhb) {
    fprintf(stdout,
            "  lhb_hits:           %llu\n"
            "  access_stalls:      %llu\n"
            "  eviction_stalls:    %llu\n",
            m_lhb_hits, m_access_stalls, m_eviction_stalls);
    m_stack_lhb->dump_stats(stdout);
  }

  // Also append to a per-run stats file in the current working directory
  FILE *f = fopen("ramulator2_stats.txt", "a");
  if (f) {
    fprintf(f,
            "partition %u: reads=%llu writes=%llu total=%llu "
            "idle_cycles=%llu bw_util=%.6f retries=%llu retry_cycles=%llu "
            "delayed=%llu delayed_pages=%llu",
            id, m_n_rd, m_n_wr, total_reqs,
            m_n_nop, bw_util, m_n_retries, m_n_retry_cycles,
            m_n_delayed, m_n_delayed_pages);
    if (m_hbf_enabled) {
      fprintf(f, " hbf_pages=%llu hbf_lines=%llu hbf_coal=%llu",
              m_hbf_page_fetches, m_hbf_line_responses, m_hbf_coalesced);
    }
    fprintf(f, "\n");
    fclose(f);
  }
}

// ===== S48: forward-at-install (-gpgpu_hbf_forward_at_install) =====
// A demand for a page that is still in flight (or that it just self-fetched)
// waits here until the page is actually installed in the buffer, i.e. after the
// link's install cadence and a slot. It is then forwarded without a buffer read.
void ramulator_dram::park_until_install(mem_fetch *mf, unsigned long long page,
                                        lhb_t *lhb) {
  parked_page_t &p = m_parked[page];
  p.lhb = lhb;
  p.mfs.push_back(mf);
  lhb->want_install_notice(page);
  m_park_n++;
}

void ramulator_dram::release_parked() {
  std::vector<mem_fetch *> reissue;
  for (auto it = m_parked.begin(); it != m_parked.end();) {
    lhb_t *l = it->second.lhb;
    if (l->has_install_notice(it->first)) {
      for (mem_fetch *mf : it->second.mfs) {
        mf->m_hbf_ready_cycle = m_n_cycles;
        m_park_wait_sum += m_n_cycles - mf->m_hbf_push_cycle;
        m_staging_queue.push_back(std::make_pair(mf, m_n_cycles));
        m_park_released++;
      }
      it = m_parked.erase(it);
    } else if (!l->is_page_inflight(it->first)) {
      // Left flight without installing (dropped / flushed): re-issue through
      // the normal demand path so it is reclassified.
      for (mem_fetch *mf : it->second.mfs) reissue.push_back(mf);
      m_park_reissued += it->second.mfs.size();
      it = m_parked.erase(it);
    } else {
      ++it;
    }
  }
  for (mem_fetch *mf : reissue) push(mf);
}
