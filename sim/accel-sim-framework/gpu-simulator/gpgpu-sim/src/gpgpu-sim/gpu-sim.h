// Copyright (c) 2009-2021, Tor M. Aamodt, Wilson W.L. Fung, Vijay Kandiah,
// Nikos Hardavellas Mahmoud Khairy, Junrui Pan, Timothy G. Rogers The
// University of British Columbia, Northwestern University, Purdue University
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice,
// this
//    list of conditions and the following disclaimer;
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution;
// 3. Neither the names of The University of British Columbia, Northwestern
//    University nor the names of their contributors may be used to
//    endorse or promote products derived from this software without specific
//    prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

#ifndef GPU_SIM_H
#define GPU_SIM_H

#include <stdint.h>
#include <stdio.h>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <list>
#include <random>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "../abstract_hardware_model.h"
#include "../option_parser.h"
#include "../trace.h"
#include "addrdec.h"
#include "gpu-cache.h"
#include "shader.h"

// Global active sub-kernel index for HBF per-sub-kernel weight tagging.
// Updated by gpgpu_sim at GRID_BARRIER, read by mem_fetch constructors.
// Single-GPU simulator: safe as a global.
extern int g_hbf_active_subkernel;

// constants for statistics printouts
#define GPU_RSTAT_SHD_INFO 0x1
#define GPU_RSTAT_BW_STAT 0x2
#define GPU_RSTAT_WARP_DIS 0x4
#define GPU_RSTAT_DWF_MAP 0x8
#define GPU_RSTAT_L1MISS 0x10
#define GPU_RSTAT_PDOM 0x20
#define GPU_RSTAT_SCHED 0x40
#define GPU_MEMLATSTAT_MC 0x2

// constants for configuring merging of coalesced scatter-gather requests
#define TEX_MSHR_MERGE 0x4
#define CONST_MSHR_MERGE 0x2
#define GLOBAL_MSHR_MERGE 0x1

// clock constants
#define MhZ *1000000

#define CREATELOG 111
#define SAMPLELOG 222
#define DUMPLOG 333

class gpgpu_context;

extern tr1_hash_map<new_addr_type, unsigned> address_random_interleaving;

// SST communication functions
/**
 * @brief Check if SST requests buffer is full
 *
 * @param core_id
 * @return true
 * @return false
 */
extern bool is_SST_buffer_full(unsigned core_id);
__attribute__((weak)) bool is_SST_buffer_full(unsigned core_id) {
  return false;
}

/**
 * @brief Send loads to SST memory backend
 *
 * @param core_id
 * @param address
 * @param size
 * @param mem_req
 */
extern void send_read_request_SST(unsigned core_id, uint64_t address,
                                  size_t size, void *mem_req);
__attribute__((weak)) void send_read_request_SST(unsigned core_id,
                                                 uint64_t address, size_t size,
                                                 void *mem_req) {}
/**
 * @brief Send stores to SST memory backend
 *
 * @param core_id
 * @param address
 * @param size
 * @param mem_req
 */
extern void send_write_request_SST(unsigned core_id, uint64_t address,
                                   size_t size, void *mem_req);
__attribute__((weak)) void send_write_request_SST(unsigned core_id,
                                                  uint64_t address, size_t size,
                                                  void *mem_req) {}

enum dram_ctrl_t { DRAM_FIFO = 0, DRAM_FRFCFS = 1 };

enum hw_perf_t {
  HW_BENCH_NAME = 0,
  HW_KERNEL_NAME,
  HW_L1_RH,
  HW_L1_RM,
  HW_L1_WH,
  HW_L1_WM,
  HW_CC_ACC,
  HW_SHRD_ACC,
  HW_DRAM_RD,
  HW_DRAM_WR,
  HW_L2_RH,
  HW_L2_RM,
  HW_L2_WH,
  HW_L2_WM,
  HW_NOC,
  HW_PIPE_DUTY,
  HW_NUM_SM_IDLE,
  HW_CYCLES,
  HW_VOLTAGE,
  HW_TOTAL_STATS
};

struct power_config {
  power_config() { m_valid = true; }
  void init() {
    // initialize file name if it is not set
    time_t curr_time;
    time(&curr_time);
    char *date = ctime(&curr_time);
    char *s = date;
    while (*s) {
      if (*s == ' ' || *s == '\t' || *s == ':') *s = '-';
      if (*s == '\n' || *s == '\r') *s = 0;
      s++;
    }
    char buf1[1024];
    // snprintf(buf1, 1024, "accelwattch_power_report__%s.log", date);
    snprintf(buf1, 1024, "accelwattch_power_report.log");
    g_power_filename = strdup(buf1);
    char buf2[1024];
    snprintf(buf2, 1024, "gpgpusim_power_trace_report__%s.log.gz", date);
    g_power_trace_filename = strdup(buf2);
    char buf3[1024];
    snprintf(buf3, 1024, "gpgpusim_metric_trace_report__%s.log.gz", date);
    g_metric_trace_filename = strdup(buf3);
    char buf4[1024];
    snprintf(buf4, 1024, "gpgpusim_steady_state_tracking_report__%s.log.gz",
             date);
    g_steady_state_tracking_filename = strdup(buf4);
    // for(int i =0; i< hw_perf_t::HW_TOTAL_STATS; i++){
    //   accelwattch_hybrid_configuration[i] = 0;
    // }

    if (g_steady_power_levels_enabled) {
      sscanf(gpu_steady_state_definition, "%lf:%lf",
             &gpu_steady_power_deviation, &gpu_steady_min_period);
    }

    // NOTE: After changing the nonlinear model to only scaling idle core,
    // NOTE: The min_inc_per_active_sm is not used any more
    // if (g_use_nonlinear_model)
    //   sscanf(gpu_nonlinear_model_config, "%lf:%lf", &gpu_idle_core_power,
    //          &gpu_min_inc_per_active_sm);
  }
  void reg_options(class OptionParser *opp);

  char *g_power_config_name;

  bool m_valid;
  bool g_power_simulation_enabled;
  bool g_power_trace_enabled;
  bool g_steady_power_levels_enabled;
  bool g_power_per_cycle_dump;
  bool g_power_simulator_debug;
  char *g_power_filename;
  char *g_power_trace_filename;
  char *g_metric_trace_filename;
  char *g_steady_state_tracking_filename;
  int g_power_trace_zlevel;
  char *gpu_steady_state_definition;
  double gpu_steady_power_deviation;
  double gpu_steady_min_period;

  char *g_hw_perf_file_name;
  char *g_hw_perf_bench_name;
  int g_power_simulation_mode;
  bool g_dvfs_enabled;
  bool g_aggregate_power_stats;
  bool accelwattch_hybrid_configuration[hw_perf_t::HW_TOTAL_STATS];

  // Nonlinear power model
  bool g_use_nonlinear_model;
  char *gpu_nonlinear_model_config;
  double gpu_idle_core_power;
  double gpu_min_inc_per_active_sm;
};

class memory_config {
 public:
  memory_config(gpgpu_context *ctx) {
    m_valid = false;
    gpgpu_dram_timing_opt = NULL;
    gpgpu_L2_queue_config = NULL;
    m_use_ramulator2 = false;
    m_ramulator2_config = NULL;
    m_va_to_pa_enabled = false;
    m_va_to_pa_page_size = 2097152;
    m_va_to_pa_seed = 42;
    m_channel_size_mb = 2048;
    m_next_free_page = 0;
    m_page_overflow_warned = false;
    m_ramulator2_trace_channel = -1;
    gpgpu_ctx = ctx;
  }
  void init() {
    assert(gpgpu_dram_timing_opt);
    if (strchr(gpgpu_dram_timing_opt, '=') == NULL) {
      // dram timing option in ordered variables (legacy)
      // Disabling bank groups if their values are not specified
      nbkgrp = 1;
      tCCDL = 0;
      tRTPL = 0;
      sscanf(gpgpu_dram_timing_opt, "%d:%d:%d:%d:%d:%d:%d:%d:%d:%d:%d:%d:%d:%d",
             &nbk, &tCCD, &tRRD, &tRCD, &tRAS, &tRP, &tRC, &CL, &WL, &tCDLR,
             &tWR, &nbkgrp, &tCCDL, &tRTPL);
    } else {
      // named dram timing options (unordered)
      option_parser_t dram_opp = option_parser_create();

      option_parser_register(dram_opp, "nbk", OPT_UINT32, &nbk,
                             "number of banks", "");
      option_parser_register(dram_opp, "CCD", OPT_UINT32, &tCCD,
                             "column to column delay", "");
      option_parser_register(
          dram_opp, "RRD", OPT_UINT32, &tRRD,
          "minimal delay between activation of rows in different banks", "");
      option_parser_register(dram_opp, "RCD", OPT_UINT32, &tRCD,
                             "row to column delay", "");
      option_parser_register(dram_opp, "RAS", OPT_UINT32, &tRAS,
                             "time needed to activate row", "");
      option_parser_register(dram_opp, "RP", OPT_UINT32, &tRP,
                             "time needed to precharge (deactivate) row", "");
      option_parser_register(dram_opp, "RC", OPT_UINT32, &tRC, "row cycle time",
                             "");
      option_parser_register(dram_opp, "CDLR", OPT_UINT32, &tCDLR,
                             "switching from write to read (changes tWTR)", "");
      option_parser_register(dram_opp, "WR", OPT_UINT32, &tWR,
                             "last data-in to row precharge", "");

      option_parser_register(dram_opp, "CL", OPT_UINT32, &CL, "CAS latency",
                             "");
      option_parser_register(dram_opp, "WL", OPT_UINT32, &WL, "Write latency",
                             "");

      // Disabling bank groups if their values are not specified
      option_parser_register(dram_opp, "nbkgrp", OPT_UINT32, &nbkgrp,
                             "number of bank groups", "1");
      option_parser_register(
          dram_opp, "CCDL", OPT_UINT32, &tCCDL,
          "column to column delay between accesses to different bank groups",
          "0");
      option_parser_register(
          dram_opp, "RTPL", OPT_UINT32, &tRTPL,
          "read to precharge delay between accesses to different bank groups",
          "0");

      option_parser_delimited_string(dram_opp, gpgpu_dram_timing_opt, "=:;");
      fprintf(stdout, "DRAM Timing Options:\n");
      option_parser_print(dram_opp, stdout);
      option_parser_destroy(dram_opp);
    }

    int nbkt = nbk / nbkgrp;
    unsigned i;
    for (i = 0; nbkt > 0; i++) {
      nbkt = nbkt >> 1;
    }
    bk_tag_length = i - 1;
    assert(nbkgrp > 0 && "Number of bank groups cannot be zero");
    tRCDWR = tRCD - (WL + 1);
    if (elimnate_rw_turnaround) {
      tRTW = 0;
      tWTR = 0;
    } else {
      tRTW = (CL + (BL / data_command_freq_ratio) + 2 - WL);
      tWTR = (WL + (BL / data_command_freq_ratio) + tCDLR);
    }
    tWTP = (WL + (BL / data_command_freq_ratio) + tWR);
    dram_atom_size =
        BL * busW * gpu_n_mem_per_ctrlr;  // burst length x bus width x # chips
                                          // per partition

    assert(m_n_sub_partition_per_memory_channel > 0);
    assert((nbk % m_n_sub_partition_per_memory_channel == 0) &&
           "Number of DRAM banks must be a perfect multiple of memory sub "
           "partition");
    m_n_mem_sub_partition = m_n_mem * m_n_sub_partition_per_memory_channel;
    fprintf(stdout, "Total number of memory sub partition = %u\n",
            m_n_mem_sub_partition);

    m_address_mapping.init(m_n_mem, m_n_sub_partition_per_memory_channel);
    m_L2_config.init(&m_address_mapping);

    // Initialize VA-to-PA page table
    if (m_va_to_pa_enabled) {
      uint64_t channel_bytes = (uint64_t)m_channel_size_mb * 1024ULL * 1024ULL;
      uint64_t total_phys_bytes = (uint64_t)m_n_mem * channel_bytes;
      uint64_t num_phys_pages = total_phys_bytes / m_va_to_pa_page_size;

      m_free_phys_pages.resize(num_phys_pages);
      for (uint64_t i = 0; i < num_phys_pages; i++) {
        m_free_phys_pages[i] = i;
      }
      std::mt19937_64 rng(m_va_to_pa_seed);
      std::shuffle(m_free_phys_pages.begin(), m_free_phys_pages.end(), rng);
      m_next_free_page = 0;
      m_page_overflow_warned = false;

      fprintf(stdout,
              "VA-TO-PA: Enabled with page_size=%u, seed=%u, "
              "phys_pages=%llu (%u controllers x %u MB)\n",
              m_va_to_pa_page_size, m_va_to_pa_seed,
              (unsigned long long)num_phys_pages, m_n_mem, m_channel_size_mb);
    }

    m_valid = true;

    sscanf(write_queue_size_opt, "%d:%d:%d",
           &gpgpu_frfcfs_dram_write_queue_size, &write_high_watermark,
           &write_low_watermark);
  }
  void reg_options(class OptionParser *opp);

  /**
   * @brief Check if the config script is in SST mode
   *
   * @return true
   * @return false
   */
  bool is_SST_mode() const { return SST_mode; }

  bool m_valid;
  mutable l2_cache_config m_L2_config;
  bool m_L2_texure_only;

  char *gpgpu_dram_timing_opt;
  char *gpgpu_L2_queue_config;
  bool l2_ideal;
  unsigned gpgpu_frfcfs_dram_sched_queue_size;
  unsigned gpgpu_dram_return_queue_size;
  enum dram_ctrl_t scheduler_type;
  bool gpgpu_memlatency_stat;
  bool m_amat_hist;
  unsigned m_n_mem;
  unsigned m_n_sub_partition_per_memory_channel;
  unsigned m_n_mem_sub_partition;
  unsigned gpu_n_mem_per_ctrlr;

  unsigned rop_latency;
  unsigned dram_latency;
  unsigned m_l2_access_per_cycle;  // max ICNT→L2 accesses per sub-partition per cycle

  // DRAM parameters

  unsigned tCCDL;  // column to column delay when bank groups are enabled
  unsigned tRTPL;  // read to precharge delay when bank groups are enabled for
                   // GDDR5 this is identical to RTPS, if for other DRAM this is
                   // different, you will need to split them in two

  unsigned tCCD;    // column to column delay
  unsigned tRRD;    // minimal time required between activation of rows in
                    // different banks
  unsigned tRCD;    // row to column delay - time required to activate a row
                    // before a read
  unsigned tRCDWR;  // row to column delay for a write command
  unsigned tRAS;    // time needed to activate row
  unsigned tRP;     // row precharge ie. deactivate row
  unsigned
      tRC;  // row cycle time ie. precharge current, then activate different row
  unsigned tCDLR;  // Last data-in to Read command (switching from write to
                   // read)
  unsigned tWR;    // Last data-in to Row precharge

  unsigned CL;    // CAS latency
  unsigned WL;    // WRITE latency
  unsigned BL;    // Burst Length in bytes (4 in GDDR3, 8 in GDDR5)
  unsigned tRTW;  // time to switch from read to write
  unsigned tWTR;  // time to switch from write to read
  unsigned tWTP;  // time to switch from write to precharge in the same bank
  unsigned busW;

  unsigned nbkgrp;  // number of bank groups (has to be power of 2)
  unsigned
      bk_tag_length;  // number of bits that define a bank inside a bank group

  unsigned nbk;

  bool elimnate_rw_turnaround;

  unsigned
      data_command_freq_ratio;  // frequency ratio between DRAM data bus and
                                // command bus (2 for GDDR3, 4 for GDDR5)
  unsigned
      dram_atom_size;  // number of bytes transferred per read or write command

  linear_to_raw_address_translation m_address_mapping;

  unsigned icnt_flit_size;

  unsigned dram_bnk_indexing_policy;
  unsigned dram_bnkgrp_indexing_policy;
  bool dual_bus_interface;

  bool seperate_write_queue_enabled;
  char *write_queue_size_opt;
  unsigned gpgpu_frfcfs_dram_write_queue_size;
  unsigned write_high_watermark;
  unsigned write_low_watermark;
  bool m_perf_sim_memcpy;
  bool simple_dram_model;
  bool SST_mode;

  // Ramulator2 integration
  bool m_use_ramulator2;
  char *m_ramulator2_config;
  int m_ramulator2_trace_channel;  // -1 = disabled, >=0 = channel ID to trace
  float m_ramulator2_response_delay_prob;   // [0.0, 1.0]
  unsigned m_ramulator2_response_delay_ns;  // nanoseconds

  // HBF (High-Bandwidth Flash) configuration
  bool m_hbf_enabled;
  bool m_hbf_ideal;                // HBF-ideal mode: all weight loads served at BW limit, no misses
  unsigned m_hbf_latency_ns;       // HBF access latency in nanoseconds (default 20000 = 20us)
  char *m_hbf_weight_addr_file;    // path to weight metadata JSON

  // Weight address ranges (loaded from metadata JSON, multiple for stitched kernels)
  struct weight_range_t {
    uint64_t base;
    uint64_t end;
  };
  std::vector<weight_range_t> m_weight_ranges;  // all weight ranges (for backward compat)

  // Per-sub-kernel weight ranges: only the active sub-kernel's range is checked.
  // Index = sub-kernel index (0..N-1). Empty range = no weights for that sub-kernel.
  std::vector<weight_range_t> m_subkernel_weight_ranges;

  // Check if addr falls in a weight range for the given sub-kernel.
  // If active_sk < 0 or no per-sub-kernel ranges configured, falls back to all ranges.
  bool is_hbf_address(uint64_t addr, int active_sk) const {
    if (!m_subkernel_weight_ranges.empty() && active_sk >= 0 &&
        (unsigned)active_sk < m_subkernel_weight_ranges.size()) {
      const auto &r = m_subkernel_weight_ranges[active_sk];
      return (r.base > 0 && addr >= r.base && addr < r.end);
    }
    for (const auto &r : m_weight_ranges) {
      if (addr >= r.base && addr < r.end) return true;
    }
    return false;
  }

  void load_weight_metadata(const char *path);
  void build_subkernel_weight_ranges(const std::vector<int> &subkernel_kids);

  // kernel_id → weight range (populated during load_weight_metadata)
  std::unordered_map<int, weight_range_t> m_kid_to_weight_range;

  // LHB (Local High-bandwidth Buffer) configuration
  bool m_lhb_enabled;
  unsigned m_lhb_size_kb;            // total LHB size in KB (split across stacks)
  unsigned m_lhb_assoc;              // 0 = fully-associative
  unsigned m_lhb_channel_hash;       // S54-S2: 0 = mod N, 1 = XOR fold
  bool m_lhb_shared_priority;        // S54-S3: evict dead unshared pages first
  char *m_lhb_policy_str;           // "LRU" or "FIFO"
  unsigned m_channels_per_stack;     // 8 for full A100, 5 for scaled
  unsigned m_lhb_num_channels;       // LHB BW banking (default 16, matching HBM2E pseudo-channels)

  // Demand-gated prefetch: only prefetch when demand has consumed pages
  bool m_lhb_demand_gated;

  // Double-buffered LHB (H3 style): two buffers per stack, swap at barrier + mid-kernel
  bool m_lhb_double_buffer;

  // Continuous prefetch stream: enqueue all sub-kernels at init, no flush at barriers
  bool m_h3_continuous_stream;

  // H3 prefetch configuration
  bool m_h3_prefetch_enabled;
  // S36: credit-based flow control for the H3 prefetch stream.
  // Launch waits when no slot credit (never discards queue entries);
  // fill drops a prefetch arrival with no free/consumed slot;
  // demand fills force-evict the oldest-installed unconsumed page.
  bool m_h3_prefetch_backpressure;
  bool m_h3_fair_drain;  // S55: slot credit to the oldest ready prefetch across partitions
  char *m_weight_pages_file;  // per-sub-kernel weight page JSON (from gen_touch_schedule.py)

  // Debug: write h3_timeline.log with per-event prefetch/demand/install telemetry
  bool m_hbf_timeline_enabled;
  // S48: realistic HBF link for demands that find their page still in flight
  // (H3 / naive paths). 0 = legacy: served when the 20us flight timer expires,
  // even if the page has not crossed the link (install cadence) or found a slot.
  bool m_hbf_forward_at_install;

  // Tactile configuration
  bool m_tactile_enabled;
  char *m_tactile_touch_schedule;    // path to per-SM touch schedule file
  char *m_tactile_cta_streams;       // S54: per-CTA staging streams file
                                     // (native launches; empty = off)
  unsigned m_total_hbf_bw_gbps;     // total HBF bandwidth in GB/s (for HTA_LIMIT calc)

  // Self-clocked touch pacing (Session 10): probe window + cushion brake
  bool m_tactile_pacing_enabled;
  unsigned m_tactile_probe_pages;    // P0; 0 = auto (LHB pages / active SMs)
  unsigned m_tactile_probe_pct;      // scale on derived P0 (default 100)
  bool m_tactile_window_strict;      // 1: gate U<P0 (budget P0+F, one touch
                                     // per fill); 0: U<P0+F (budget P0+2F)
  unsigned m_tactile_window_growth_shift;  // gate U<P0+(F>>shift); 0 = shipped 2F
  unsigned m_tactile_cushion_pages;  // C; 0 = auto (P0 / 2)
  // Live-aware LHB eviction (S30): install evicts only dead pages (mode 1:
  // accessed; mode 2: fully consumed = all sectors served); no dead victim
  // => install defers (page stays pending, PN held, window backpressures the
  // touch stream). Timeout forces baseline FIFO eviction.
  unsigned m_lhb_live_evict;          // 0=off, 1=accessed, 2=fully-consumed
                                      // +defer, 3=+drop-and-refetch overflow
  unsigned m_lhb_live_evict_timeout;  // DRAM cycles pending before forced install
  unsigned m_lhb_dead_lines;          // mode-2 dead threshold in 32B sectors
  unsigned m_lhb_stage_slots;         // mode-3 bounded landing slots (K x 4KB)
  // Ablation knobs (Session 12): defaults reproduce the shipped scheme.
  unsigned m_tactile_consume_threshold;  // demand fills before HTA entry freed (default 64)
  bool m_tactile_pdl_enabled;            // gate touches on PDL release (default true)
  // S33 exploration (default off = shipped behavior bit-exact):
  bool m_tactile_hta_weighted;   // HTA_LIMIT/P0 weighted by per-(SK,SM) page share
  bool m_tactile_touch_barrier;  // TIB release (all touches issued) instead of PDL,
                                 // with per-SM temp limit = min over spanned SKs
  unsigned m_tactile_tib_depth;  // TIB run-ahead cap in SKs (0 = unlimited)
  bool m_tactile_pour_budget;    // S33b: snapshot-and-debit pour credits at TIB/
                                 // barrier events: B = LHB pages - total outstanding
                                 // tags; touches beyond the demand SK spend credits
                                 // (FIFO belt safety; only with touch_barrier=1)
  unsigned m_tactile_sshr_scale_pct;  // S54: SSHRMax scale in % (100 = off)
  bool m_tactile_fuse_kernels;       // S54: kernels of the stream file = phases
                                     // of ONE fused persistent kernel
  unsigned m_wpx_window;             // S55: Warped-Preexecution emulation on the
                                     // H3 path: per-SM lookahead in pages (0 = off)
  char *m_wpx_schedule;              // S55: per-SM streams ("sm sk page_hex")
  unsigned m_tactile_stream_reads;   // S55: staging engine reads its stream from
                                     // HBM; value = rows of lookahead (0 = off)
  bool m_tactile_stream_skip_bind;   // S55: no runtime Bind-Map read (entry passed
                                     // by value at bind time); row 0 still read
  bool m_tactile_no_cross_stage; // S39: block stage issue for SKs beyond the
                                 // current demand SK until the grid barrier
                                 // (non-stitched deployment emulation)
  bool m_tactile_page_interval_dump;  // S39: per-page PAGE_IV interval dump
  bool m_tactile_icnt_backpressure;  // S45: check icnt_has_buffer before pushing
                                     // touch/re-touch/replay packets into the
                                     // ICNT, deferring instead of overflowing the
                                     // input buffer (bug fix; default 0 = legacy
                                     // unchecked path, bit-exact)
  bool m_tactile_hta_latency_scaled;  // S46: derive the HTA_LIMIT flight term from
                                      // m_hbf_latency_ns instead of the hardcoded
                                      // 20us, so the Little's-law in-flight budget
                                      // tracks the modelled HBF latency (bug fix;
                                      // default 0 = legacy 20us literal, bit-exact,
                                      // and a no-op at 20us either way)

  // VA-to-PA page table translation
  bool m_va_to_pa_enabled;
  unsigned m_va_to_pa_page_size;    // bytes, default 2097152 (2MB)
  unsigned m_va_to_pa_seed;         // PRNG seed for shuffle
  unsigned m_channel_size_mb;       // per-channel memory in MB (default 2048)

  mutable std::unordered_map<uint64_t, uint64_t> m_page_table;
  mutable std::vector<uint64_t> m_free_phys_pages;
  mutable size_t m_next_free_page;
  mutable bool m_page_overflow_warned;

  new_addr_type va_to_pa(new_addr_type va) const;

  gpgpu_context *gpgpu_ctx;
};

extern bool g_interactive_debugger_enabled;

class gpgpu_sim_config : public power_config,
                         public gpgpu_functional_sim_config {
 public:
  gpgpu_sim_config(gpgpu_context *ctx)
      : m_shader_config(ctx), m_memory_config(ctx) {
    m_valid = false;
    gpgpu_ctx = ctx;
  }
  void reg_options(class OptionParser *opp);
  void init() {
    gpu_stat_sample_freq = 10000;
    gpu_runtime_stat_flag = 0;
    sscanf(gpgpu_runtime_stat, "%d:%x", &gpu_stat_sample_freq,
           &gpu_runtime_stat_flag);
    m_shader_config.init();
    ptx_set_tex_cache_linesize(m_shader_config.m_L1T_config.get_line_sz());
    m_memory_config.init();
    // Load HBF weight address metadata if enabled
    if (m_memory_config.m_hbf_enabled &&
        m_memory_config.m_hbf_weight_addr_file &&
        m_memory_config.m_hbf_weight_addr_file[0] != '\0') {
      m_memory_config.load_weight_metadata(
          m_memory_config.m_hbf_weight_addr_file);
    }
    init_clock_domains();
    power_config::init();
    Trace::init();

    // initialize file name if it is not set
    time_t curr_time;
    time(&curr_time);
    char *date = ctime(&curr_time);
    char *s = date;
    while (*s) {
      if (*s == ' ' || *s == '\t' || *s == ':') *s = '-';
      if (*s == '\n' || *s == '\r') *s = 0;
      s++;
    }
    char buf[1024];
    snprintf(buf, 1024, "gpgpusim_visualizer__%s.log.gz", date);
    g_visualizer_filename = strdup(buf);

    m_valid = true;
  }
  unsigned get_core_freq() const { return core_freq; }
  double get_dram_period() const { return dram_period; }
  unsigned num_shader() const { return m_shader_config.num_shader(); }
  unsigned num_cluster() const { return m_shader_config.n_simt_clusters; }
  unsigned get_max_concurrent_kernel() const { return max_concurrent_kernel; }

  /**
   * @brief Check if we are in SST mode
   *
   * @return true
   * @return false
   */
  bool is_SST_mode() const { return m_memory_config.SST_mode; }

  unsigned checkpoint_option;

  size_t stack_limit() const { return stack_size_limit; }
  size_t heap_limit() const { return heap_size_limit; }
  size_t sync_depth_limit() const { return runtime_sync_depth_limit; }
  size_t pending_launch_count_limit() const {
    return runtime_pending_launch_count_limit;
  }

  bool flush_l1() const { return gpgpu_flush_l1_cache; }
  unsigned get_spinloop_collapse() const { return gpgpu_spinloop_collapse; }

 private:
  void init_clock_domains(void);

  // backward pointer
  class gpgpu_context *gpgpu_ctx;
  bool m_valid;
  shader_core_config m_shader_config;
  memory_config m_memory_config;
  // clock domains - frequency
  double core_freq;
  double icnt_freq;
  double dram_freq;
  double l2_freq;
  double core_period;
  double icnt_period;
  double dram_period;
  double l2_period;

  // GPGPU-Sim timing model options
  unsigned long long gpu_max_cycle_opt;
  unsigned long long gpu_max_insn_opt;
  unsigned gpu_max_cta_opt;
  unsigned gpu_max_completed_cta_opt;
  char *gpgpu_cta_subset_file;
  unsigned gpgpu_spinloop_collapse;
  char *gpgpu_runtime_stat;
  bool gpgpu_flush_l1_cache;
  bool gpgpu_flush_l2_cache;
  bool gpu_deadlock_detect;
  int gpgpu_frfcfs_dram_sched_queue_size;
  int gpgpu_cflog_interval;
  char *gpgpu_clock_domains;
  unsigned max_concurrent_kernel;

  // visualizer
  bool g_visualizer_enabled;
  char *g_visualizer_filename;
  int g_visualizer_zlevel;

  // statistics collection
  int gpu_stat_sample_freq;
  int gpu_runtime_stat_flag;

  // Device Limits
  size_t stack_size_limit;
  size_t heap_size_limit;
  size_t runtime_sync_depth_limit;
  size_t runtime_pending_launch_count_limit;

  // gpu compute capability options
  unsigned int gpgpu_compute_capability_major;
  unsigned int gpgpu_compute_capability_minor;
  unsigned long long liveness_message_freq;

  friend class gpgpu_sim;
  friend class sst_gpgpu_sim;
};

struct occupancy_stats {
  occupancy_stats()
      : aggregate_warp_slot_filled(0), aggregate_theoretical_warp_slots(0) {}
  occupancy_stats(unsigned long long wsf, unsigned long long tws)
      : aggregate_warp_slot_filled(wsf),
        aggregate_theoretical_warp_slots(tws) {}

  unsigned long long aggregate_warp_slot_filled;
  unsigned long long aggregate_theoretical_warp_slots;

  float get_occ_fraction() const {
    return float(aggregate_warp_slot_filled) /
           float(aggregate_theoretical_warp_slots);
  }

  occupancy_stats &operator+=(const occupancy_stats &rhs) {
    aggregate_warp_slot_filled += rhs.aggregate_warp_slot_filled;
    aggregate_theoretical_warp_slots += rhs.aggregate_theoretical_warp_slots;
    return *this;
  }

  occupancy_stats operator+(const occupancy_stats &rhs) const {
    return occupancy_stats(
        aggregate_warp_slot_filled + rhs.aggregate_warp_slot_filled,
        aggregate_theoretical_warp_slots +
            rhs.aggregate_theoretical_warp_slots);
  }
};

class gpgpu_context;
class ptx_instruction;

class watchpoint_event {
 public:
  watchpoint_event() {
    m_thread = NULL;
    m_inst = NULL;
  }
  watchpoint_event(const ptx_thread_info *thd, const ptx_instruction *pI) {
    m_thread = thd;
    m_inst = pI;
  }
  const ptx_thread_info *thread() const { return m_thread; }
  const ptx_instruction *inst() const { return m_inst; }

 private:
  const ptx_thread_info *m_thread;
  const ptx_instruction *m_inst;
};

class gpgpu_sim : public gpgpu_t {
 public:
  gpgpu_sim(const gpgpu_sim_config &config, gpgpu_context *ctx);

  void set_prop(struct cudaDeviceProp *prop);

  void launch(kernel_info_t *kinfo);
  bool can_start_kernel();
  unsigned finished_kernel();
  void set_kernel_done(kernel_info_t *kernel);
  void stop_all_running_kernels();

  void init();
  void cycle();
  bool active();
  bool cycle_insn_cta_max_hit() {
    return (m_config.gpu_max_cycle_opt && (gpu_tot_sim_cycle + gpu_sim_cycle) >=
                                              m_config.gpu_max_cycle_opt) ||
           (m_config.gpu_max_insn_opt &&
            (gpu_tot_sim_insn + gpu_sim_insn) >= m_config.gpu_max_insn_opt) ||
           (m_config.gpu_max_cta_opt &&
            (gpu_tot_issued_cta >= m_config.gpu_max_cta_opt)) ||
           (m_config.gpu_max_completed_cta_opt &&
            (gpu_completed_cta >= m_config.gpu_max_completed_cta_opt));
  }
  void print_stats(unsigned long long streamID);
  void update_stats();
  void deadlock_check();
  void inc_completed_cta() { gpu_completed_cta++; }
  void get_pdom_stack_top_info(unsigned sid, unsigned tid, unsigned *pc,
                               unsigned *rpc);

  int shared_mem_size() const;
  int shared_mem_per_block() const;
  int compute_capability_major() const;
  int compute_capability_minor() const;
  int num_registers_per_core() const;
  int num_registers_per_block() const;
  int wrp_size() const;
  int shader_clock() const;
  int max_cta_per_core() const;
  int get_max_cta(const kernel_info_t &k) const;
  const struct cudaDeviceProp *get_prop() const;
  enum divergence_support_t simd_model() const;

  unsigned threads_per_core() const;
  bool get_more_cta_left() const;
  bool kernel_more_cta_left(kernel_info_t *kernel) const;
  bool hit_max_cta_count() const;
  kernel_info_t *select_kernel();
  PowerscalingCoefficients *get_scaling_coeffs();
  void decrement_kernel_latency();

  const gpgpu_sim_config &get_config() const { return m_config; }
  void gpu_print_stat(unsigned long long streamID);
  void dump_pipeline(int mask, int s, int m) const;

  void perf_memcpy_to_gpu(size_t dst_start_addr, size_t count);

  // The next three functions added to be used by the functional simulation
  // function

  //! Get shader core configuration
  /*!
   * Returning the configuration of the shader core, used by the functional
   * simulation only so far
   */
  const shader_core_config *getShaderCoreConfig();

  //! Get shader core Memory Configuration
  /*!
   * Returning the memory configuration of the shader core, used by the
   * functional simulation only so far
   */
  const memory_config *getMemoryConfig();

  //! Get shader core SIMT cluster
  /*!
   * Returning the cluster of of the shader core, used by the functional
   * simulation so far
   */
  simt_core_cluster *getSIMTCluster();

  void hit_watchpoint(unsigned watchpoint_num, ptx_thread_info *thd,
                      const ptx_instruction *pI);

  /**
   * @brief Check if we are in SST mode
   *
   * @return true
   * @return false
   */
  bool is_SST_mode() { return m_config.is_SST_mode(); }

  // backward pointer
  class gpgpu_context *gpgpu_ctx;

 protected:
  // clocks
  void reinit_clock_domains(void);
  int next_clock_domain(void);
  void issue_block2core();
  void print_dram_stats(FILE *fout) const;
  void shader_print_runtime_stat(FILE *fout);
  void shader_print_l1_miss_stat(FILE *fout) const;
  void shader_print_cache_stats(FILE *fout) const;
  void shader_print_scheduler_stat(FILE *fout, bool print_dynamic_info) const;
  void visualizer_printstat();
  void print_shader_cycle_distro(FILE *fout) const;

  void gpgpu_debug();

 protected:
  ///// data /////
  class simt_core_cluster **m_cluster;
  class memory_partition_unit **m_memory_partition_unit;
  class memory_sub_partition **m_memory_sub_partition;

  std::vector<kernel_info_t *> m_running_kernels;
  unsigned m_last_issued_kernel;

  std::list<unsigned> m_finished_kernel;
  // m_total_cta_launched == per-kernel count. gpu_tot_issued_cta == global
  // count.
  unsigned long long m_total_cta_launched;
  unsigned long long gpu_tot_issued_cta;
  unsigned gpu_completed_cta;

  unsigned m_last_cluster_issue;
  float *average_pipeline_duty_cycle;
  float *active_sms;
  // time of next rising edge
  double core_time;
  double icnt_time;
  double dram_time;
  double l2_time;

  // debug
  bool gpu_deadlock;

  //// configuration parameters ////
  const gpgpu_sim_config &m_config;

  const struct cudaDeviceProp *m_cuda_properties;
  const shader_core_config *m_shader_config;
  const memory_config *m_memory_config;

  // stats
  class shader_core_stats *m_shader_stats;
  class memory_stats_t *m_memory_stats;
  class power_stat_t *m_power_stats;
  class gpgpu_sim_wrapper *m_gpgpusim_wrapper;
  unsigned long long last_gpu_sim_insn;

  unsigned long long last_liveness_message_time;

  std::map<std::string, FuncCache> m_special_cache_config;

  // Grid barrier state for stitched persistent kernel traces.
  // Tracks how many SMs have reached each grid barrier.
  // An SM signals by calling grid_barrier_arrive(barrier_id, sm_id).
  // Warps check grid_barrier_reached(barrier_id) before proceeding.
 public:
  void grid_barrier_arrive(int barrier_id, unsigned sm_id);
  bool grid_barrier_reached(int barrier_id) const;
 private:
  std::unordered_map<int, std::set<unsigned>> m_grid_barrier_arrivals;
  std::set<int> m_grid_barrier_triggered;  // barriers already triggered (prevents re-fire)
  unsigned m_grid_barrier_num_sms;  // number of SMs that must arrive

  // Tactile: per-sub-kernel active SM count (computed from touch schedule at init)
  std::vector<unsigned> m_tactile_active_sms;

  // PDL (Programmatic Dependent Launch): gate touch engines at SK boundaries
  std::vector<bool> m_pdl_released;  // pdl_released[sk] = touch engines may issue for this SK
  std::unordered_map<int, std::set<unsigned>> m_pdl_signals;  // per-SK SM signal set
  std::vector<std::unordered_map<unsigned, unsigned>> m_pdl_expected_demands;  // [sk][sm] -> count

 public:
  void pdl_signal(unsigned sm_id, int sk_idx);
  bool is_pdl_released(int sk_idx) const;
  void pdl_init(unsigned num_sks);

  // S33 TIB (touch-issue barrier): release SK i+1 touches when all SMs have
  // ISSUED their last SK-i touch (vs PDL = all demand loads issued).
  void tib_signal(unsigned sm_id, int sk_idx);
  bool is_tib_released(int sk_idx) const;
  unsigned tactile_num_sks() const { return m_pdl_released.size(); }
  // Per-SM limit computation (W: weighted by per-(SK,SM) page share) and push
  // to all touch engines (TIB: elementwise min over [demand SK .. max released]).
  void compute_tactile_limits(int sk, std::vector<unsigned> &hta_limit,
                              std::vector<unsigned> &probe, unsigned *cushion,
                              bool verbose);
  void apply_tactile_limits(int sk, const char *ctx);
  // Telemetry: global HTA tag count and landed-unconsumed (PRESENT entries)
  // occupancy, HWM per barrier window. Tags != SRAM; the invariant under TIB
  // transients is landed-live <= LHB capacity, validated by present_hwm.
  void tact_hwm_delta(int tag_d, int present_d) {
    m_tact_tags_cur += tag_d;
    m_tact_present_cur += present_d;
    if (m_tact_tags_cur > m_tact_tags_hwm) m_tact_tags_hwm = m_tact_tags_cur;
    if (m_tact_present_cur > m_tact_present_hwm)
      m_tact_present_hwm = m_tact_present_cur;
  }

 private:
  // S33 TIB state (mirrors PDL)
  std::vector<bool> m_tib_released;  // tib_released[sk] = touches may issue for sk
  std::unordered_map<int, std::set<unsigned>> m_tib_signals;  // per-SK SM signal set
  int m_tib_max_released = 0;        // highest tib-released SK (temp-limit span end)
  std::unordered_map<int, unsigned long long> m_tib_release_cycle;
  std::unordered_map<int, unsigned long long> m_pdl_release_cycle;
  // S33 telemetry counters
  long long m_tact_tags_cur = 0, m_tact_present_cur = 0;
  long long m_tact_tags_hwm = 0, m_tact_present_hwm = 0;
  // S33b pour-budget credits: granted per SM at each TIB/barrier snapshot;
  // debited when an SM issues a touch for an SK beyond the demand SK.
  std::vector<long long> m_tact_pour_credit;
  unsigned long long m_tact_pour_denied = 0;

 public:
  // S33b: snapshot A = total outstanding tags (the value the TIB aggregation
  // network would carry in hardware), budget B = LHB capacity - A, split by
  // pour-SK page share. Called at each TIB release and each grid barrier.
  void tact_pour_snapshot(const char *why);
  bool tact_pour_try_debit(unsigned sm_id);

  // S54 per-CTA staging streams (-gpgpu_tactile_cta_streams): streams keyed by
  // (kernel launch order, logical CTA id); kernels numbered at launch().
  unsigned tact_kernel_seq(unsigned kernel_uid) const {
    auto it = m_tact_kernel_seq.find(kernel_uid);
    return (it != m_tact_kernel_seq.end()) ? it->second : ~0u;
  }
  unsigned tact_num_kernels() const { return m_tact_num_kernels; }
  const touch_engine_t::cta_stream_t *tact_cta_stream(unsigned kseq,
                                                      unsigned cta) const {
    auto it = m_tact_cta_streams.find(std::make_pair(kseq, cta));
    return (it != m_tact_cta_streams.end()) ? &it->second : nullptr;
  }

 private:
  void tact_load_cta_streams(const char *path);
  std::map<std::pair<unsigned, unsigned>, touch_engine_t::cta_stream_t>
      m_tact_cta_streams;
  std::unordered_map<unsigned, unsigned> m_tact_kernel_seq;  // uid -> order
  unsigned m_tact_launch_count = 0;
  unsigned m_tact_num_kernels = 0;  // kernels in the stream file (max kseq + 1)

 public:


  // Active sub-kernel index: updated at GRID_BARRIER, read by mem_fetch for MEM_HBF tagging.
  int m_active_subkernel;


  // LHB instances (one per HBM stack)
 public:
  std::vector<class lhb_t *> m_stack_lhb;       // read buffer (demand reads from here)
  std::vector<class lhb_t *> m_stack_lhb_fill;  // fill buffer (prefetch writes here)
  void swap_lhb_buffers();  // swap read <-> fill for all stacks
  void enqueue_prefetch_pages(int subkernel_idx);  // enqueue pages into prefetch queues
  unsigned get_num_stacks() const;

  // H3 prefetch: per-sub-kernel weight page lists + per-partition prefetch queues
  std::vector<std::vector<unsigned long long>> m_subkernel_weight_pages;  // virtual pages
  std::vector<std::deque<class mem_fetch *>> m_prefetch_queues;  // [partition_id] → mem_fetch*
  void trigger_h3_prefetch(int next_subkernel_idx);
  // S55 fair drain: global prefetch enqueue counter + per-partition next launch cycle
  unsigned long long m_pf_seq_next = 0;
  std::vector<unsigned long long> m_pf_next_cycle;

  // S55 WPX: Warped-Preexecution adapted to HBF, emulated on the H3 path. Each SM
  // replays its own stream into the H3 prefetch queues while it has an
  // outstanding demand HBF read, up to m_wpx_window pages past its demand
  // frontier. Requests carry no SM-side state after issue (MSHR semantics: the
  // H3 buffer installs them and frees nothing at the SM); H3 credit, eviction
  // and demand self-fetch are unchanged.
  struct wpx_sm_t {
    std::vector<unsigned long long> stream;  // current SK, VA pages in order
    std::unordered_map<unsigned long long, unsigned> pos;  // VA page -> index
    unsigned ptr = 0;           // next stream index to request
    long long frontier = -1;    // furthest demanded stream index
    std::unordered_set<const void *> outstanding;  // in-flight demand HBF reads
    unsigned long long pushed = 0, trig_cycles = 0, lead_sum = 0, max_out = 0;
    unsigned lead_max = 0;
  };
  std::vector<std::vector<std::vector<unsigned long long>>> m_wpx_streams;  // [sk][sm]
  std::vector<wpx_sm_t> m_wpx_sm;
  void wpx_begin_sk(int sk);
  void wpx_cycle();
  void wpx_on_demand_issue(unsigned sm, unsigned long long va_page, const void *mf);
  void wpx_on_demand_return(unsigned sm, const void *mf);
  void wpx_dump_stats(FILE *f);
 private:

  std::vector<std::string>
      m_executed_kernel_names;  //< names of kernel for stat printout
  std::vector<unsigned>
      m_executed_kernel_uids;  //< uids of kernel launches for stat printout
  std::map<unsigned, watchpoint_event> g_watchpoint_hits;

  std::string executed_kernel_info_string();  //< format the kernel information
                                              // into a string for stat printout
  std::string executed_kernel_name();
  void clear_executed_kernel_info();  //< clear the kernel information after
                                      // stat printout
  virtual void createSIMTCluster() = 0;

 public:
  unsigned long long gpu_sim_insn;
  unsigned long long gpu_tot_sim_insn;
  unsigned long long gpu_sim_insn_last_update;
  unsigned gpu_sim_insn_last_update_sid;
  occupancy_stats gpu_occupancy;
  occupancy_stats gpu_tot_occupancy;

  typedef struct {
    unsigned long long start_cycle;
    unsigned long long end_cycle;
  } kernel_time_t;
  std::map<unsigned long long, std::map<unsigned, kernel_time_t>>
      gpu_kernel_time;
  unsigned long long last_streamID;
  unsigned long long last_uid;
  cache_stats aggregated_l1_stats;
  cache_stats aggregated_l2_stats;

  // performance counter for stalls due to congestion.
  unsigned int gpu_stall_dramfull;
  unsigned int gpu_stall_icnt2sh;
  unsigned long long partiton_reqs_in_parallel;
  unsigned long long partiton_reqs_in_parallel_total;
  unsigned long long partiton_reqs_in_parallel_util;
  unsigned long long partiton_reqs_in_parallel_util_total;
  unsigned long long gpu_sim_cycle_parition_util;
  unsigned long long gpu_tot_sim_cycle_parition_util;
  unsigned long long partiton_replys_in_parallel;
  unsigned long long partiton_replys_in_parallel_total;

  FuncCache get_cache_config(std::string kernel_name);
  void set_cache_config(std::string kernel_name, FuncCache cacheConfig);
  bool has_special_cache_config(std::string kernel_name);
  void change_cache_config(FuncCache cache_config);
  void set_cache_config(std::string kernel_name);

  // Jin: functional simulation for CDP
 protected:
  // set by stream operation every time a functoinal simulation is done
  bool m_functional_sim;
  kernel_info_t *m_functional_sim_kernel;

 public:
  bool is_functional_sim() { return m_functional_sim; }
  kernel_info_t *get_functional_kernel() { return m_functional_sim_kernel; }
  std::vector<kernel_info_t *> get_running_kernels() {
    return m_running_kernels;
  }
  void functional_launch(kernel_info_t *k) {
    m_functional_sim = true;
    m_functional_sim_kernel = k;
  }
  void finish_functional_sim(kernel_info_t *k) {
    assert(m_functional_sim);
    assert(m_functional_sim_kernel == k);
    m_functional_sim = false;
    m_functional_sim_kernel = NULL;
  }
};

class exec_gpgpu_sim : public gpgpu_sim {
 public:
  exec_gpgpu_sim(const gpgpu_sim_config &config, gpgpu_context *ctx)
      : gpgpu_sim(config, ctx) {
    createSIMTCluster();
  }

  virtual void createSIMTCluster();
};

/**
 * @brief A GPGPUSim class customized to SST Balar interfacing
 *
 */
class sst_gpgpu_sim : public gpgpu_sim {
 public:
  sst_gpgpu_sim(const gpgpu_sim_config &config, gpgpu_context *ctx)
      : gpgpu_sim(config, ctx) {
    createSIMTCluster();
  }

  // SST memory handling
  std::vector<std::deque<mem_fetch *>>
      SST_gpgpu_reply_buffer; /** SST mem response queue */

  /**
   * @brief Receive mem request's response from SST and put
   *        it in a buffer (SST_gpgpu_reply_buffer)
   *
   * @param core_id
   * @param mem_req
   */
  void SST_receive_mem_reply(unsigned core_id, void *mem_req);

  /**
   * @brief Pop the head of the buffer queue to get the
   *        memory response
   *
   * @param core_id
   * @return mem_fetch*
   */
  mem_fetch *SST_pop_mem_reply(unsigned core_id);

  virtual void createSIMTCluster();

  // SST Balar interfacing
  /**
   * @brief Advance core and collect stats
   *
   */
  void SST_cycle();

  /**
   * @brief Wrapper of SST_cycle()
   *
   */
  void cycle();

  /**
   * @brief Whether the GPU is active, removed test for
   *        memory system since that is handled in SST
   *
   * @return true
   * @return false
   */
  bool active();

  /**
   * @brief SST mode use SST memory system instead, so the memcpy
   *        is empty here
   *
   * @param dst_start_addr
   * @param count
   */
  void perf_memcpy_to_gpu(size_t dst_start_addr, size_t count){};

  /**
   * @brief Check if the SST config matches up with the
   *        gpgpusim.config in core number
   *
   * @param sst_numcores SST core count
   */
  void SST_gpgpusim_numcores_equal_check(unsigned sst_numcores);
};

#endif
