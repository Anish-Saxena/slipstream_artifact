// Copyright (c) 2009-2021, Tor M. Aamodt, Wilson W.L. Fung, George L. Yuan,
// Ali Bakhoda, Andrew Turner, Ivan Sham, Vijay Kandiah, Nikos Hardavellas,
// Mahmoud Khairy, Junrui Pan, Timothy G. Rogers
// The University of British Columbia, Northwestern University, Purdue
// University All rights reserved.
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

#include "gpu-sim.h"
#include "lhb.h"  // for g_page_trace, dump_residence_stats

int g_hbf_active_subkernel = 0;

#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include "zlib.h"

#include "dram.h"
#include "mem_fetch.h"
#include "shader.h"
#include "shader_trace.h"

#include <time.h>
#include "addrdec.h"
#include "delayqueue.h"
#include "dram.h"
#include "gpu-cache.h"
#include "gpu-misc.h"
#include "icnt_wrapper.h"
#include "l2cache.h"
#include "lhb.h"
#include "shader.h"
#include "stat-tool.h"

#include "../../libcuda/gpgpu_context.h"
#include "../abstract_hardware_model.h"
#include "../cuda-sim/cuda-sim.h"
#include "../cuda-sim/cuda_device_runtime.h"
#include "../cuda-sim/ptx-stats.h"
#include "../cuda-sim/ptx_ir.h"
#include "../debug.h"
#include "../gpgpusim_entrypoint.h"
#include "../statwrapper.h"
#include "../trace.h"
#include "mem_latency_stat.h"
#include "power_stat.h"
#include "stats.h"
#include "visualizer.h"

#ifdef GPGPUSIM_POWER_MODEL
#include "power_interface.h"
#else
class gpgpu_sim_wrapper {};
#endif

#include <stdio.h>
#include <string.h>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

// #define MAX(a, b) (((a) > (b)) ? (a) : (b)) //redefined

bool g_interactive_debugger_enabled = false;

tr1_hash_map<new_addr_type, unsigned> address_random_interleaving;

/* Clock Domains */

#define CORE 0x01
#define L2 0x02
#define DRAM 0x04
#define ICNT 0x08

#define MEM_LATENCY_STAT_IMPL

#include "mem_latency_stat.h"

void power_config::reg_options(class OptionParser *opp) {
  option_parser_register(opp, "-accelwattch_xml_file", OPT_CSTR,
                         &g_power_config_name, "AccelWattch XML file",
                         "accelwattch_sass_sim.xml");

  option_parser_register(opp, "-power_simulation_enabled", OPT_BOOL,
                         &g_power_simulation_enabled,
                         "Turn on power simulator (1=On, 0=Off)", "0");

  option_parser_register(opp, "-power_per_cycle_dump", OPT_BOOL,
                         &g_power_per_cycle_dump,
                         "Dump detailed power output each cycle", "0");

  option_parser_register(opp, "-hw_perf_file_name", OPT_CSTR,
                         &g_hw_perf_file_name,
                         "Hardware Performance Statistics file", "hw_perf.csv");

  option_parser_register(
      opp, "-hw_perf_bench_name", OPT_CSTR, &g_hw_perf_bench_name,
      "Kernel Name in Hardware Performance Statistics file", "");

  option_parser_register(opp, "-power_simulation_mode", OPT_INT32,
                         &g_power_simulation_mode,
                         "Switch performance counter input for power "
                         "simulation (0=Sim, 1=HW, 2=HW-Sim Hybrid)",
                         "0");

  option_parser_register(opp, "-dvfs_enabled", OPT_BOOL, &g_dvfs_enabled,
                         "Turn on DVFS for power model", "0");
  option_parser_register(opp, "-aggregate_power_stats", OPT_BOOL,
                         &g_aggregate_power_stats,
                         "Accumulate power across all kernels", "0");

  // Accelwattch Hyrbid Configuration

  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_L1_RH", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_L1_RH],
      "Get L1 Read Hits for Accelwattch-Hybrid from Accel-Sim", "0");
  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_L1_RM", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_L1_RM],
      "Get L1 Read Misses for Accelwattch-Hybrid from Accel-Sim", "0");
  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_L1_WH", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_L1_WH],
      "Get L1 Write Hits for Accelwattch-Hybrid from Accel-Sim", "0");
  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_L1_WM", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_L1_WM],
      "Get L1 Write Misses for Accelwattch-Hybrid from Accel-Sim", "0");

  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_L2_RH", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_L2_RH],
      "Get L2 Read Hits for Accelwattch-Hybrid from Accel-Sim", "0");
  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_L2_RM", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_L2_RM],
      "Get L2 Read Misses for Accelwattch-Hybrid from Accel-Sim", "0");
  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_L2_WH", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_L2_WH],
      "Get L2 Write Hits for Accelwattch-Hybrid from Accel-Sim", "0");
  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_L2_WM", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_L2_WM],
      "Get L2 Write Misses for Accelwattch-Hybrid from Accel-Sim", "0");

  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_CC_ACC", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_CC_ACC],
      "Get Constant Cache Acesses for Accelwattch-Hybrid from Accel-Sim", "0");

  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_SHARED_ACC", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_SHRD_ACC],
      "Get Shared Memory Acesses for Accelwattch-Hybrid from Accel-Sim", "0");

  option_parser_register(opp, "-accelwattch_hybrid_perfsim_DRAM_RD", OPT_BOOL,
                         &accelwattch_hybrid_configuration[HW_DRAM_RD],
                         "Get DRAM Reads for Accelwattch-Hybrid from Accel-Sim",
                         "0");
  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_DRAM_WR", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_DRAM_WR],
      "Get DRAM Writes for Accelwattch-Hybrid from Accel-Sim", "0");

  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_NOC", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_NOC],
      "Get Interconnect Acesses for Accelwattch-Hybrid from Accel-Sim", "0");

  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_PIPE_DUTY", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_PIPE_DUTY],
      "Get Pipeline Duty Cycle Acesses for Accelwattch-Hybrid from Accel-Sim",
      "0");

  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_NUM_SM_IDLE", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_NUM_SM_IDLE],
      "Get Number of Idle SMs for Accelwattch-Hybrid from Accel-Sim", "0");

  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_CYCLES", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_CYCLES],
      "Get Executed Cycles for Accelwattch-Hybrid from Accel-Sim", "0");

  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_VOLTAGE", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_VOLTAGE],
      "Get Chip Voltage for Accelwattch-Hybrid from Accel-Sim", "0");

  // Output Data Formats
  option_parser_register(
      opp, "-power_trace_enabled", OPT_BOOL, &g_power_trace_enabled,
      "produce a file for the power trace (1=On, 0=Off)", "0");

  option_parser_register(
      opp, "-power_trace_zlevel", OPT_INT32, &g_power_trace_zlevel,
      "Compression level of the power trace output log (0=no comp, 9=highest)",
      "6");

  option_parser_register(
      opp, "-steady_power_levels_enabled", OPT_BOOL,
      &g_steady_power_levels_enabled,
      "produce a file for the steady power levels (1=On, 0=Off)", "0");

  option_parser_register(opp, "-steady_state_definition", OPT_CSTR,
                         &gpu_steady_state_definition,
                         "allowed deviation:number of samples", "8:4");
}

void memory_config::reg_options(class OptionParser *opp) {
  option_parser_register(opp, "-gpgpu_perf_sim_memcpy", OPT_BOOL,
                         &m_perf_sim_memcpy, "Fill the L2 cache on memcpy",
                         "1");
  option_parser_register(opp, "-gpgpu_simple_dram_model", OPT_BOOL,
                         &simple_dram_model,
                         "simple_dram_model with fixed latency and BW", "0");
  option_parser_register(opp, "-gpgpu_dram_scheduler", OPT_INT32,
                         &scheduler_type, "0 = fifo, 1 = FR-FCFS (defaul)",
                         "1");
  option_parser_register(opp, "-gpgpu_dram_partition_queues", OPT_CSTR,
                         &gpgpu_L2_queue_config, "i2$:$2d:d2$:$2i", "8:8:8:8");

  option_parser_register(opp, "-l2_ideal", OPT_BOOL, &l2_ideal,
                         "Use a ideal L2 cache that always hit", "0");
  option_parser_register(
      opp, "-gpgpu_cache:dl2", OPT_CSTR, &m_L2_config.m_config_string,
      "unified banked L2 data cache config "
      " {<sector?>:<nsets>:<bsize>:<assoc>,<rep>:<wr>:<alloc>:<wr_alloc>:<set_"
      "index_fn>,<mshr>:<N>:<merge>,<mq>:<fifo_entry>,<data_port_width>",
      "S:32:128:24,L:B:m:L:P,A:192:4,32:0,32");
  option_parser_register(opp, "-gpgpu_cache:dl2_texture_only", OPT_BOOL,
                         &m_L2_texure_only, "L2 cache used for texture only",
                         "1");
  option_parser_register(
      opp, "-gpgpu_n_mem", OPT_UINT32, &m_n_mem,
      "number of memory modules (e.g. memory controllers) in gpu", "8");
  option_parser_register(opp, "-gpgpu_n_sub_partition_per_mchannel", OPT_UINT32,
                         &m_n_sub_partition_per_memory_channel,
                         "number of memory subpartition in each memory module",
                         "1");
  option_parser_register(opp, "-gpgpu_n_mem_per_ctrlr", OPT_UINT32,
                         &gpu_n_mem_per_ctrlr,
                         "number of memory chips per memory controller", "1");
  option_parser_register(opp, "-gpgpu_memlatency_stat", OPT_INT32,
                         &gpgpu_memlatency_stat,
                         "track and display latency statistics 0x2 enables MC, "
                         "0x4 enables queue logs",
                         "0");
  option_parser_register(opp, "-gpgpu_amat_hist", OPT_BOOL, &m_amat_hist,
                         "dump per-load memory-latency histogram (log2 octaves "
                         "x16 linear sub-buckets) at print_stat (default off)",
                         "0");
  option_parser_register(opp, "-gpgpu_frfcfs_dram_sched_queue_size", OPT_INT32,
                         &gpgpu_frfcfs_dram_sched_queue_size,
                         "0 = unlimited (default); # entries per chip", "0");
  option_parser_register(opp, "-gpgpu_dram_return_queue_size", OPT_INT32,
                         &gpgpu_dram_return_queue_size,
                         "0 = unlimited (default); # entries per chip", "0");
  option_parser_register(opp, "-gpgpu_dram_buswidth", OPT_UINT32, &busW,
                         "default = 4 bytes (8 bytes per cycle at DDR)", "4");
  option_parser_register(
      opp, "-gpgpu_dram_burst_length", OPT_UINT32, &BL,
      "Burst length of each DRAM request (default = 4 data bus cycle)", "4");
  option_parser_register(opp, "-dram_data_command_freq_ratio", OPT_UINT32,
                         &data_command_freq_ratio,
                         "Frequency ratio between DRAM data bus and command "
                         "bus (default = 2 times, i.e. DDR)",
                         "2");
  option_parser_register(
      opp, "-gpgpu_dram_timing_opt", OPT_CSTR, &gpgpu_dram_timing_opt,
      "DRAM timing parameters = "
      "{nbk:tCCD:tRRD:tRCD:tRAS:tRP:tRC:CL:WL:tCDLR:tWR:nbkgrp:tCCDL:tRTPL}",
      "4:2:8:12:21:13:34:9:4:5:13:1:0:0");
  option_parser_register(opp, "-gpgpu_l2_rop_latency", OPT_UINT32, &rop_latency,
                         "ROP queue latency (default 85)", "85");
  option_parser_register(opp, "-gpgpu_l2_access_per_cycle", OPT_UINT32,
                         &m_l2_access_per_cycle,
                         "Max L2 accesses from ICNT->L2 queue per sub-partition "
                         "per cycle (default 1)",
                         "1");
  option_parser_register(opp, "-dram_latency", OPT_UINT32, &dram_latency,
                         "DRAM latency (default 30)", "30");
  option_parser_register(opp, "-dram_dual_bus_interface", OPT_UINT32,
                         &dual_bus_interface,
                         "dual_bus_interface (default = 0) ", "0");
  option_parser_register(opp, "-dram_bnk_indexing_policy", OPT_UINT32,
                         &dram_bnk_indexing_policy,
                         "dram_bnk_indexing_policy (0 = normal indexing, 1 = "
                         "Xoring with the higher bits) (Default = 0)",
                         "0");
  option_parser_register(opp, "-dram_bnkgrp_indexing_policy", OPT_UINT32,
                         &dram_bnkgrp_indexing_policy,
                         "dram_bnkgrp_indexing_policy (0 = take higher bits, 1 "
                         "= take lower bits) (Default = 0)",
                         "0");
  option_parser_register(opp, "-dram_seperate_write_queue_enable", OPT_BOOL,
                         &seperate_write_queue_enabled,
                         "Seperate_Write_Queue_Enable", "0");
  option_parser_register(opp, "-dram_write_queue_size", OPT_CSTR,
                         &write_queue_size_opt, "Write_Queue_Size", "32:28:16");
  option_parser_register(
      opp, "-dram_elimnate_rw_turnaround", OPT_BOOL, &elimnate_rw_turnaround,
      "elimnate_rw_turnaround i.e set tWTR and tRTW = 0", "0");
  option_parser_register(opp, "-icnt_flit_size", OPT_UINT32, &icnt_flit_size,
                         "icnt_flit_size", "32");
  // SST mode activate
  option_parser_register(opp, "-SST_mode", OPT_BOOL, &SST_mode, "SST mode",
                         "0");
  // Ramulator2 integration
  option_parser_register(opp, "-gpgpu_use_ramulator2", OPT_BOOL,
                         &m_use_ramulator2,
                         "Use Ramulator2 for DRAM simulation (default 0)", "0");
  option_parser_register(opp, "-gpgpu_ramulator2_config", OPT_CSTR,
                         &m_ramulator2_config,
                         "Path to Ramulator2 YAML config file", "");
  option_parser_register(opp, "-gpgpu_ramulator2_trace_channel", OPT_INT32,
                         &m_ramulator2_trace_channel,
                         "Per-request address trace for this Ramulator2 channel "
                         "(-1 = disabled)",
                         "-1");
  option_parser_register(opp, "-gpgpu_dram_response_delay_prob", OPT_FLOAT,
                         &m_ramulator2_response_delay_prob,
                         "Probability of extra DRAM read response latency "
                         "(Ramulator2 only)",
                         "0.0");
  option_parser_register(opp, "-gpgpu_dram_response_delay_ns", OPT_UINT32,
                         &m_ramulator2_response_delay_ns,
                         "Extra delay in ns for delayed DRAM read responses "
                         "(Ramulator2 only)",
                         "0");

  // HBF (High-Bandwidth Flash) configuration
  option_parser_register(opp, "-gpgpu_hbf_enabled", OPT_BOOL, &m_hbf_enabled,
                         "Enable HBF simulation: weight accesses routed to flash "
                         "with fixed latency (default 0)",
                         "0");
  option_parser_register(opp, "-gpgpu_hbf_ideal", OPT_BOOL, &m_hbf_ideal,
                         "HBF-ideal mode: all weight loads bypass DRAM and LHB, "
                         "served at BW-limited rate. No cold starts or misses. (default 0)",
                         "0");
  option_parser_register(opp, "-gpgpu_hbf_latency_ns", OPT_UINT32,
                         &m_hbf_latency_ns,
                         "HBF access latency in nanoseconds (default 20000 = 20us)",
                         "20000");
  option_parser_register(opp, "-gpgpu_hbf_weight_addr_file", OPT_CSTR,
                         &m_hbf_weight_addr_file,
                         "Path to weight address metadata JSON file "
                         "(or directory of per-kernel JSONs)",
                         "");

  // LHB (Local High-bandwidth Buffer) configuration
  option_parser_register(opp, "-gpgpu_lhb_enabled", OPT_BOOL, &m_lhb_enabled,
                         "Enable LHB staging buffer for HBF weight data (default 0)",
                         "0");
  option_parser_register(opp, "-gpgpu_lhb_size_kb", OPT_UINT32, &m_lhb_size_kb,
                         "Total LHB size in KB across all stacks "
                         "(10240=10MB for H3 scaled, 2560=2.5MB for Tactile scaled)",
                         "10240");
  option_parser_register(opp, "-gpgpu_lhb_assoc", OPT_UINT32, &m_lhb_assoc,
                         "LHB associativity (0=fully-associative, 16=16-way)",
                         "0");
  option_parser_register(opp, "-gpgpu_lhb_num_channels", OPT_UINT32,
                         &m_lhb_num_channels,
                         "Number of LHB BW channels/banks (default 16, matching HBM2E pseudo-channels)",
                         "16");
  option_parser_register(opp, "-gpgpu_lhb_channel_hash", OPT_UINT32,
                         &m_lhb_channel_hash,
                         "S54-S2: staging-buffer channel/bank selection. 0 = "
                         "page %% N for installs and 128B-line %% N for reads "
                         "(legacy); 1 = XOR fold of the page / line number's "
                         "ceil(log2 N)-bit fields, then %% N (all HBF designs, "
                         "incl. ideal-HBF read banks). default 0",
                         "0");
  option_parser_register(opp, "-gpgpu_lhb_shared_priority", OPT_BOOL,
                         &m_lhb_shared_priority,
                         "S54-S3: shared-page priority eviction. A page is "
                         "shared once STAGEs from two different SMs reach the "
                         "buffer (in-flight coalesce or resident hit); the "
                         "live-aware victim is the oldest dead unshared page, a "
                         "dead shared page only if none. default 0",
                         "0");
  option_parser_register(opp, "-gpgpu_lhb_policy", OPT_CSTR, &m_lhb_policy_str,
                         "LHB eviction policy: LRU or FIFO",
                         "LRU");
  option_parser_register(opp, "-gpgpu_lhb_demand_gated", OPT_BOOL,
                         &m_lhb_demand_gated,
                         "Gate prefetch on demand consumption (only prefetch when pages "
                         "have been accessed by demand loads) (default 0)",
                         "0");
  option_parser_register(opp, "-gpgpu_lhb_double_buffer", OPT_BOOL,
                         &m_lhb_double_buffer,
                         "Double-buffered LHB: two half-size buffers with swap at barrier "
                         "and mid-kernel when read buffer fully consumed (default 0)",
                         "0");
  option_parser_register(opp, "-gpgpu_h3_continuous_stream", OPT_BOOL,
                         &m_h3_continuous_stream,
                         "Continuous prefetch stream: enqueue all sub-kernels at init, "
                         "no flush at barriers. LRU evicts naturally. (default 0)",
                         "0");
  option_parser_register(opp, "-gpgpu_channels_per_stack", OPT_UINT32,
                         &m_channels_per_stack,
                         "Number of memory channels per HBM stack "
                         "(8 for full A100, 5 for scaled)",
                         "5");

  // H3 prefetch configuration
  option_parser_register(opp, "-gpgpu_h3_prefetch_enabled", OPT_BOOL,
                         &m_h3_prefetch_enabled,
                         "Enable H3 tensor-level prefetch at GRID_BARRIER (default 0)",
                         "0");
  option_parser_register(opp, "-gpgpu_h3_prefetch_backpressure", OPT_BOOL,
                         &m_h3_prefetch_backpressure,
                         "H3 credit flow control: launch waits on zero slot credit "
                         "(never discards); fill drops prefetch arrivals with no "
                         "free/consumed slot; demand fills force-evict the oldest "
                         "unconsumed page (default 0)",
                         "0");
  option_parser_register(opp, "-gpgpu_h3_fair_drain", OPT_BOOL, &m_h3_fair_drain,
                         "S55: with H3 backpressure, give the shared slot credit to "
                         "the OLDEST queued prefetch (global enqueue order) among "
                         "partitions whose link cadence is ready, instead of to the "
                         "partition that ticks first (partition 0 ticks first every "
                         "cycle). default 0",
                         "0");
  option_parser_register(opp, "-gpgpu_weight_pages_file", OPT_CSTR,
                         &m_weight_pages_file,
                         "Per-sub-kernel weight page JSON from gen_touch_schedule.py "
                         "(overrides weight range enumeration for H3 prefetch)",
                         "");

  // HBF debug timeline
  option_parser_register(opp, "-gpgpu_hbf_timeline_enabled", OPT_BOOL,
                         &m_hbf_timeline_enabled,
                         "Write h3_timeline.log with per-event HBF telemetry (default 0)",
                         "0");
  option_parser_register(opp, "-gpgpu_hbf_forward_at_install", OPT_BOOL,
                         &m_hbf_forward_at_install,
                         "S48: a demand that finds its weight page still in flight (or "
                         "that self-fetches it) is parked at the partition and forwarded "
                         "only when the page is actually installed in the buffer (after "
                         "the link's install cadence and a free slot), instead of when "
                         "the 20us flight timer expires. Forwarding uses no buffer read "
                         "port. Parking marks the page demand-pending (forced install). "
                         "Default 0 = legacy timing",
                         "0");

  // Tactile configuration
  option_parser_register(opp, "-gpgpu_tactile_enabled", OPT_BOOL,
                         &m_tactile_enabled,
                         "Enable Tactile touch engine + cooperative protocol (default 0)",
                         "0");
  option_parser_register(opp, "-gpgpu_tactile_touch_schedule", OPT_CSTR,
                         &m_tactile_touch_schedule,
                         "Path to per-SM touch schedule file",
                         "");
  option_parser_register(opp, "-gpgpu_tactile_cta_streams", OPT_CSTR,
                         &m_tactile_cta_streams,
                         "S54: per-CTA staging streams file (lines "
                         "'<kernel_seq> <cta_id> <va_page_hex>'; kernel_seq = "
                         "launch order). Native kernel launches: each CTA "
                         "replays its own stream from its launch to its exit, "
                         "resident CTAs share the SM's SSHR round-robin; "
                         "replaces -gpgpu_tactile_touch_schedule. default empty "
                         "= off",
                         "");
  option_parser_register(opp, "-gpgpu_total_hbf_bw_gbps", OPT_UINT32,
                         &m_total_hbf_bw_gbps,
                         "Total HBF bandwidth in GB/s for HTA_LIMIT computation "
                         "(default 250 for scaled, 2000 for full)",
                         "250");
  option_parser_register(opp, "-gpgpu_tactile_pacing_enabled", OPT_BOOL,
                         &m_tactile_pacing_enabled,
                         "Self-clocked touch pacing: probe window + cushion brake "
                         "(default 0)",
                         "0");
  option_parser_register(opp, "-gpgpu_tactile_probe_pages", OPT_UINT32,
                         &m_tactile_probe_pages,
                         "Pacing probe budget P0 in pages per SM; 0 = auto "
                         "(LHB pages / active SMs)",
                         "0");
  option_parser_register(opp, "-gpgpu_tactile_probe_pct", OPT_UINT32,
                         &m_tactile_probe_pct,
                         "Percentage scale applied to the pacing probe budget "
                         "P0 after derivation (default 100 = unscaled)",
                         "100");
  option_parser_register(opp, "-gpgpu_tactile_window_strict", OPT_BOOL,
                         &m_tactile_window_strict,
                         "Strict demand-clocked window: gate U<P0 so the issue "
                         "budget is P0+F (one touch per first fill); default 0 "
                         "= U<P0+F (budget P0+2F, window regrows to HTA limit)",
                         "0");
  option_parser_register(opp, "-gpgpu_tactile_window_growth_shift", OPT_UINT32,
                         &m_tactile_window_growth_shift,
                         "Window growth shift s: gate U<P0+(F>>s) so budget is "
                         "P0+F(1+2^-s); default 0 = shipped 2F behavior",
                         "0");
  option_parser_register(opp, "-gpgpu_lhb_live_evict", OPT_UINT32,
                         &m_lhb_live_evict,
                         "LHB installs evict only dead pages: 1 = accessed "
                         "(first touch), 2 = fully consumed + defer overflow "
                         "(idealized), 3 = fully consumed + DROP-AND-REFETCH "
                         "overflow (no storage), 4 = HEAD-WAIT (one register "
                         "per channel) + drop-behind (design of record "
                         "candidate). Default 0 = FIFO eviction",
                         "0");
  option_parser_register(opp, "-gpgpu_lhb_stage_slots", OPT_UINT32,
                         &m_lhb_stage_slots,
                         "Live-evict mode 3: bounded landing/staging slots K "
                         "(K x 4KB declared SRAM, the link RX buffers); an "
                         "overflow arrival stages if a slot is free, else "
                         "drops-and-refetches. Default 0 = pure drop",
                         "0");
  option_parser_register(opp, "-gpgpu_lhb_dead_lines", OPT_UINT32,
                         &m_lhb_dead_lines,
                         "Live-evict mode 2: sectors (32B) served before a "
                         "page counts dead (default 128 = full 4KB page)",
                         "128");
  option_parser_register(opp, "-gpgpu_lhb_live_evict_timeout", OPT_UINT32,
                         &m_lhb_live_evict_timeout,
                         "DRAM cycles a deferred install waits before forcing "
                         "baseline FIFO eviction (deadlock valve; default 30240 "
                         "~= 20us)",
                         "30240");
  option_parser_register(opp, "-gpgpu_tactile_cushion_pages", OPT_UINT32,
                         &m_tactile_cushion_pages,
                         "Pacing cushion brake C in pages per SM; 0 = disabled "
                         "(default, window-only); >0 re-enables the brake (ablation)",
                         "0");
  option_parser_register(opp, "-gpgpu_tactile_consume_threshold", OPT_UINT32,
                         &m_tactile_consume_threshold,
                         "Demand fills before an HTA entry is freed (default 64; "
                         "ablation: 1 = free-after-first-access, 1 bit/entry)",
                         "64");
  option_parser_register(opp, "-gpgpu_tactile_pdl_enabled", OPT_BOOL,
                         &m_tactile_pdl_enabled,
                         "Gate cross-sub-kernel touches on PDL release (default 1); "
                         "0 = early release ablation (weights have no producer dep)",
                         "1");
  option_parser_register(opp, "-gpgpu_tactile_hta_weighted", OPT_BOOL,
                         &m_tactile_hta_weighted,
                         "S33: weight per-SM HTA_LIMIT and probe P0 by the SM's "
                         "share of the SK's scheduled pages (sum preserved); "
                         "default 0 = uniform total/active_sms",
                         "0");
  option_parser_register(opp, "-gpgpu_tactile_touch_barrier", OPT_BOOL,
                         &m_tactile_touch_barrier,
                         "S33: release next SK's touch stream at the touch-issue "
                         "barrier (all SMs issued their last touch of current SK) "
                         "instead of PDL; per-SM occupancy gated at min(limit) "
                         "over spanned SKs until the grid barrier; default 0",
                         "0");
  option_parser_register(opp, "-gpgpu_tactile_tib_depth", OPT_UINT32,
                         &m_tactile_tib_depth,
                         "S33: cap TIB run-ahead at this many SKs beyond the "
                         "demand SK (0 = unlimited); only used with "
                         "-gpgpu_tactile_touch_barrier 1",
                         "0");
  option_parser_register(opp, "-gpgpu_tactile_pour_budget", OPT_BOOL,
                         &m_tactile_pour_budget,
                         "S33b: gate touches beyond the demand SK on snapshot "
                         "credits B = LHB pages - total outstanding tags, taken "
                         "at each TIB release / grid barrier and split by pour-"
                         "SK page share (FIFO-belt safety rule; only with "
                         "-gpgpu_tactile_touch_barrier 1); default 0",
                         "0");
  option_parser_register(opp, "-gpgpu_tactile_icnt_backpressure", OPT_BOOL,
                         &m_tactile_icnt_backpressure,
                         "S45 bug fix: check icnt_has_buffer() before pushing a "
                         "touch / NACK re-touch / demand replay into the ICNT and "
                         "defer in a per-SM FIFO when full, instead of pushing "
                         "unconditionally and tripping the assert at "
                         "local_interconnect.cc:359. The touch engine bypasses the "
                         "mem_fetch_interface full()/push() contract that all other "
                         "traffic obeys; with the rate limiter removed (FIFO belt, "
                         "or no live-evict) nothing bounds injection. default 0 = "
                         "legacy unchecked path (bit-exact)",
                         "0");
  option_parser_register(opp, "-gpgpu_tactile_hta_latency_scaled", OPT_BOOL,
                         &m_tactile_hta_latency_scaled,
                         "S46 bug fix: compute the HTA_LIMIT flight term from "
                         "-gpgpu_hbf_latency_ns instead of the hardcoded 20us. "
                         "HTA_LIMIT is a Little's-law in-flight budget "
                         "(per-SM BW share x flight time / 4KB), so with the "
                         "literal it over-provisions by exactly 20us/T at any "
                         "shorter latency (2x at 10us, 4x at 5us). default 0 = "
                         "legacy literal (bit-exact); a no-op at 20us",
                         "0");
  option_parser_register(opp, "-gpgpu_tactile_sshr_scale_pct", OPT_UINT32,
                         &m_tactile_sshr_scale_pct,
                         "S54: scale SSHRMax (HTA_LIMIT, stitched and per-CTA "
                         "modes) by pct/100 so the Little's-law window covers "
                         "the SSHR entry lifetime (flight + install/ACK + time "
                         "to release), not only the flight; S0 and the buffer "
                         "size are unchanged. default 100 = unscaled",
                         "100");
  option_parser_register(opp, "-gpgpu_tactile_fuse_kernels", OPT_BOOL,
                         &m_tactile_fuse_kernels,
                         "S54: with -gpgpu_tactile_cta_streams, treat the "
                         "kernels of the stream file as consecutive phases of ONE "
                         "fused persistent kernel (e.g. MoE FC1+FC2): each CTA's "
                         "stream = its pages of every phase in order, one "
                         "kernel-launch reset and one SSHRMax/S0 prologue; a CTA "
                         "exiting a non-final phase leaves its stream staging "
                         "on the SM until the next phase's CTA with the same id "
                         "adopts it. default 0",
                         "0");
  option_parser_register(opp, "-gpgpu_wpx_window", OPT_UINT32, &m_wpx_window,
                         "S55: Warped-Preexecution adapted to HBF (baseline, H3 "
                         "path): each SM replays its own stream (-gpgpu_wpx_schedule) "
                         "into the H3 prefetch queues, only while it has an "
                         "outstanding demand HBF load, and only up to this many "
                         "pages beyond its demand frontier; H3 credit/eviction "
                         "unchanged, H3 list not enqueued. default 0 = off",
                         "0");
  option_parser_register(opp, "-gpgpu_wpx_schedule", OPT_CSTR, &m_wpx_schedule,
                         "S55: per-SM page streams for -gpgpu_wpx_window "
                         "(touch-schedule format: sm sk page_hex)",
                         "");
  option_parser_register(opp, "-gpgpu_tactile_stream_reads", OPT_UINT32,
                         &m_tactile_stream_reads,
                         "S55: the staging engine reads its stream from HBM (one "
                         "dependent Bind-Map line per sub-kernel, then 128B rows "
                         "of 32 page entries) and issues a row's STAGEs only after "
                         "the row returns; value = rows of lookahead. Stitched "
                         "(per-SM schedule) mode only. default 0 = off",
                         "0");
  option_parser_register(opp, "-gpgpu_tactile_stream_skip_bind", OPT_BOOL,
                         &m_tactile_stream_skip_bind,
                         "S55: with -gpgpu_tactile_stream_reads, skip the runtime "
                         "Bind-Map line read (the entry is resolved at bind time "
                         "and passed by value); row 0 is still read. default 0",
                         "0");
  option_parser_register(opp, "-gpgpu_tactile_no_cross_stage", OPT_BOOL,
                         &m_tactile_no_cross_stage,
                         "S39: no cross-boundary staging — stage (touch) issue "
                         "for a sub-kernel beyond the current demand SK blocks "
                         "until the grid barrier advances it (emulates a non-"
                         "stitched deployment; PDL keeps running as telemetry); "
                         "default 0",
                         "0");
  option_parser_register(opp, "-gpgpu_tactile_page_interval_dump", OPT_BOOL,
                         &m_tactile_page_interval_dump,
                         "S39: record per-page PRESENT time and dump one "
                         "PAGE_IV line per page (present/first/last demand-fill "
                         "cycles) at end of run; default 0",
                         "0");

  // VA-to-PA page table translation
  option_parser_register(opp, "-gpgpu_va_to_pa", OPT_BOOL, &m_va_to_pa_enabled,
                         "Enable VA-to-PA translation with randomized page "
                         "mapping (default 0)",
                         "0");
  option_parser_register(opp, "-gpgpu_page_size", OPT_UINT32,
                         &m_va_to_pa_page_size,
                         "Page size in bytes for VA-to-PA translation "
                         "(default 2MB)",
                         "2097152");
  option_parser_register(opp, "-gpgpu_va_to_pa_seed", OPT_UINT32,
                         &m_va_to_pa_seed,
                         "Seed for VA-to-PA physical page randomization", "42");
  option_parser_register(
      opp, "-gpgpu_channel_size_mb", OPT_UINT32, &m_channel_size_mb,
      "Physical memory size per channel in MB (default 2048 for HBM2e 2GB)",
      "2048");

  m_address_mapping.addrdec_setoption(opp);
}

new_addr_type memory_config::va_to_pa(new_addr_type va) const {
  if (!m_va_to_pa_enabled) return va;

  uint64_t page_size = m_va_to_pa_page_size;
  uint64_t virt_page = va / page_size;
  uint64_t offset = va % page_size;

  auto it = m_page_table.find(virt_page);
  if (it != m_page_table.end()) {
    return (new_addr_type)(it->second * page_size) | offset;
  }

  // Allocate new physical page
  if (m_next_free_page >= m_free_phys_pages.size()) {
    if (!m_page_overflow_warned) {
      fprintf(stderr,
              "VA-TO-PA WARNING: Virtual address space exceeds physical "
              "capacity (%zu pages used, %zu available). Wrapping around.\n",
              m_page_table.size(), m_free_phys_pages.size());
      m_page_overflow_warned = true;
    }
    uint64_t phys_page =
        m_free_phys_pages[virt_page % m_free_phys_pages.size()];
    m_page_table[virt_page] = phys_page;
    return (new_addr_type)(phys_page * page_size) | offset;
  }

  uint64_t phys_page = m_free_phys_pages[m_next_free_page++];
  m_page_table[virt_page] = phys_page;
  return (new_addr_type)(phys_page * page_size) | offset;
}

void memory_config::load_weight_metadata(const char *path) {
  if (!path || path[0] == '\0') return;

  // Read JSON file(s). Supports single file or directory of per-kernel files.
  // Format: {"weight_base": "0x...", "weight_end": "0x...", ...}
  // or an array of such objects.
  FILE *f = fopen(path, "r");
  if (!f) {
    fprintf(stderr, "HBF WARNING: Cannot open weight metadata file: %s\n", path);
    return;
  }

  // Read entire file
  fseek(f, 0, SEEK_END);
  long fsize = ftell(f);
  fseek(f, 0, SEEK_SET);
  std::string content(fsize, '\0');
  fread(&content[0], 1, fsize, f);
  fclose(f);

  // Parse each JSON object block: { "kernel_id": N, "weight_base": "0x...", "weight_end": "0x..." }
  size_t pos = 0;
  while (true) {
    size_t obj_start = content.find('{', pos);
    if (obj_start == std::string::npos) break;
    size_t obj_end = content.find('}', obj_start);
    if (obj_end == std::string::npos) break;
    std::string obj = content.substr(obj_start, obj_end - obj_start + 1);
    pos = obj_end + 1;

    // Must have weight_base to be a weight range entry
    size_t base_pos = obj.find("\"weight_base\"");
    if (base_pos == std::string::npos) continue;

    // Extract kernel_id from this object
    int kid = -1;
    size_t kid_pos = obj.find("\"kernel_id\"");
    if (kid_pos != std::string::npos) {
      size_t kcolon = obj.find(':', kid_pos);
      if (kcolon != std::string::npos)
        kid = (int)strtol(obj.c_str() + kcolon + 1, NULL, 10);
    }

    // Extract weight_base
    size_t colon = obj.find(':', base_pos);
    size_t quote1 = obj.find('"', colon + 1);
    size_t quote2 = obj.find('"', quote1 + 1);
    std::string base_str = obj.substr(quote1 + 1, quote2 - quote1 - 1);

    // Extract weight_end
    size_t end_pos = obj.find("\"weight_end\"");
    if (end_pos == std::string::npos) continue;
    colon = obj.find(':', end_pos);
    quote1 = obj.find('"', colon + 1);
    quote2 = obj.find('"', quote1 + 1);
    std::string end_str = obj.substr(quote1 + 1, quote2 - quote1 - 1);

    uint64_t base = strtoull(base_str.c_str(), NULL, 16);
    uint64_t end = strtoull(end_str.c_str(), NULL, 16);

    if (base > 0 && end > base) {
      bool dup = false;
      for (const auto &r : m_weight_ranges) {
        if (r.base == base && r.end == end) { dup = true; break; }
      }
      if (!dup) {
        m_weight_ranges.push_back({base, end});
        if (kid >= 0) {
          m_kid_to_weight_range[kid] = {base, end};
        }
        fprintf(stdout, "HBF: Loaded weight range 0x%llx..0x%llx (%llu KB, kid=%d)\n",
                (unsigned long long)base, (unsigned long long)end,
                (unsigned long long)(end - base) / 1024, kid);
      }
    }
  }

  if (m_weight_ranges.empty()) {
    fprintf(stderr, "HBF WARNING: No weight ranges found in %s\n", path);
  } else {
    fprintf(stdout, "HBF: %zu weight range(s) loaded from %s\n",
            m_weight_ranges.size(), path);
  }
}

void memory_config::build_subkernel_weight_ranges(
    const std::vector<int> &subkernel_kids) {
  m_subkernel_weight_ranges.clear();
  for (int kid : subkernel_kids) {
    auto it = m_kid_to_weight_range.find(kid);
    if (it != m_kid_to_weight_range.end()) {
      m_subkernel_weight_ranges.push_back(it->second);
      fprintf(stdout, "HBF: Sub-kernel %zu (kid=%d) -> weight range 0x%llx..0x%llx\n",
              m_subkernel_weight_ranges.size() - 1, kid,
              (unsigned long long)it->second.base,
              (unsigned long long)it->second.end);
    } else {
      m_subkernel_weight_ranges.push_back({0, 0});  // no weights
      fprintf(stdout, "HBF: Sub-kernel %zu (kid=%d) -> no weights\n",
              m_subkernel_weight_ranges.size() - 1, kid);
    }
  }
}

void shader_core_config::reg_options(class OptionParser *opp) {
  option_parser_register(opp, "-gpgpu_simd_model", OPT_INT32, &model,
                         "1 = post-dominator", "1");
  option_parser_register(
      opp, "-gpgpu_shader_core_pipeline", OPT_CSTR,
      &gpgpu_shader_core_pipeline_opt,
      "shader core pipeline config, i.e., {<nthread>:<warpsize>}", "1024:32");
  option_parser_register(opp, "-gpgpu_tex_cache:l1", OPT_CSTR,
                         &m_L1T_config.m_config_string,
                         "per-shader L1 texture cache  (READ-ONLY) config "
                         " {<nsets>:<bsize>:<assoc>,<rep>:<wr>:<alloc>:<wr_"
                         "alloc>,<mshr>:<N>:<merge>,<mq>:<rf>}",
                         "8:128:5,L:R:m:N,F:128:4,128:2");
  option_parser_register(
      opp, "-gpgpu_const_cache:l1", OPT_CSTR, &m_L1C_config.m_config_string,
      "per-shader L1 constant memory cache  (READ-ONLY) config "
      " {<nsets>:<bsize>:<assoc>,<rep>:<wr>:<alloc>:<wr_alloc>,<mshr>:<N>:<"
      "merge>,<mq>} ",
      "64:64:2,L:R:f:N,A:2:32,4");
  option_parser_register(
      opp, "-gpgpu_cache:il1", OPT_CSTR, &m_L1I_config.m_config_string,
      "shader L1 instruction cache config "
      " {<sector?>:<nsets>:<bsize>:<assoc>,<rep>:<wr>:<alloc>:<wr_"
      "alloc>:<set_index_fn>,<mshr>:<N>:<merge>,<mq>} ",
      "N:64:128:16,L:R:f:N:L,S:2:48,4");
  option_parser_register(opp, "-gpgpu_cache:dl1", OPT_CSTR,
                         &m_L1D_config.m_config_string,
                         "per-shader L1 data cache config "
                         " {<sector?>:<nsets>:<bsize>:<assoc>,<rep>:<wr>:<"
                         "alloc>:<wr_alloc>:<set_index_fn>,<mshr>:<N>:<merge>,<"
                         "mq>:<fifo_entry>,<data_port_width> | none}",
                         "none");
  option_parser_register(opp, "-gpgpu_l1_cache_write_ratio", OPT_UINT32,
                         &m_L1D_config.m_wr_percent, "L1D write ratio", "0");
  option_parser_register(opp, "-gpgpu_l1_banks", OPT_UINT32,
                         &m_L1D_config.l1_banks, "The number of L1 cache banks",
                         "1");
  option_parser_register(opp, "-gpgpu_l1_banks_byte_interleaving", OPT_UINT32,
                         &m_L1D_config.l1_banks_byte_interleaving,
                         "l1 banks byte interleaving granularity", "32");
  option_parser_register(opp, "-gpgpu_l1_banks_hashing_function", OPT_UINT32,
                         &m_L1D_config.l1_banks_hashing_function,
                         "l1 banks hashing function", "0");
  option_parser_register(opp, "-gpgpu_l1_latency", OPT_UINT32,
                         &m_L1D_config.l1_latency, "L1 Hit Latency", "1");
  option_parser_register(opp, "-gpgpu_smem_latency", OPT_UINT32, &smem_latency,
                         "smem Latency", "3");
  option_parser_register(opp, "-gpgpu_cache:dl1PrefL1", OPT_CSTR,
                         &m_L1D_config.m_config_stringPrefL1,
                         "per-shader L1 data cache config "
                         " {<sector?>:<nsets>:<bsize>:<assoc>,<rep>:<wr>:<"
                         "alloc>:<wr_alloc>:<set_index_fn>,<mshr>:<N>:<merge>,<"
                         "mq>:<fifo_entry>,<data_port_width> | none}",
                         "none");
  option_parser_register(opp, "-gpgpu_cache:dl1PrefShared", OPT_CSTR,
                         &m_L1D_config.m_config_stringPrefShared,
                         "per-shader L1 data cache config "
                         " {<sector?>:<nsets>:<bsize>:<assoc>,<rep>:<wr>:<"
                         "alloc>:<wr_alloc>:<set_index_fn>,<mshr>:<N>:<merge>,<"
                         "mq>:<fifo_entry>,<data_port_width> | none}",
                         "none");
  option_parser_register(opp, "-gpgpu_gmem_skip_L1D", OPT_BOOL, &gmem_skip_L1D,
                         "global memory access skip L1D cache (implements "
                         "-Xptxas -dlcm=cg, default=no skip)",
                         "0");

  option_parser_register(opp, "-gpgpu_perfect_mem", OPT_BOOL,
                         &gpgpu_perfect_mem,
                         "enable perfect memory mode (no cache miss)", "0");
  option_parser_register(
      opp, "-n_regfile_gating_group", OPT_UINT32, &n_regfile_gating_group,
      "group of lanes that should be read/written together)", "4");
  option_parser_register(
      opp, "-gpgpu_clock_gated_reg_file", OPT_BOOL, &gpgpu_clock_gated_reg_file,
      "enable clock gated reg file for power calculations", "0");
  option_parser_register(
      opp, "-gpgpu_clock_gated_lanes", OPT_BOOL, &gpgpu_clock_gated_lanes,
      "enable clock gated lanes for power calculations", "0");
  option_parser_register(opp, "-gpgpu_shader_registers", OPT_UINT32,
                         &gpgpu_shader_registers,
                         "Number of registers per shader core. Limits number "
                         "of concurrent CTAs. (default 8192)",
                         "8192");
  option_parser_register(
      opp, "-gpgpu_registers_per_block", OPT_UINT32, &gpgpu_registers_per_block,
      "Maximum number of registers per CTA. (default 8192)", "8192");
  option_parser_register(opp, "-gpgpu_ignore_resources_limitation", OPT_BOOL,
                         &gpgpu_ignore_resources_limitation,
                         "gpgpu_ignore_resources_limitation (default 0)", "0");
  option_parser_register(
      opp, "-gpgpu_shader_cta", OPT_UINT32, &max_cta_per_core,
      "Maximum number of concurrent CTAs in shader (default 32)", "32");
  option_parser_register(
      opp, "-gpgpu_num_cta_barriers", OPT_UINT32, &max_barriers_per_cta,
      "Maximum number of named barriers per CTA (default 16)", "16");
  option_parser_register(opp, "-gpgpu_n_clusters", OPT_UINT32, &n_simt_clusters,
                         "number of processing clusters", "10");
  option_parser_register(opp, "-gpgpu_n_cores_per_cluster", OPT_UINT32,
                         &n_simt_cores_per_cluster,
                         "number of simd cores per cluster", "3");
  option_parser_register(opp, "-gpgpu_n_cluster_ejection_buffer_size",
                         OPT_UINT32, &n_simt_ejection_buffer_size,
                         "number of packets in ejection buffer", "8");
  option_parser_register(
      opp, "-gpgpu_n_ldst_response_buffer_size", OPT_UINT32,
      &ldst_unit_response_queue_size,
      "number of response packets in ld/st unit ejection buffer", "2");
  option_parser_register(
      opp, "-gpgpu_shmem_per_block", OPT_UINT32, &gpgpu_shmem_per_block,
      "Size of shared memory per thread block or CTA (default 48kB)", "49152");
  option_parser_register(
      opp, "-gpgpu_shmem_size", OPT_UINT32, &gpgpu_shmem_size,
      "Size of shared memory per shader core (default 16kB)", "16384");
  option_parser_register(opp, "-gpgpu_shmem_option", OPT_CSTR,
                         &gpgpu_shmem_option,
                         "Option list of shared memory sizes", "0");
  option_parser_register(
      opp, "-gpgpu_unified_l1d_size", OPT_UINT32,
      &m_L1D_config.m_unified_cache_size,
      "Size of unified data cache(L1D + shared memory) in KB", "0");
  option_parser_register(opp, "-gpgpu_adaptive_cache_config", OPT_BOOL,
                         &adaptive_cache_config, "adaptive_cache_config", "0");
  option_parser_register(
      opp, "-gpgpu_shmem_sizeDefault", OPT_UINT32, &gpgpu_shmem_sizeDefault,
      "Size of shared memory per shader core (default 16kB)", "16384");
  option_parser_register(
      opp, "-gpgpu_shmem_size_PrefL1", OPT_UINT32, &gpgpu_shmem_sizePrefL1,
      "Size of shared memory per shader core (default 16kB)", "16384");
  option_parser_register(opp, "-gpgpu_shmem_size_PrefShared", OPT_UINT32,
                         &gpgpu_shmem_sizePrefShared,
                         "Size of shared memory per shader core (default 16kB)",
                         "16384");
  option_parser_register(
      opp, "-gpgpu_shmem_num_banks", OPT_UINT32, &num_shmem_bank,
      "Number of banks in the shared memory in each shader core (default 16)",
      "16");
  option_parser_register(
      opp, "-gpgpu_shmem_limited_broadcast", OPT_BOOL, &shmem_limited_broadcast,
      "Limit shared memory to do one broadcast per cycle (default on)", "1");
  option_parser_register(opp, "-gpgpu_shmem_warp_parts", OPT_INT32,
                         &mem_warp_parts,
                         "Number of portions a warp is divided into for shared "
                         "memory bank conflict check ",
                         "2");
  option_parser_register(
      opp, "-gpgpu_mem_unit_ports", OPT_INT32, &mem_unit_ports,
      "The number of memory transactions allowed per core cycle", "1");
  option_parser_register(opp, "-gpgpu_shmem_warp_parts", OPT_INT32,
                         &mem_warp_parts,
                         "Number of portions a warp is divided into for shared "
                         "memory bank conflict check ",
                         "2");
  option_parser_register(
      opp, "-gpgpu_warpdistro_shader", OPT_INT32, &gpgpu_warpdistro_shader,
      "Specify which shader core to collect the warp size distribution from",
      "-1");
  option_parser_register(
      opp, "-gpgpu_warp_issue_shader", OPT_INT32, &gpgpu_warp_issue_shader,
      "Specify which shader core to collect the warp issue distribution from",
      "0");
  option_parser_register(opp, "-gpgpu_local_mem_map", OPT_BOOL,
                         &gpgpu_local_mem_map,
                         "Mapping from local memory space address to simulated "
                         "GPU physical address space (default = enabled)",
                         "1");
  option_parser_register(opp, "-gpgpu_num_reg_banks", OPT_INT32,
                         &gpgpu_num_reg_banks,
                         "Number of register banks (default = 8)", "8");
  option_parser_register(
      opp, "-gpgpu_reg_bank_use_warp_id", OPT_BOOL, &gpgpu_reg_bank_use_warp_id,
      "Use warp ID in mapping registers to banks (default = off)", "0");
  option_parser_register(opp, "-gpgpu_sub_core_model", OPT_BOOL,
                         &sub_core_model,
                         "Sub Core Volta/Pascal model (default = off)", "0");
  option_parser_register(opp, "-gpgpu_enable_specialized_operand_collector",
                         OPT_BOOL, &enable_specialized_operand_collector,
                         "enable_specialized_operand_collector", "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_units_sp",
                         OPT_INT32, &gpgpu_operand_collector_num_units_sp,
                         "number of collector units (default = 4)", "4");
  option_parser_register(opp, "-gpgpu_operand_collector_num_units_dp",
                         OPT_INT32, &gpgpu_operand_collector_num_units_dp,
                         "number of collector units (default = 0)", "0");
  option_parser_register(opp, "-gpgpu_operand_collector_num_units_sfu",
                         OPT_INT32, &gpgpu_operand_collector_num_units_sfu,
                         "number of collector units (default = 4)", "4");
  option_parser_register(opp, "-gpgpu_operand_collector_num_units_int",
                         OPT_INT32, &gpgpu_operand_collector_num_units_int,
                         "number of collector units (default = 0)", "0");
  option_parser_register(opp, "-gpgpu_operand_collector_num_units_tensor_core",
                         OPT_INT32,
                         &gpgpu_operand_collector_num_units_tensor_core,
                         "number of collector units (default = 4)", "4");
  option_parser_register(opp, "-gpgpu_operand_collector_num_units_mem",
                         OPT_INT32, &gpgpu_operand_collector_num_units_mem,
                         "number of collector units (default = 2)", "2");
  option_parser_register(opp, "-gpgpu_operand_collector_num_units_gen",
                         OPT_INT32, &gpgpu_operand_collector_num_units_gen,
                         "number of collector units (default = 0)", "0");
  option_parser_register(opp, "-gpgpu_operand_collector_num_in_ports_sp",
                         OPT_INT32, &gpgpu_operand_collector_num_in_ports_sp,
                         "number of collector unit in ports (default = 1)",
                         "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_in_ports_dp",
                         OPT_INT32, &gpgpu_operand_collector_num_in_ports_dp,
                         "number of collector unit in ports (default = 0)",
                         "0");
  option_parser_register(opp, "-gpgpu_operand_collector_num_in_ports_sfu",
                         OPT_INT32, &gpgpu_operand_collector_num_in_ports_sfu,
                         "number of collector unit in ports (default = 1)",
                         "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_in_ports_int",
                         OPT_INT32, &gpgpu_operand_collector_num_in_ports_int,
                         "number of collector unit in ports (default = 0)",
                         "0");
  option_parser_register(
      opp, "-gpgpu_operand_collector_num_in_ports_tensor_core", OPT_INT32,
      &gpgpu_operand_collector_num_in_ports_tensor_core,
      "number of collector unit in ports (default = 1)", "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_in_ports_mem",
                         OPT_INT32, &gpgpu_operand_collector_num_in_ports_mem,
                         "number of collector unit in ports (default = 1)",
                         "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_in_ports_gen",
                         OPT_INT32, &gpgpu_operand_collector_num_in_ports_gen,
                         "number of collector unit in ports (default = 0)",
                         "0");
  option_parser_register(opp, "-gpgpu_operand_collector_num_out_ports_sp",
                         OPT_INT32, &gpgpu_operand_collector_num_out_ports_sp,
                         "number of collector unit in ports (default = 1)",
                         "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_out_ports_dp",
                         OPT_INT32, &gpgpu_operand_collector_num_out_ports_dp,
                         "number of collector unit in ports (default = 0)",
                         "0");
  option_parser_register(opp, "-gpgpu_operand_collector_num_out_ports_sfu",
                         OPT_INT32, &gpgpu_operand_collector_num_out_ports_sfu,
                         "number of collector unit in ports (default = 1)",
                         "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_out_ports_int",
                         OPT_INT32, &gpgpu_operand_collector_num_out_ports_int,
                         "number of collector unit in ports (default = 0)",
                         "0");
  option_parser_register(
      opp, "-gpgpu_operand_collector_num_out_ports_tensor_core", OPT_INT32,
      &gpgpu_operand_collector_num_out_ports_tensor_core,
      "number of collector unit in ports (default = 1)", "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_out_ports_mem",
                         OPT_INT32, &gpgpu_operand_collector_num_out_ports_mem,
                         "number of collector unit in ports (default = 1)",
                         "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_out_ports_gen",
                         OPT_INT32, &gpgpu_operand_collector_num_out_ports_gen,
                         "number of collector unit in ports (default = 0)",
                         "0");
  option_parser_register(opp, "-gpgpu_coalesce_arch", OPT_INT32,
                         &gpgpu_coalesce_arch,
                         "Coalescing arch (GT200 = 13, Fermi = 20)", "13");
  option_parser_register(opp, "-gpgpu_num_sched_per_core", OPT_INT32,
                         &gpgpu_num_sched_per_core,
                         "Number of warp schedulers per core", "1");
  option_parser_register(opp, "-gpgpu_max_insn_issue_per_warp", OPT_INT32,
                         &gpgpu_max_insn_issue_per_warp,
                         "Max number of instructions that can be issued per "
                         "warp in one cycle by scheduler (either 1 or 2)",
                         "2");
  option_parser_register(opp, "-gpgpu_dual_issue_diff_exec_units", OPT_BOOL,
                         &gpgpu_dual_issue_diff_exec_units,
                         "should dual issue use two different execution unit "
                         "resources (Default = 1)",
                         "1");
  option_parser_register(opp, "-gpgpu_simt_core_sim_order", OPT_INT32,
                         &simt_core_sim_order,
                         "Select the simulation order of cores in a cluster "
                         "(0=Fix, 1=Round-Robin, 2=Random)",
                         "1");
  option_parser_register(
      opp, "-gpgpu_pipeline_widths", OPT_CSTR, &pipeline_widths_string,
      "Pipeline widths "
      "ID_OC_SP,ID_OC_DP,ID_OC_INT,ID_OC_SFU,ID_OC_MEM,OC_EX_SP,OC_EX_DP,OC_EX_"
      "INT,OC_EX_SFU,OC_EX_MEM,EX_WB,ID_OC_TENSOR_CORE,OC_EX_TENSOR_CORE",
      "1,1,1,1,1,1,1,1,1,1,1,1,1");
  option_parser_register(opp, "-gpgpu_tensor_core_avail", OPT_UINT32,
                         &gpgpu_tensor_core_avail,
                         "Tensor Core Available (default=0)", "0");
  option_parser_register(opp, "-gpgpu_num_sp_units", OPT_UINT32,
                         &gpgpu_num_sp_units, "Number of SP units (default=1)",
                         "1");
  option_parser_register(opp, "-gpgpu_num_dp_units", OPT_UINT32,
                         &gpgpu_num_dp_units, "Number of DP units (default=0)",
                         "0");
  option_parser_register(opp, "-gpgpu_num_int_units", OPT_UINT32,
                         &gpgpu_num_int_units,
                         "Number of INT units (default=0)", "0");
  option_parser_register(opp, "-gpgpu_num_sfu_units", OPT_UINT32,
                         &gpgpu_num_sfu_units, "Number of SF units (default=1)",
                         "1");
  option_parser_register(opp, "-gpgpu_num_tensor_core_units", OPT_UINT32,
                         &gpgpu_num_tensor_core_units,
                         "Number of tensor_core units (default=1)", "0");
  option_parser_register(
      opp, "-gpgpu_num_mem_units", OPT_UINT32, &gpgpu_num_mem_units,
      "Number if ldst units (default=1) WARNING: not hooked up to anything",
      "1");
  option_parser_register(
      opp, "-gpgpu_scheduler", OPT_CSTR, &gpgpu_scheduler_string,
      "Scheduler configuration: < lrr | gto | two_level_active > "
      "If "
      "two_level_active:<num_active_warps>:<inner_prioritization>:<outer_"
      "prioritization>"
      "For complete list of prioritization values see shader.h enum "
      "scheduler_prioritization_type"
      "Default: gto",
      "gto");

  option_parser_register(
      opp, "-gpgpu_concurrent_kernel_sm", OPT_BOOL, &gpgpu_concurrent_kernel_sm,
      "Support concurrent kernels on a SM (default = disabled)", "0");
  option_parser_register(opp, "-gpgpu_perfect_inst_const_cache", OPT_BOOL,
                         &perfect_inst_const_cache,
                         "perfect inst and const cache mode, so all inst and "
                         "const hits in the cache(default = disabled)",
                         "0");
  option_parser_register(
      opp, "-gpgpu_inst_fetch_throughput", OPT_INT32, &inst_fetch_throughput,
      "the number of fetched intruction per warp each cycle", "1");
  option_parser_register(opp, "-gpgpu_reg_file_port_throughput", OPT_INT32,
                         &reg_file_port_throughput,
                         "the number ports of the register file", "1");

  for (unsigned j = 0; j < SPECIALIZED_UNIT_NUM; ++j) {
    std::stringstream ss;
    ss << "-specialized_unit_" << j + 1;
    option_parser_register(opp, ss.str().c_str(), OPT_CSTR,
                           &specialized_unit_string[j],
                           "specialized unit config"
                           " {<enabled>,<num_units>:<latency>:<initiation>,<ID_"
                           "OC_SPEC>:<OC_EX_SPEC>,<NAME>}",
                           "0,4,4,4,4,BRA");
  }
  option_parser_register(
      opp, "-gpgpu_sm_stagger_ns", OPT_UINT32, &gpgpu_sm_stagger_ns,
      "Staggered SM launch: delay in ns between successive SM activations at "
      "kernel start. 0 = disabled (default).",
      "0");
}

void gpgpu_sim_config::reg_options(option_parser_t opp) {
  gpgpu_functional_sim_config::reg_options(opp);
  m_shader_config.reg_options(opp);
  m_memory_config.reg_options(opp);
  power_config::reg_options(opp);
  option_parser_register(opp, "-gpgpu_max_cycle", OPT_INT64, &gpu_max_cycle_opt,
                         "terminates gpu simulation early (0 = no limit)", "0");
  option_parser_register(opp, "-gpgpu_max_insn", OPT_INT64, &gpu_max_insn_opt,
                         "terminates gpu simulation early (0 = no limit)", "0");
  option_parser_register(opp, "-gpgpu_max_cta", OPT_INT32, &gpu_max_cta_opt,
                         "terminates gpu simulation early (0 = no limit)", "0");
  option_parser_register(opp, "-gpgpu_max_completed_cta", OPT_INT32,
                         &gpu_max_completed_cta_opt,
                         "terminates gpu simulation early (0 = no limit)", "0");
  option_parser_register(
      opp, "-gpgpu_cta_subset_file", OPT_CSTR, &gpgpu_cta_subset_file,
      "file listing logical CTA IDs to execute (empty = run all)", "");
  option_parser_register(
      opp, "-gpgpu_spinloop_collapse", OPT_UINT32, &gpgpu_spinloop_collapse,
      "Collapse spin-wait loops to N iterations (0=disabled)", "0");
  option_parser_register(
      opp, "-gpgpu_runtime_stat", OPT_CSTR, &gpgpu_runtime_stat,
      "display runtime statistics such as dram utilization {<freq>:<flag>}",
      "10000:0");
  option_parser_register(opp, "-liveness_message_freq", OPT_INT64,
                         &liveness_message_freq,
                         "Minimum number of seconds between simulation "
                         "liveness messages (0 = always print)",
                         "1");
  option_parser_register(opp, "-gpgpu_compute_capability_major", OPT_UINT32,
                         &gpgpu_compute_capability_major,
                         "Major compute capability version number", "7");
  option_parser_register(opp, "-gpgpu_compute_capability_minor", OPT_UINT32,
                         &gpgpu_compute_capability_minor,
                         "Minor compute capability version number", "0");
  option_parser_register(opp, "-gpgpu_flush_l1_cache", OPT_BOOL,
                         &gpgpu_flush_l1_cache,
                         "Flush L1 cache at the end of each kernel call", "0");
  option_parser_register(opp, "-gpgpu_flush_l2_cache", OPT_BOOL,
                         &gpgpu_flush_l2_cache,
                         "Flush L2 cache at the end of each kernel call", "0");
  option_parser_register(
      opp, "-gpgpu_deadlock_detect", OPT_BOOL, &gpu_deadlock_detect,
      "Stop the simulation at deadlock (1=on (default), 0=off)", "1");
  option_parser_register(
      opp, "-gpgpu_ptx_instruction_classification", OPT_INT32,
      &(gpgpu_ctx->func_sim->gpgpu_ptx_instruction_classification),
      "if enabled will classify ptx instruction types per kernel (Max 255 "
      "kernels now)",
      "0");
  option_parser_register(
      opp, "-gpgpu_ptx_sim_mode", OPT_INT32,
      &(gpgpu_ctx->func_sim->g_ptx_sim_mode),
      "Select between Performance (default) or Functional simulation (1)", "0");
  option_parser_register(opp, "-gpgpu_clock_domains", OPT_CSTR,
                         &gpgpu_clock_domains,
                         "Clock Domain Frequencies in MhZ {<Core Clock>:<ICNT "
                         "Clock>:<L2 Clock>:<DRAM Clock>}",
                         "500.0:2000.0:2000.0:2000.0");
  option_parser_register(
      opp, "-gpgpu_max_concurrent_kernel", OPT_INT32, &max_concurrent_kernel,
      "maximum kernels that can run concurrently on GPU, set this value "
      "according to max resident grids for your compute capability",
      "32");
  option_parser_register(
      opp, "-gpgpu_cflog_interval", OPT_INT32, &gpgpu_cflog_interval,
      "Interval between each snapshot in control flow logger", "0");
  option_parser_register(opp, "-visualizer_enabled", OPT_BOOL,
                         &g_visualizer_enabled,
                         "Turn on visualizer output (1=On, 0=Off)", "1");
  option_parser_register(opp, "-visualizer_outputfile", OPT_CSTR,
                         &g_visualizer_filename,
                         "Specifies the output log file for visualizer", NULL);
  option_parser_register(
      opp, "-visualizer_zlevel", OPT_INT32, &g_visualizer_zlevel,
      "Compression level of the visualizer output log (0=no comp, 9=highest)",
      "6");
  option_parser_register(opp, "-gpgpu_stack_size_limit", OPT_INT32,
                         &stack_size_limit, "GPU thread stack size", "1024");
  option_parser_register(opp, "-gpgpu_heap_size_limit", OPT_INT32,
                         &heap_size_limit, "GPU malloc heap size ", "8388608");
  option_parser_register(opp, "-gpgpu_runtime_sync_depth_limit", OPT_INT32,
                         &runtime_sync_depth_limit,
                         "GPU device runtime synchronize depth", "2");
  option_parser_register(opp, "-gpgpu_runtime_pending_launch_count_limit",
                         OPT_INT32, &runtime_pending_launch_count_limit,
                         "GPU device runtime pending launch count", "2048");
  option_parser_register(opp, "-trace_enabled", OPT_BOOL, &Trace::enabled,
                         "Turn on traces", "0");
  option_parser_register(opp, "-trace_components", OPT_CSTR, &Trace::config_str,
                         "comma seperated list of traces to enable. "
                         "Complete list found in trace_streams.tup. "
                         "Default none",
                         "none");
  option_parser_register(
      opp, "-trace_sampling_core", OPT_INT32, &Trace::sampling_core,
      "The core which is printed using CORE_DPRINTF. Default 0", "0");
  option_parser_register(opp, "-trace_sampling_memory_partition", OPT_INT32,
                         &Trace::sampling_memory_partition,
                         "The memory partition which is printed using "
                         "MEMPART_DPRINTF. Default -1 (i.e. all)",
                         "-1");
  gpgpu_ctx->stats->ptx_file_line_stats_options(opp);

  // Jin: kernel launch latency
  option_parser_register(opp, "-gpgpu_kernel_launch_latency", OPT_INT32,
                         &(gpgpu_ctx->device_runtime->g_kernel_launch_latency),
                         "Kernel launch latency in cycles. Default: 0", "0");
  option_parser_register(opp, "-gpgpu_cdp_enabled", OPT_BOOL,
                         &(gpgpu_ctx->device_runtime->g_cdp_enabled),
                         "Turn on CDP", "0");

  option_parser_register(opp, "-gpgpu_TB_launch_latency", OPT_INT32,
                         &(gpgpu_ctx->device_runtime->g_TB_launch_latency),
                         "thread block launch latency in cycles. Default: 0",
                         "0");
}

/////////////////////////////////////////////////////////////////////////////

void increment_x_then_y_then_z(dim3 &i, const dim3 &bound) {
  i.x++;
  if (i.x >= bound.x) {
    i.x = 0;
    i.y++;
    if (i.y >= bound.y) {
      i.y = 0;
      if (i.z < bound.z) i.z++;
    }
  }
}

void gpgpu_sim::launch(kernel_info_t *kinfo) {
  unsigned kernelID = kinfo->get_uid();
  unsigned long long streamID = kinfo->get_streamID();

  // S54 per-CTA streams: kernels are numbered in launch order (stream file key)
  if (m_memory_config->m_tactile_enabled &&
      m_memory_config->m_tactile_cta_streams &&
      m_memory_config->m_tactile_cta_streams[0] != '\0') {
    unsigned seq = m_tact_launch_count++;
    m_tact_kernel_seq[kernelID] = seq;
    m_active_subkernel = (int)seq;  // logging only (no per-SK ranges/gates)
    unsigned with = 0;
    for (unsigned c = 0; c < kinfo->num_blocks(); c++)
      if (tact_cta_stream(seq, c)) with++;
    fprintf(stdout,
            "TACT_KERNEL: launch seq=%u uid=%u ctas=%zu with_stream=%u @ cycle "
            "%llu\n",
            seq, kernelID, (size_t)kinfo->num_blocks(), with,
            gpu_tot_sim_cycle + gpu_sim_cycle);
  }

  kernel_time_t kernel_time = {gpu_tot_sim_cycle + gpu_sim_cycle, 0};
  if (gpu_kernel_time.find(streamID) == gpu_kernel_time.end()) {
    std::map<unsigned, kernel_time_t> new_val;
    new_val.insert(std::pair<unsigned, kernel_time_t>(kernelID, kernel_time));
    gpu_kernel_time.insert(
        std::pair<unsigned long long, std::map<unsigned, kernel_time_t>>(
            streamID, new_val));
  } else {
    gpu_kernel_time.at(streamID).insert(
        std::pair<unsigned, kernel_time_t>(kernelID, kernel_time));
    ////////// assume same kernel ID do not appear more than once
  }

  unsigned cta_size = kinfo->threads_per_cta();
  if (cta_size > m_shader_config->n_thread_per_shader) {
    printf(
        "Execution error: Shader kernel CTA (block) size is too large for "
        "microarch config.\n");
    printf("                 CTA size (x*y*z) = %u, max supported = %u\n",
           cta_size, m_shader_config->n_thread_per_shader);
    printf(
        "                 => either change -gpgpu_shader argument in "
        "gpgpusim.config file or\n");
    printf(
        "                 modify the CUDA source to decrease the kernel block "
        "size.\n");
    abort();
  }
  // Apply CTA subset filter if configured
  if (m_config.gpgpu_cta_subset_file &&
      strlen(m_config.gpgpu_cta_subset_file) > 0) {
    std::set<unsigned> subset;
    std::ifstream ifs(m_config.gpgpu_cta_subset_file);
    if (!ifs.is_open()) {
      printf("ERROR: Cannot open CTA subset file: %s\n",
             m_config.gpgpu_cta_subset_file);
      abort();
    }
    std::string line;
    while (std::getline(ifs, line)) {
      if (line.empty() || line[0] == '#') continue;
      subset.insert(std::stoul(line));
    }
    printf("CTA_SUBSET: Loaded %zu CTAs from %s for kernel %u (total grid = %zu)\n",
           subset.size(), m_config.gpgpu_cta_subset_file,
           kinfo->get_uid(), kinfo->num_blocks());
    kinfo->set_cta_subset(subset);
  }

  unsigned n = 0;
  for (n = 0; n < m_running_kernels.size(); n++) {
    if ((NULL == m_running_kernels[n]) || m_running_kernels[n]->done()) {
      m_running_kernels[n] = kinfo;
      break;
    }
  }
  assert(n < m_running_kernels.size());
}

bool gpgpu_sim::can_start_kernel() {
  for (unsigned n = 0; n < m_running_kernels.size(); n++) {
    if ((NULL == m_running_kernels[n]) || m_running_kernels[n]->done())
      return true;
  }
  return false;
}

bool gpgpu_sim::hit_max_cta_count() const {
  if (m_config.gpu_max_cta_opt != 0) {
    if ((gpu_tot_issued_cta + m_total_cta_launched) >= m_config.gpu_max_cta_opt)
      return true;
  }
  return false;
}

bool gpgpu_sim::kernel_more_cta_left(kernel_info_t *kernel) const {
  if (hit_max_cta_count()) return false;

  if (kernel && !kernel->no_more_ctas_to_run()) return true;

  return false;
}

bool gpgpu_sim::get_more_cta_left() const {
  if (hit_max_cta_count()) return false;

  for (unsigned n = 0; n < m_running_kernels.size(); n++) {
    if (m_running_kernels[n] && !m_running_kernels[n]->no_more_ctas_to_run())
      return true;
  }
  return false;
}

void gpgpu_sim::decrement_kernel_latency() {
  for (unsigned n = 0; n < m_running_kernels.size(); n++) {
    if (m_running_kernels[n] && m_running_kernels[n]->m_kernel_TB_latency)
      m_running_kernels[n]->m_kernel_TB_latency--;
  }
}

kernel_info_t *gpgpu_sim::select_kernel() {
  if (m_running_kernels[m_last_issued_kernel] &&
      !m_running_kernels[m_last_issued_kernel]->no_more_ctas_to_run() &&
      !m_running_kernels[m_last_issued_kernel]->m_kernel_TB_latency) {
    unsigned launch_uid = m_running_kernels[m_last_issued_kernel]->get_uid();
    if (std::find(m_executed_kernel_uids.begin(), m_executed_kernel_uids.end(),
                  launch_uid) == m_executed_kernel_uids.end()) {
      m_running_kernels[m_last_issued_kernel]->start_cycle =
          gpu_sim_cycle + gpu_tot_sim_cycle;
      m_executed_kernel_uids.push_back(launch_uid);
      m_executed_kernel_names.push_back(
          m_running_kernels[m_last_issued_kernel]->name());
    }
    return m_running_kernels[m_last_issued_kernel];
  }

  for (unsigned n = 0; n < m_running_kernels.size(); n++) {
    unsigned idx =
        (n + m_last_issued_kernel + 1) % m_config.max_concurrent_kernel;
    if (kernel_more_cta_left(m_running_kernels[idx]) &&
        !m_running_kernels[idx]->m_kernel_TB_latency) {
      m_last_issued_kernel = idx;
      m_running_kernels[idx]->start_cycle = gpu_sim_cycle + gpu_tot_sim_cycle;
      // record this kernel for stat print if it is the first time this kernel
      // is selected for execution
      unsigned launch_uid = m_running_kernels[idx]->get_uid();
      assert(std::find(m_executed_kernel_uids.begin(),
                       m_executed_kernel_uids.end(),
                       launch_uid) == m_executed_kernel_uids.end());
      m_executed_kernel_uids.push_back(launch_uid);
      m_executed_kernel_names.push_back(m_running_kernels[idx]->name());

      return m_running_kernels[idx];
    }
  }
  return NULL;
}

unsigned gpgpu_sim::finished_kernel() {
  if (m_finished_kernel.empty()) {
    last_streamID = -1;
    return 0;
  }
  unsigned result = m_finished_kernel.front();
  m_finished_kernel.pop_front();
  return result;
}

void gpgpu_sim::set_kernel_done(kernel_info_t *kernel) {
  unsigned uid = kernel->get_uid();
  last_uid = uid;
  unsigned long long streamID = kernel->get_streamID();
  last_streamID = streamID;
  gpu_kernel_time.at(streamID).at(uid).end_cycle =
      gpu_tot_sim_cycle + gpu_sim_cycle;
  m_finished_kernel.push_back(uid);
  std::vector<kernel_info_t *>::iterator k;
  for (k = m_running_kernels.begin(); k != m_running_kernels.end(); k++) {
    if (*k == kernel) {
      kernel->end_cycle = gpu_sim_cycle + gpu_tot_sim_cycle;
      *k = NULL;
      break;
    }
  }
  assert(k != m_running_kernels.end());
}

void gpgpu_sim::stop_all_running_kernels() {
  std::vector<kernel_info_t *>::iterator k;
  for (k = m_running_kernels.begin(); k != m_running_kernels.end(); ++k) {
    if (*k != NULL) {       // If a kernel is active
      set_kernel_done(*k);  // Stop the kernel
      assert(*k == NULL);
    }
  }
}

void exec_gpgpu_sim::createSIMTCluster() {
  m_cluster = new simt_core_cluster *[m_shader_config->n_simt_clusters];
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++)
    m_cluster[i] =
        new exec_simt_core_cluster(this, i, m_shader_config, m_memory_config,
                                   m_shader_stats, m_memory_stats);
}

// SST get its own simt_cluster
void sst_gpgpu_sim::createSIMTCluster() {
  m_cluster = new simt_core_cluster *[m_shader_config->n_simt_clusters];
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++)
    m_cluster[i] =
        new sst_simt_core_cluster(this, i, m_shader_config, m_memory_config,
                                  m_shader_stats, m_memory_stats);
  SST_gpgpu_reply_buffer.resize(m_shader_config->n_simt_clusters);
}

gpgpu_sim::gpgpu_sim(const gpgpu_sim_config &config, gpgpu_context *ctx)
    : gpgpu_t(config, ctx), m_config(config) {
  gpgpu_ctx = ctx;
  m_shader_config = &m_config.m_shader_config;
  m_memory_config = &m_config.m_memory_config;
  m_active_subkernel = 0;
  g_hbf_active_subkernel = 0;
  ctx->ptx_parser->set_ptx_warp_size(m_shader_config);
  ptx_file_line_stats_create_exposed_latency_tracker(m_config.num_shader());

#ifdef GPGPUSIM_POWER_MODEL
  m_gpgpusim_wrapper = new gpgpu_sim_wrapper(
      config.g_power_simulation_enabled, config.g_power_config_name,
      config.g_power_simulation_mode, config.g_dvfs_enabled);
#endif

  m_shader_stats = new shader_core_stats(m_shader_config);
  m_memory_stats = new memory_stats_t(m_config.num_shader(), m_shader_config,
                                      m_memory_config, this);
  average_pipeline_duty_cycle = (float *)malloc(sizeof(float));
  active_sms = (float *)malloc(sizeof(float));
  m_power_stats =
      new power_stat_t(m_shader_config, average_pipeline_duty_cycle, active_sms,
                       m_shader_stats, m_memory_config, m_memory_stats);

  gpu_sim_insn = 0;
  gpu_tot_sim_insn = 0;
  gpu_tot_issued_cta = 0;
  gpu_completed_cta = 0;
  m_total_cta_launched = 0;
  gpu_deadlock = false;

  gpu_stall_dramfull = 0;
  gpu_stall_icnt2sh = 0;
  partiton_reqs_in_parallel = 0;
  partiton_reqs_in_parallel_total = 0;
  partiton_reqs_in_parallel_util = 0;
  partiton_reqs_in_parallel_util_total = 0;
  gpu_sim_cycle_parition_util = 0;
  gpu_tot_sim_cycle_parition_util = 0;
  partiton_replys_in_parallel = 0;
  partiton_replys_in_parallel_total = 0;
  last_streamID = -1;

  gpu_kernel_time.clear();

  // TODO: somehow move this logic to the sst_gpgpu_sim constructor?
  if (!m_config.is_SST_mode()) {
    // Init memory if not in SST mode
    m_memory_partition_unit =
        new memory_partition_unit *[m_memory_config->m_n_mem];
    m_memory_sub_partition =
        new memory_sub_partition *[m_memory_config->m_n_mem_sub_partition];
    for (unsigned i = 0; i < m_memory_config->m_n_mem; i++) {
      m_memory_partition_unit[i] =
          new memory_partition_unit(i, m_memory_config, m_memory_stats, this);
      for (unsigned p = 0;
           p < m_memory_config->m_n_sub_partition_per_memory_channel; p++) {
        unsigned submpid =
            i * m_memory_config->m_n_sub_partition_per_memory_channel + p;
        m_memory_sub_partition[submpid] =
            m_memory_partition_unit[i]->get_sub_partition(p);
      }
    }

    icnt_wrapper_init();
    icnt_create(m_shader_config->n_simt_clusters,
                m_memory_config->m_n_mem_sub_partition);
  }
  time_vector_create(NUM_MEM_REQ_STAT);
  fprintf(stdout,
          "GPGPU-Sim uArch: performance model initialization complete.\n");

  m_running_kernels.resize(config.max_concurrent_kernel, NULL);
  m_last_issued_kernel = 0;
  m_last_cluster_issue = m_shader_config->n_simt_clusters -
                         1;  // this causes first launch to use simt cluster 0
  *average_pipeline_duty_cycle = 0;
  *active_sms = 0;

  last_liveness_message_time = 0;

  // Jin: functional simulation for CDP
  m_functional_sim = false;
  m_functional_sim_kernel = NULL;
}

void sst_gpgpu_sim::SST_receive_mem_reply(unsigned core_id, void *mem_req) {
  assert(core_id < m_shader_config->n_simt_clusters);
  mem_fetch *mf = (mem_fetch *)mem_req;

  (SST_gpgpu_reply_buffer[core_id]).push_back(mf);
}

mem_fetch *sst_gpgpu_sim::SST_pop_mem_reply(unsigned core_id) {
  if (SST_gpgpu_reply_buffer[core_id].size() > 0) {
    mem_fetch *temp = SST_gpgpu_reply_buffer[core_id].front();
    SST_gpgpu_reply_buffer[core_id].pop_front();
    return temp;
  } else
    return NULL;
}

int gpgpu_sim::shared_mem_size() const {
  return m_shader_config->gpgpu_shmem_size;
}

int gpgpu_sim::shared_mem_per_block() const {
  return m_shader_config->gpgpu_shmem_per_block;
}

int gpgpu_sim::num_registers_per_core() const {
  return m_shader_config->gpgpu_shader_registers;
}

int gpgpu_sim::num_registers_per_block() const {
  return m_shader_config->gpgpu_registers_per_block;
}

int gpgpu_sim::wrp_size() const { return m_shader_config->warp_size; }

int gpgpu_sim::shader_clock() const { return m_config.core_freq / 1000; }

int gpgpu_sim::max_cta_per_core() const {
  return m_shader_config->max_cta_per_core;
}

int gpgpu_sim::get_max_cta(const kernel_info_t &k) const {
  return m_shader_config->max_cta(k);
}

void gpgpu_sim::set_prop(cudaDeviceProp *prop) { m_cuda_properties = prop; }

int gpgpu_sim::compute_capability_major() const {
  return m_config.gpgpu_compute_capability_major;
}

int gpgpu_sim::compute_capability_minor() const {
  return m_config.gpgpu_compute_capability_minor;
}

const struct cudaDeviceProp *gpgpu_sim::get_prop() const {
  return m_cuda_properties;
}

enum divergence_support_t gpgpu_sim::simd_model() const {
  return m_shader_config->model;
}

void gpgpu_sim_config::init_clock_domains(void) {
  sscanf(gpgpu_clock_domains, "%lf:%lf:%lf:%lf", &core_freq, &icnt_freq,
         &l2_freq, &dram_freq);
  core_freq = core_freq MhZ;
  icnt_freq = icnt_freq MhZ;
  l2_freq = l2_freq MhZ;
  dram_freq = dram_freq MhZ;
  core_period = 1 / core_freq;
  icnt_period = 1 / icnt_freq;
  dram_period = 1 / dram_freq;
  l2_period = 1 / l2_freq;
  printf("GPGPU-Sim uArch: clock freqs: %lf:%lf:%lf:%lf\n", core_freq,
         icnt_freq, l2_freq, dram_freq);
  printf("GPGPU-Sim uArch: clock periods: %.20lf:%.20lf:%.20lf:%.20lf\n",
         core_period, icnt_period, l2_period, dram_period);
}

void gpgpu_sim::reinit_clock_domains(void) {
  core_time = 0;
  dram_time = 0;
  icnt_time = 0;
  l2_time = 0;
}

bool gpgpu_sim::active() {
  if (m_config.gpu_max_cycle_opt &&
      (gpu_tot_sim_cycle + gpu_sim_cycle) >= m_config.gpu_max_cycle_opt)
    return false;
  if (m_config.gpu_max_insn_opt &&
      (gpu_tot_sim_insn + gpu_sim_insn) >= m_config.gpu_max_insn_opt)
    return false;
  if (m_config.gpu_max_cta_opt &&
      (gpu_tot_issued_cta >= m_config.gpu_max_cta_opt))
    return false;
  if (m_config.gpu_max_completed_cta_opt &&
      (gpu_completed_cta >= m_config.gpu_max_completed_cta_opt))
    return false;
  if (m_config.gpu_deadlock_detect && gpu_deadlock) return false;
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++)
    if (m_cluster[i]->get_not_completed() > 0) return true;
  ;
  for (unsigned i = 0; i < m_memory_config->m_n_mem; i++)
    if (m_memory_partition_unit[i]->busy() > 0) return true;
  ;
  if (icnt_busy()) return true;
  if (get_more_cta_left()) return true;
  return false;
}

bool sst_gpgpu_sim::active() {
  if (m_config.gpu_max_cycle_opt &&
      (gpu_tot_sim_cycle + gpu_sim_cycle) >= m_config.gpu_max_cycle_opt)
    return false;
  if (m_config.gpu_max_insn_opt &&
      (gpu_tot_sim_insn + gpu_sim_insn) >= m_config.gpu_max_insn_opt)
    return false;
  if (m_config.gpu_max_cta_opt &&
      (gpu_tot_issued_cta >= m_config.gpu_max_cta_opt))
    return false;
  if (m_config.gpu_max_completed_cta_opt &&
      (gpu_completed_cta >= m_config.gpu_max_completed_cta_opt))
    return false;
  if (m_config.gpu_deadlock_detect && gpu_deadlock) return false;
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++)
    if (m_cluster[i]->get_not_completed() > 0) return true;
  if (get_more_cta_left()) return true;
  return false;
}

// Demand-clocked touch issuance: per-SM probe budget P0 (the window).
// P0 defaults to the SM's share of the LHB (the largest blind pour that cannot
// overflow the buffer). The cushion brake C defaults to 0 = DISABLED: Session 11
// ablation showed the landed-unaccessed set S2 is a subset of the window's
// zero-fill-outstanding U, so the window already bounds it; the brake was a
// redundant, tighter clamp that throttled the slowest-consuming SM on the shared
// FIFO, producing NACKs and non-monotonic behavior in LHB size. Set
// -gpgpu_tactile_cushion_pages>0 to re-enable the brake for ablation.
// S46: flight time used by the HTA_LIMIT Little's-law budget, in seconds.
// HTA_LIMIT = (HBF BW / active SMs) * flight / 4KB is the number of outstanding
// pages that exactly sustains an SM's bandwidth share for one flight. Shipped
// code hardcoded 20e-6 here, so at a shorter modelled latency the budget
// over-provisions by 20us/T (2x at 10us, 4x at 5us) and the pacer runs ahead.
//
// The flag-off branch returns the SAME double literal in the SAME position in
// the SAME expression as the shipped code, so flag-off is bit-exact by
// construction rather than by argument. At 20us both branches agree to well
// within the truncation margin (the derived limits 87/93/101/110/152 all sit
// >=0.018 away from an integer boundary), so ON is also a no-op there.
//
// S54: -gpgpu_tactile_sshr_scale_pct scales this term, i.e. SSHRMax, by pct/100.
// Little's law needs bandwidth x the SSHR entry LIFETIME, not just the flight:
// MoE measurement at 20us = 20.8us STAGE->PRESENT + 1.25us to release = 22.0us
// (scale 110). Used only for SSHR sizing (all callers below); S0/probe and the
// buffer size are unaffected. 100 = the unscaled value returned unchanged.
static double tactile_flight_seconds(const memory_config *mc) {
  double t;
  if (!mc->m_tactile_hta_latency_scaled) t = 20e-6;
  else t = (double)mc->m_hbf_latency_ns * 1e-9;
  if (mc->m_tactile_sshr_scale_pct != 100)
    t = t * (double)mc->m_tactile_sshr_scale_pct / 100.0;
  return t;
}

static void tactile_pacing_params(const memory_config *mc, unsigned active_sms,
                                  unsigned *probe, unsigned *cushion) {
  unsigned lhb_pages = mc->m_lhb_size_kb / 4;  // 4KB pages
  *probe = mc->m_tactile_probe_pages;
  if (*probe == 0 && active_sms > 0) *probe = lhb_pages / active_sms;
  if (mc->m_tactile_probe_pct != 100)
    *probe = (*probe * mc->m_tactile_probe_pct) / 100;
  *cushion = mc->m_tactile_cushion_pages;  // 0 = brake disabled (default)
}

void gpgpu_sim::grid_barrier_arrive(int barrier_id, unsigned sm_id) {
  m_grid_barrier_arrivals[barrier_id].insert(sm_id);
  if (m_grid_barrier_arrivals[barrier_id].size() == m_grid_barrier_num_sms &&
      m_grid_barrier_triggered.find(barrier_id) == m_grid_barrier_triggered.end()) {
    m_grid_barrier_triggered.insert(barrier_id);
    // Advance active sub-kernel for per-sub-kernel MEM_HBF tagging
    m_active_subkernel = barrier_id + 1;
    g_hbf_active_subkernel = m_active_subkernel;
    fprintf(stdout, "GRID_BARRIER %d: all %u SMs arrived at cycle %llu, active_subkernel=%d\n",
            barrier_id, m_grid_barrier_num_sms,
            gpu_tot_sim_cycle + gpu_sim_cycle,
            m_active_subkernel);
    // H3 prefetch: trigger prefetch for next sub-kernel's weight pages
    // Barrier N separates sub-kernel N from sub-kernel N+1
    trigger_h3_prefetch(barrier_id + 1);

    // Tactile: advance sub-kernel and update HTA limits
    if (m_memory_config->m_tactile_enabled) {
      int next_sk = barrier_id + 1;
      unsigned active_sms = m_shader_config->num_shader();  // default: all SMs
      if (next_sk < (int)m_tactile_active_sms.size()) {
        active_sms = m_tactile_active_sms[next_sk];
      }
      if (active_sms == 0) active_sms = m_shader_config->num_shader();
      unsigned hta_limit = (unsigned)(
          (double)m_memory_config->m_total_hbf_bw_gbps * 1e9 / active_sms
          * tactile_flight_seconds(m_memory_config) / 4096);
      unsigned probe = 0, cushion = 0;
      tactile_pacing_params(m_memory_config, active_sms, &probe, &cushion);
      fprintf(stdout, "TACTILE: barrier %d -> SK%d, active_sms=%u, hta_limit=%u"
              " probe=%u cushion=%u\n",
              barrier_id, next_sk, active_sms, hta_limit, probe, cushion);
      unsigned n_clusters = m_shader_config->n_simt_clusters;
      unsigned cores_per_cluster = m_shader_config->n_simt_cores_per_cluster;
      bool s33_mode = m_memory_config->m_tactile_hta_weighted ||
                      m_memory_config->m_tactile_touch_barrier;
      for (unsigned i = 0; i < n_clusters; i++) {
        for (unsigned j = 0; j < cores_per_cluster; j++) {
          auto *te = m_cluster[i]->get_core(j)->get_touch_engine();
          if (te) {
            te->advance_subkernel(next_sk);
            te->advance_demand_tracking();
            if (!s33_mode) {
              // Shipped behavior (bit-exact flag-off path): scalar push
              // interleaved with the advances, exactly as before S33.
              te->update_hta_limit(hta_limit);
              te->update_pacing_params(probe, cushion);
            }
          }
        }
      }
      // S33: W / TIB-aware limit push (per-SM weighted; TIB span min)
      if (s33_mode) apply_tactile_limits(next_sk, "barrier");
      // S33b: barrier is a global sync — refresh pour credits (demand SK just
      // advanced, so the pour set and the outstanding population both changed)
      tact_pour_snapshot("barrier");
      // S33 telemetry: release-lead + per-window occupancy high-water marks
      {
        unsigned long long now = gpu_tot_sim_cycle + gpu_sim_cycle;
        unsigned long long tib_c = m_tib_release_cycle.count(next_sk)
                                       ? m_tib_release_cycle[next_sk] : 0;
        unsigned long long pdl_c = m_pdl_release_cycle.count(next_sk)
                                       ? m_pdl_release_cycle[next_sk] : 0;
        fprintf(stdout,
                "TACT_SK: sk=%d tib_rel=%llu pdl_rel=%llu barrier=%llu "
                "tags_hwm=%lld landed_hwm=%lld\n",
                next_sk, tib_c, pdl_c, now, m_tact_tags_hwm,
                m_tact_present_hwm);
        m_tact_tags_hwm = m_tact_tags_cur;
        m_tact_present_hwm = m_tact_present_cur;
      }
    }
  }
}

bool gpgpu_sim::grid_barrier_reached(int barrier_id) const {
  auto it = m_grid_barrier_arrivals.find(barrier_id);
  if (it == m_grid_barrier_arrivals.end()) return false;
  return it->second.size() >= m_grid_barrier_num_sms;
}

void gpgpu_sim::pdl_init(unsigned num_sks) {
  m_pdl_released.resize(num_sks, false);
  m_pdl_expected_demands.resize(num_sks);
  // S33 TIB state (SK0 always released, like PDL)
  m_tib_released.assign(num_sks, false);
  if (num_sks > 0) m_tib_released[0] = true;
  m_tib_max_released = 0;
  m_tib_signals.clear();
  // S33b: pour credits start at zero (first TIB release takes the snapshot)
  m_tact_pour_credit.assign(m_shader_config->num_shader(), 0);
}

bool gpgpu_sim::is_pdl_released(int sk_idx) const {
  if (sk_idx < 0 || sk_idx >= (int)m_pdl_released.size()) return true;
  return m_pdl_released[sk_idx];
}


void gpgpu_sim::pdl_signal(unsigned sm_id, int sk_idx) {
  if (sk_idx < 0 || sk_idx >= (int)m_pdl_released.size()) return;
  int next_sk = sk_idx + 1;
  if (next_sk >= (int)m_pdl_released.size()) return;  // last SK, nothing to release
  if (m_pdl_released[next_sk]) return;  // next SK already released

  m_pdl_signals[sk_idx].insert(sm_id);

  // Check if all active SMs for this SK have signaled
  unsigned active_sms = (sk_idx < (int)m_tactile_active_sms.size())
                            ? m_tactile_active_sms[sk_idx]
                            : m_shader_config->num_shader();
  if (active_sms == 0) active_sms = m_shader_config->num_shader();

  // We need ALL SMs (not just active ones) to signal — idle SMs auto-signal at init
  // Actually, we need total num_shader signals since idle SMs also participate
  unsigned total_sms = m_shader_config->num_shader();
  if (m_pdl_signals[sk_idx].size() >= total_sms) {
    // All SMs have signaled — release next SK
    if (next_sk < (int)m_pdl_released.size()) {
      m_pdl_released[next_sk] = true;
      m_pdl_release_cycle[next_sk] = gpu_tot_sim_cycle + gpu_sim_cycle;

      // Resize HTA_LIMIT for next SK's active SM count
      unsigned next_active = (next_sk < (int)m_tactile_active_sms.size())
                                 ? m_tactile_active_sms[next_sk]
                                 : m_shader_config->num_shader();
      if (next_active == 0) next_active = m_shader_config->num_shader();
      unsigned hta_limit = (unsigned)(
          (double)m_memory_config->m_total_hbf_bw_gbps * 1e9 / next_active
          * tactile_flight_seconds(m_memory_config) / 4096);
      unsigned probe = 0, cushion = 0;
      tactile_pacing_params(m_memory_config, next_active, &probe, &cushion);

      fprintf(stdout, "PDL: SK%d all %zu SMs signaled @ cycle %llu -> release SK%d (active_sms=%u, hta_limit=%u probe=%u cushion=%u)\n",
              sk_idx, m_pdl_signals[sk_idx].size(),
              gpu_tot_sim_cycle + gpu_sim_cycle,
              next_sk, next_active, hta_limit, probe, cushion);

      // Update HTA limits on all touch engines. S33: with TIB on, PDL runs
      // as telemetry only — the touch gate and limit pushes belong to TIB
      // (a full-limit push here would clobber the temp min limits).
      if (!m_memory_config->m_tactile_touch_barrier) {
        apply_tactile_limits(next_sk, "pdl");
      }

      // Auto-signal idle SMs for the just-released SK (non-recursive).
      // Insert directly into signal set — do NOT call pdl_signal recursively.
      if (next_sk < (int)m_pdl_expected_demands.size()) {
        for (unsigned sm = 0; sm < total_sms; sm++) {
          auto it = m_pdl_expected_demands[next_sk].find(sm);
          if (it == m_pdl_expected_demands[next_sk].end() || it->second == 0) {
            m_pdl_signals[next_sk].insert(sm);
          }
        }
        // Note: even if all SMs are idle for next_sk (e.g., non-GEMM SK),
        // we do NOT release SK(next_sk+1) here. The active SMs' demand
        // tracking will signal via record_demand_issued when they finish
        // next_sk's demands (which is immediate for 0-demand SKs).
        // The barrier handler's advance_demand_tracking() will trigger this.
      }
    }
  }
}

// S33: per-SM HTA_LIMIT and probe P0 for sub-kernel `sk`.
// Unweighted (default): every SM gets the same scalars, computed with the
// exact shipped expressions (flag-off behavior bit-exact).
// Weighted (-gpgpu_tactile_hta_weighted): limit_sm = round(total_tags *
// pages[sk][sm] / total_pages[sk]), probe_sm likewise vs lhb_pages — sums
// preserved up to rounding. SMs with no pages in `sk` keep the unweighted
// scalar as a placeholder (they issue nothing for this SK).
void gpgpu_sim::compute_tactile_limits(int sk, std::vector<unsigned> &hta_limit,
                                       std::vector<unsigned> &probe,
                                       unsigned *cushion, bool verbose) {
  unsigned nsm = m_shader_config->num_shader();
  unsigned active_sms = nsm;
  if (sk >= 0 && sk < (int)m_tactile_active_sms.size())
    active_sms = m_tactile_active_sms[sk];
  if (active_sms == 0) active_sms = nsm;
  unsigned scalar_limit = (unsigned)(
      (double)m_memory_config->m_total_hbf_bw_gbps * 1e9 / active_sms
      * tactile_flight_seconds(m_memory_config) / 4096);
  unsigned scalar_probe = 0;
  tactile_pacing_params(m_memory_config, active_sms, &scalar_probe, cushion);
  hta_limit.assign(nsm, scalar_limit);
  probe.assign(nsm, scalar_probe);
  if (!m_memory_config->m_tactile_hta_weighted) return;
  if (sk < 0 || sk >= (int)m_pdl_expected_demands.size()) return;
  const auto &per_sm = m_pdl_expected_demands[sk];
  unsigned long long total_pages = 0;
  for (auto &kv : per_sm) total_pages += kv.second;
  if (total_pages == 0) return;
  double total_tags = (double)m_memory_config->m_total_hbf_bw_gbps * 1e9
                      * tactile_flight_seconds(m_memory_config) / 4096;
  unsigned lhb_pages = m_memory_config->m_lhb_size_kb / 4;
  bool probe_explicit = (m_memory_config->m_tactile_probe_pages != 0);
  unsigned long long sum_lim = 0, sum_probe = 0;
  unsigned lim_min = UINT_MAX, lim_max = 0;
  for (unsigned sm = 0; sm < nsm; sm++) {
    auto it = per_sm.find(sm);
    unsigned pages = (it != per_sm.end()) ? it->second : 0;
    if (pages == 0) continue;
    double share = (double)pages / (double)total_pages;
    unsigned lim = (unsigned)(total_tags * share + 0.5);
    if (lim == 0) lim = 1;
    hta_limit[sm] = lim;
    if (!probe_explicit) {
      unsigned p = (unsigned)((double)lhb_pages * share + 0.5);
      if (p == 0) p = 1;
      if (m_memory_config->m_tactile_probe_pct != 100)
        p = (p * m_memory_config->m_tactile_probe_pct) / 100;
      if (p == 0) p = 1;
      probe[sm] = p;
    }
    sum_lim += lim;
    sum_probe += probe[sm];
    if (lim < lim_min) lim_min = lim;
    if (lim > lim_max) lim_max = lim;
  }
  if (verbose) {
    fprintf(stdout,
            "TACT_WLIM: sk=%d active_sms=%u total_pages=%llu sum_limit=%llu "
            "total_tags=%.0f lim=[%u..%u] sum_probe=%llu lhb_pages=%u\n",
            sk, active_sms, total_pages, sum_lim, total_tags, lim_min, lim_max,
            sum_probe, lhb_pages);
    // Sum check: rounding can deviate at most 0.5 per active SM
    if ((double)sum_lim > total_tags + active_sms ||
        (double)sum_lim + active_sms < total_tags)
      fprintf(stdout,
              "TACT_WLIM_WARN: sk=%d sum_limit=%llu deviates from "
              "total_tags=%.0f beyond rounding\n",
              sk, sum_lim, total_tags);
  }
}

// S33: push per-SM limits to every touch engine. With TIB on, the pushed
// limit is the elementwise min over all SKs from the current demand SK to the
// highest tib-released SK, so new issues in the TIB->barrier window obey the
// tightest limit any spanned SK imposes on that SM. min() gates NEW issues
// only — it cannot retract in-flight tags; the landed-live <= LHB invariant
// is validated empirically via the TACT_SK landed_hwm telemetry.
void gpgpu_sim::apply_tactile_limits(int sk, const char *ctx) {
  unsigned nsm = m_shader_config->num_shader();
  std::vector<unsigned> lim, probe;
  unsigned cushion = 0;
  compute_tactile_limits(sk, lim, probe, &cushion,
                         m_memory_config->m_tactile_hta_weighted);
  if (m_memory_config->m_tactile_touch_barrier) {
    int lo = (m_active_subkernel > 0) ? m_active_subkernel : 0;
    int hi = (m_tib_max_released > sk) ? m_tib_max_released : sk;
    if (hi < lo) hi = lo;
    for (int k = lo; k <= hi; k++) {
      if (k == sk) continue;
      std::vector<unsigned> l2, p2;
      unsigned c2 = 0;
      compute_tactile_limits(k, l2, p2, &c2, false);
      for (unsigned s = 0; s < nsm; s++) {
        if (l2[s] < lim[s]) lim[s] = l2[s];
        if (p2[s] < probe[s]) probe[s] = p2[s];
      }
    }
    unsigned lmin = UINT_MAX, lmax = 0;
    for (unsigned s = 0; s < nsm; s++) {
      if (lim[s] < lmin) lmin = lim[s];
      if (lim[s] > lmax) lmax = lim[s];
    }
    fprintf(stdout,
            "TIB_LIMITS: ctx=%s sk=%d span=[%d..%d] lim=[%u..%u] @ cycle %llu\n",
            ctx, sk, lo, hi, lmin, lmax, gpu_tot_sim_cycle + gpu_sim_cycle);
  }
  unsigned n_clusters = m_shader_config->n_simt_clusters;
  unsigned cores_per_cluster = m_shader_config->n_simt_cores_per_cluster;
  for (unsigned i = 0; i < n_clusters; i++) {
    for (unsigned j = 0; j < cores_per_cluster; j++) {
      unsigned sm_id = i * cores_per_cluster + j;
      auto *te = m_cluster[i]->get_core(j)->get_touch_engine();
      if (te && sm_id < nsm) {
        te->update_hta_limit(lim[sm_id]);
        te->update_pacing_params(probe[sm_id], cushion);
      }
    }
  }
}

// S54: load per-CTA staging streams and compute each CTA's stream-prologue
// shares, the per-CTA form of the stitched W limits: sshr = T * w / sum(w)
// with T = HBF BW x flight / 4KB (the kernel's bandwidth-delay product in
// pages), s0 = L * w / sum(w) with L = buffer pages; w = the CTA's page count
// under -gpgpu_tactile_hta_weighted, else 1; sums over the kernel's CTAs.
// An explicit -gpgpu_tactile_probe_pages is used per CTA.
void gpgpu_sim::tact_load_cta_streams(const char *path) {
  const memory_config *mc = m_memory_config;
  if (mc->m_tactile_touch_schedule && mc->m_tactile_touch_schedule[0] != '\0') {
    fprintf(stderr, "TACTILE: -gpgpu_tactile_cta_streams and "
                    "-gpgpu_tactile_touch_schedule are exclusive\n");
    abort();
  }
  if (mc->m_tactile_touch_barrier || mc->m_tactile_pour_budget) {
    fprintf(stderr, "TACTILE: -gpgpu_tactile_cta_streams does not support "
                    "touch_barrier / pour_budget (stitched-only)\n");
    abort();
  }
  FILE *f = fopen(path, "r");
  if (!f) {
    fprintf(stderr, "TACTILE: cannot open CTA streams file %s\n", path);
    abort();
  }
  char line[256];
  unsigned long long n = 0;
  while (fgets(line, sizeof(line), f)) {
    if (line[0] == '#' || line[0] == '\n') continue;
    unsigned k, c;
    unsigned long long p;
    if (sscanf(line, "%u %u %llx", &k, &c, &p) == 3) {
      m_tact_cta_streams[std::make_pair(k, c)].pages.push_back(p);
      n++;
    }
  }
  fclose(f);
  for (auto &kv : m_tact_cta_streams)
    m_tact_num_kernels = std::max(m_tact_num_kernels, kv.first.first + 1);
  // S54 fused phases: CTA c's stream = its kernel-0 pages, then kernel-1 pages,
  // ... (kept under kernel 0; later phases adopt it at their CTA launch)
  if (mc->m_tactile_fuse_kernels) {
    // per-phase page counts (for phase boundaries and per-phase S0 shares)
    std::map<unsigned, std::map<unsigned, size_t>> plen;  // phase -> cta -> pages
    for (auto &kv : m_tact_cta_streams)
      plen[kv.first.first][kv.first.second] = kv.second.pages.size();
    for (auto it = m_tact_cta_streams.begin(); it != m_tact_cta_streams.end();) {
      if (it->first.first > 0) {
        auto &dst = m_tact_cta_streams[std::make_pair(0u, it->first.second)].pages;
        dst.insert(dst.end(), it->second.pages.begin(), it->second.pages.end());
        it = m_tact_cta_streams.erase(it);
      } else {
        ++it;
      }
    }
    unsigned Lp = mc->m_lhb_size_kb / 4;
    for (auto &kv : m_tact_cta_streams) {
      unsigned c = kv.first.second;
      auto &st = kv.second;
      st.phase_start.assign(1, 0);
      st.phase_s0.clear();
      for (unsigned p = 0; p < m_tact_num_kernels; p++) {
        size_t len = plen[p].count(c) ? plen[p][c] : 0;
        double tot = 0;
        for (auto &x : plen[p]) tot += (double)x.second;
        unsigned s0p = 0;
        if (len > 0 && tot > 0) {
          s0p = (unsigned)((double)Lp * len / tot + 0.5);
          if (mc->m_tactile_probe_pct != 100) s0p = (s0p * mc->m_tactile_probe_pct) / 100;
          if (s0p == 0) s0p = 1;
        }
        st.phase_s0.push_back(s0p);
        st.phase_start.push_back(st.phase_start.back() + len);
      }
    }
    fprintf(stdout, "TACTILE: fused phases: %u kernels -> one stream per CTA "
                    "(%zu streams)\n",
            m_tact_num_kernels, m_tact_cta_streams.size());
  }
  double T = (double)mc->m_total_hbf_bw_gbps * 1e9 *
             tactile_flight_seconds(mc) / 4096;
  unsigned L = mc->m_lhb_size_kb / 4;
  bool W = mc->m_tactile_hta_weighted;
  std::map<unsigned, double> wsum;
  for (auto &kv : m_tact_cta_streams)
    wsum[kv.first.first] += W ? (double)kv.second.pages.size() : 1.0;
  struct ksum_t {
    unsigned ctas = 0, lmin = UINT_MAX, lmax = 0, pmin = UINT_MAX, pmax = 0;
    unsigned long long pages = 0, lsum = 0, psum = 0;
  };
  std::map<unsigned, ksum_t> ks;
  for (auto &kv : m_tact_cta_streams) {
    touch_engine_t::cta_stream_t &st = kv.second;
    double share = (W ? (double)st.pages.size() : 1.0) / wsum[kv.first.first];
    unsigned lim = (unsigned)(T * share + 0.5);
    if (lim == 0) lim = 1;
    unsigned p0 = mc->m_tactile_probe_pages;
    if (p0 == 0) {
      p0 = (unsigned)((double)L * share + 0.5);
      if (p0 == 0) p0 = 1;
      if (mc->m_tactile_probe_pct != 100) p0 = (p0 * mc->m_tactile_probe_pct) / 100;
      if (p0 == 0) p0 = 1;
    }
    st.sshr = lim;
    st.s0 = p0;
    ksum_t &k = ks[kv.first.first];
    k.ctas++;
    k.pages += st.pages.size();
    k.lsum += lim;
    k.psum += p0;
    k.lmin = std::min(k.lmin, lim);
    k.lmax = std::max(k.lmax, lim);
    k.pmin = std::min(k.pmin, p0);
    k.pmax = std::max(k.pmax, p0);
  }
  fprintf(stdout, "TACTILE: per-CTA streams %s: %llu entries, %zu streams, "
                  "%zu kernels, T=%.0f L=%u weighted=%d\n",
          path, n, m_tact_cta_streams.size(), ks.size(), T, L, (int)W);
  for (auto &kv : ks)
    fprintf(stdout, "TACT_STREAMS: k=%u ctas=%u pages=%llu sshr=[%u..%u] "
                    "sum=%llu s0=[%u..%u] sum=%llu\n",
            kv.first, kv.second.ctas, kv.second.pages, kv.second.lmin,
            kv.second.lmax, kv.second.lsum, kv.second.pmin, kv.second.pmax,
            kv.second.psum);
}

// S33 TIB: an SM signals sk_idx when its touch schedule has ISSUED every
// entry with SK <= sk_idx (idle SMs signal in passing via the same per-SM
// detection). When all SMs have signaled, SK sk_idx+1's touch stream is
// released under the temp (min) limits.
void gpgpu_sim::tib_signal(unsigned sm_id, int sk_idx) {
  if (sk_idx < 0 || sk_idx >= (int)m_tib_released.size()) return;
  int next_sk = sk_idx + 1;
  if (next_sk >= (int)m_tib_released.size()) return;  // last SK
  if (m_tib_released[next_sk]) return;
  m_tib_signals[sk_idx].insert(sm_id);
  unsigned total_sms = m_shader_config->num_shader();
  if (m_tib_signals[sk_idx].size() >= total_sms) {
    m_tib_released[next_sk] = true;
    if (next_sk > m_tib_max_released) m_tib_max_released = next_sk;
    unsigned long long now = gpu_tot_sim_cycle + gpu_sim_cycle;
    m_tib_release_cycle[next_sk] = now;
    fprintf(stdout,
            "TIB: SK%d all %u SMs touch-complete @ cycle %llu -> release SK%d\n",
            sk_idx, total_sms, now, next_sk);
    apply_tactile_limits(next_sk, "tib");
    tact_pour_snapshot("tib");  // S33b: fresh credits at this aggregation event
  }
}

bool gpgpu_sim::is_tib_released(int sk_idx) const {
  if (sk_idx < 0 || sk_idx >= (int)m_tib_released.size()) return true;
  return m_tib_released[sk_idx];
}

// S33b pour budget: one-shot count-down credits, refreshed at every global
// aggregation event (TIB release, grid barrier). Snapshot A = total
// outstanding tags across all SMs (= what each SM's TIB-done message would
// carry in hardware, summed at the hub). Budget B = LHB capacity - A: even if
// every outstanding page landed at once, the belt could hold them all, so the
// FIFO head prefix is provably dead for the next B installs. Consumption
// after the snapshot only mints more corpses, never fewer — a stale budget is
// conservative, never unsafe. Credits are split by the SMs' page share over
// the pour SKs (released beyond the demand SK), floor-rounded so the sum
// never exceeds B.
void gpgpu_sim::tact_pour_snapshot(const char *why) {
  if (!m_memory_config->m_tactile_pour_budget ||
      !m_memory_config->m_tactile_touch_barrier)
    return;
  unsigned nsm = m_shader_config->num_shader();
  m_tact_pour_credit.assign(nsm, 0);
  long long cap =
      (long long)(m_memory_config->m_lhb_size_kb / 4) * get_num_stacks();
  long long A = m_tact_tags_cur;
  long long B = cap - A;
  if (B < 0) B = 0;
  int lo = m_active_subkernel + 1;
  int hi = m_tib_max_released;
  unsigned long long tot = 0;
  std::vector<unsigned long long> need(nsm, 0);
  for (int sk = lo; sk <= hi && sk < (int)m_pdl_expected_demands.size(); sk++) {
    for (auto &kv : m_pdl_expected_demands[sk]) {
      if (kv.first < nsm) {
        need[kv.first] += kv.second;
        tot += kv.second;
      }
    }
  }
  long long granted = 0, gmin = 0, gmax = 0;
  if (tot > 0 && B > 0) {
    gmin = B;
    for (unsigned sm = 0; sm < nsm; sm++) {
      long long g = (long long)((double)B * need[sm] / tot);  // floor
      m_tact_pour_credit[sm] = g;
      granted += g;
      if (g < gmin) gmin = g;
      if (g > gmax) gmax = g;
    }
  }
  fprintf(stdout,
          "POUR: why=%s @ cycle %llu A=%lld cap=%lld B=%lld pour_sks=[%d..%d] "
          "granted=%lld grants=[%lld..%lld] denied_so_far=%llu\n",
          why, gpu_tot_sim_cycle + gpu_sim_cycle, A, cap, B, lo, hi, granted,
          gmin, gmax, m_tact_pour_denied);
}

bool gpgpu_sim::tact_pour_try_debit(unsigned sm_id) {
  if (m_tib_released.empty()) return true;  // no TIB state: gate inert
  if (sm_id >= m_tact_pour_credit.size()) return false;  // pre-snapshot: hold
  if (m_tact_pour_credit[sm_id] > 0) {
    m_tact_pour_credit[sm_id]--;
    return true;
  }
  m_tact_pour_denied++;
  return false;
}

unsigned gpgpu_sim::get_num_stacks() const {
  unsigned cps = m_memory_config->m_channels_per_stack;
  if (cps == 0) cps = 1;
  return (m_memory_config->m_n_mem + cps - 1) / cps;
}

void gpgpu_sim::swap_lhb_buffers() {
  assert(m_stack_lhb.size() == m_stack_lhb_fill.size());
  for (unsigned s = 0; s < m_stack_lhb.size(); s++) {
    std::swap(m_stack_lhb[s], m_stack_lhb_fill[s]);
  }
  fprintf(stdout, "LHB: double-buffer SWAP at cycle %llu rd_occ=%u/%u rd_acc=%u fill_occ=%u/%u\n",
          gpu_tot_sim_cycle + gpu_sim_cycle,
          m_stack_lhb[0]->get_occupancy(), m_stack_lhb[0]->get_capacity(),
          m_stack_lhb[0]->get_num_accessed(),
          m_stack_lhb_fill[0]->get_occupancy(), m_stack_lhb_fill[0]->get_capacity());
}

void gpgpu_sim::trigger_h3_prefetch(int next_subkernel_idx) {
  if (!m_memory_config->m_h3_prefetch_enabled) return;
  if (next_subkernel_idx < 0 ||
      (unsigned)next_subkernel_idx >= m_subkernel_weight_pages.size()) return;

  // S37: a new sub-kernel hint REPLACES the previous descriptor. Abandon any
  // unfetched remainder of the retired kernel's stream. Discard mode
  // self-drains its queues every cycle, but the backpressure queue can carry
  // entries across the barrier; those stale entries would launch during the
  // next kernel and install pages that are never consumed (slot squatting).
  // Gated on the backpressure flag: flag-off behavior is byte-identical.
  if (m_memory_config->m_h3_prefetch_backpressure &&
      !m_memory_config->m_h3_continuous_stream) {
    unsigned long long stale = 0;
    for (auto &q : m_prefetch_queues) {
      stale += q.size();
      for (mem_fetch *mf : q) delete mf;
      q.clear();
    }
    if (stale)
      fprintf(stdout, "H3_BP: dropped %llu stale queue entries at barrier (next_sk=%d)\n",
              stale, next_subkernel_idx);
  }

  // S55 WPX: the SMs feed the queues from their own streams; the H3 list is
  // not enqueued. Single buffer, flushed at the boundary exactly as H3 does.
  if (m_memory_config->m_wpx_window) {
    if (m_memory_config->m_h3_continuous_stream ||
        m_memory_config->m_lhb_double_buffer) {
      fprintf(stderr, "S55 WPX: -gpgpu_wpx_window needs per-SK single-buffer H3\n");
      abort();
    }
    for (auto *lhb : m_stack_lhb) {
      if (lhb) lhb->flush();
    }
    wpx_begin_sk(next_subkernel_idx);
    return;
  }

  // Continuous stream: all sub-kernels enqueued at init, no action at barriers
  if (m_memory_config->m_h3_continuous_stream) {
    if (next_subkernel_idx == 0) {
      // Enqueue ALL sub-kernels at sim start
      for (unsigned sk = 0; sk < m_subkernel_weight_pages.size(); sk++) {
        enqueue_prefetch_pages(sk);
      }
      fprintf(stdout, "H3_CONTINUOUS: Enqueued all %zu sub-kernels at init\n",
              m_subkernel_weight_pages.size());
    }
    // At barriers: do nothing — no flush, no enqueue. LRU evicts naturally.
    return;
  }

  // Sub-kernel boundary buffer management
  if (m_memory_config->m_lhb_double_buffer) {
    if (next_subkernel_idx == 0) {
      // First call (sim start): no prior prefetch. Both buffers empty.
      // SK0 runs cold — all demand goes through Ramulator2 + 20us HBF.
      // Prefetch SK1 (one ahead) into fill buffer so it's ready at barrier 0.
      enqueue_prefetch_pages(1);
    } else {
      // Normal barrier: swap read<->fill. The fill buffer (prefetched during
      // the previous SK) becomes the new read buffer. Clear old read -> new fill.
      swap_lhb_buffers();
      for (auto *lhb : m_stack_lhb_fill) {
        if (lhb) lhb->flush();
      }
      // Prefetch NEXT sub-kernel into the (now empty) fill buffer.
      int prefetch_target = next_subkernel_idx + 1;
      if (prefetch_target >= 0 &&
          (unsigned)prefetch_target < m_subkernel_weight_pages.size()) {
        enqueue_prefetch_pages(prefetch_target);
      }
    }
  } else {
    // Single buffer: flush and prefetch current SK's pages
    for (auto *lhb : m_stack_lhb) {
      if (lhb) lhb->flush();
    }
    enqueue_prefetch_pages(next_subkernel_idx);
  }
}

void gpgpu_sim::enqueue_prefetch_pages(int subkernel_idx) {
  if (subkernel_idx < 0 ||
      (unsigned)subkernel_idx >= m_subkernel_weight_pages.size()) return;
  const auto &pages = m_subkernel_weight_pages[subkernel_idx];
  if (pages.empty()) return;

  unsigned n_mem = m_memory_config->m_n_mem;
  unsigned long long cycle = gpu_tot_sim_cycle + gpu_sim_cycle;
  for (unsigned long long virt_page : pages) {
    new_addr_type va = (new_addr_type)(virt_page << 12);
    mem_access_t access(TOUCH_ACC, va, 128, false, gpgpu_ctx);
    mem_fetch *mf = new mem_fetch(access, NULL, 0, 8, 0, 0, 0,
                                  m_memory_config, cycle);
    unsigned partition_id = mf->get_tlx_addr().chip;
    if (partition_id >= n_mem) partition_id = partition_id % n_mem;
    mf->m_pf_seq = ++m_pf_seq_next;  // S55 fair drain order (inert when flag off)
    m_prefetch_queues[partition_id].push_back(mf);
  }

  fprintf(stdout,
          "H3_PREFETCH: Enqueued sub-kernel %d: %zu pages across %u partitions\n",
          subkernel_idx, pages.size(), n_mem);
}

void gpgpu_sim::wpx_begin_sk(int sk) {
  unsigned nsm = m_shader_config->num_shader();
  if (m_wpx_sm.empty()) {
    m_wpx_sm.resize(nsm);
    const char *fn = m_memory_config->m_wpx_schedule;
    if (!fn || !*fn) {
      fprintf(stderr, "S55 WPX: -gpgpu_wpx_schedule is required\n");
      abort();
    }
    std::ifstream in(fn);
    if (!in) {
      fprintf(stderr, "S55 WPX: cannot open %s\n", fn);
      abort();
    }
    std::string line;
    unsigned long long n = 0;
    while (std::getline(in, line)) {
      if (line.empty() || line[0] == '#') continue;
      unsigned sm;
      int k;
      unsigned long long pg;
      if (sscanf(line.c_str(), "%u %d %llx", &sm, &k, &pg) != 3) continue;
      if (sm >= nsm || k < 0) continue;
      if ((unsigned)k >= m_wpx_streams.size())
        m_wpx_streams.resize(k + 1, std::vector<std::vector<unsigned long long>>(nsm));
      m_wpx_streams[k][sm].push_back(pg);
      n++;
    }
    fprintf(stdout, "S55 WPX: window=%u pages, %llu stream entries, %zu SKs, %u SMs (%s)\n",
            m_memory_config->m_wpx_window, n, m_wpx_streams.size(), nsm, fn);
  }
  for (unsigned s = 0; s < nsm; s++) {
    wpx_sm_t &w = m_wpx_sm[s];
    if (sk >= 0 && (unsigned)sk < m_wpx_streams.size())
      w.stream = m_wpx_streams[sk][s];
    else
      w.stream.clear();
    w.pos.clear();
    for (unsigned i = 0; i < w.stream.size(); i++) w.pos.emplace(w.stream[i], i);
    w.ptr = 0;
    w.frontier = -1;
  }
}

// One request per SM per core cycle, only while the SM has an outstanding demand
// HBF read (a stalled warp), and only within m_wpx_window pages past the demand
// frontier. Pre-execution resumes at the stall point, so pages at or behind the
// frontier are never requested.
void gpgpu_sim::wpx_cycle() {
  if (m_wpx_sm.empty()) return;
  unsigned W = m_memory_config->m_wpx_window;
  unsigned n_mem = m_memory_config->m_n_mem;
  unsigned long long cycle = gpu_tot_sim_cycle + gpu_sim_cycle;
  for (auto &w : m_wpx_sm) {
    if (w.outstanding.empty() || w.stream.empty()) continue;
    w.trig_cycles++;
    unsigned start = (unsigned)(w.frontier + 1);
    if (w.ptr < start) w.ptr = start;
    unsigned lead = w.ptr - start;
    w.lead_sum += lead;
    if (lead > w.lead_max) w.lead_max = lead;
    if (w.ptr >= w.stream.size() || lead >= W) continue;
    new_addr_type va = (new_addr_type)(w.stream[w.ptr++] << 12);
    mem_access_t access(TOUCH_ACC, va, 128, false, gpgpu_ctx);
    mem_fetch *mf = new mem_fetch(access, NULL, 0, 8, 0, 0, 0, m_memory_config, cycle);
    unsigned pid = mf->get_tlx_addr().chip;
    if (pid >= n_mem) pid = pid % n_mem;
    mf->m_pf_seq = ++m_pf_seq_next;  // S55 fair drain order (inert when flag off)
    m_prefetch_queues[pid].push_back(mf);
    w.pushed++;
  }
}

void gpgpu_sim::wpx_on_demand_issue(unsigned sm, unsigned long long va_page,
                                    const void *mf) {
  if (sm >= m_wpx_sm.size()) return;
  wpx_sm_t &w = m_wpx_sm[sm];
  w.outstanding.insert(mf);
  if (w.outstanding.size() > w.max_out) w.max_out = w.outstanding.size();
  auto it = w.pos.find(va_page);
  if (it != w.pos.end() && (long long)it->second > w.frontier) w.frontier = it->second;
}

void gpgpu_sim::wpx_on_demand_return(unsigned sm, const void *mf) {
  if (sm < m_wpx_sm.size()) m_wpx_sm[sm].outstanding.erase(mf);
}

void gpgpu_sim::wpx_dump_stats(FILE *f) {
  unsigned long long P = 0, T = 0, L = 0;
  for (unsigned s = 0; s < m_wpx_sm.size(); s++) {
    const wpx_sm_t &w = m_wpx_sm[s];
    fprintf(f, "WPX_SM sm=%u pushed=%llu trig_cycles=%llu avg_lead=%.2f lead_max=%u "
            "max_out_demands=%llu residual_out=%zu\n", s, w.pushed, w.trig_cycles,
            w.trig_cycles ? (double)w.lead_sum / w.trig_cycles : 0.0, w.lead_max,
            w.max_out, w.outstanding.size());
    P += w.pushed; T += w.trig_cycles; L += w.lead_sum;
  }
  fprintf(f, "WPX_TOTAL window=%u pushed=%llu trig_cycles=%llu avg_lead=%.2f\n",
          m_memory_config->m_wpx_window, P, T, T ? (double)L / T : 0.0);
}

void gpgpu_sim::init() {
  // run a CUDA grid on the GPU microarchitecture simulator
  gpu_sim_cycle = 0;
  gpu_sim_insn = 0;
  last_gpu_sim_insn = 0;
  m_total_cta_launched = 0;
  gpu_completed_cta = 0;
  partiton_reqs_in_parallel = 0;
  partiton_replys_in_parallel = 0;
  partiton_reqs_in_parallel_util = 0;
  gpu_sim_cycle_parition_util = 0;

  // Grid barrier init: number of SMs = number of clusters × cores per cluster
  m_grid_barrier_num_sms = m_shader_config->n_simt_clusters *
                           m_shader_config->n_simt_cores_per_cluster;
  m_grid_barrier_arrivals.clear();

  // LHB initialization: one per HBM stack.
  // Created for all HBF modes (lhb_enabled, hbf_ideal, hbf_enabled).
  // HBF-ideal: infinite-capacity LHB (always hits, models perfect prefetcher).
  // H3/Tactile: finite-capacity LHB with install BW + read BW rate-limiting.
  bool need_lhb = m_memory_config->m_lhb_enabled ||
                  m_memory_config->m_hbf_ideal ||
                  m_memory_config->m_hbf_enabled;
  if (need_lhb) {
    unsigned num_stacks = get_num_stacks();
    lhb_policy_t policy = LHB_LRU;
    if (m_memory_config->m_lhb_policy_str &&
        (strcmp(m_memory_config->m_lhb_policy_str, "FIFO") == 0 ||
         strcmp(m_memory_config->m_lhb_policy_str, "fifo") == 0)) {
      policy = LHB_FIFO;
    }
    m_stack_lhb.clear();
    m_stack_lhb_fill.clear();

    if (m_memory_config->m_hbf_ideal) {
      // HBF-ideal: infinite LHB (very large capacity, always hits)
      unsigned ideal_pages = 1024 * 1024;  // ~4GB, effectively infinite
      for (unsigned s = 0; s < num_stacks; s++) {
        m_stack_lhb.push_back(new lhb_t(ideal_pages, policy, s, 0));
      }
      fprintf(stdout, "LHB: %u stacks, HBF-IDEAL (infinite capacity)\n", num_stacks);
    } else if (m_memory_config->m_lhb_enabled) {
      unsigned total_pages = (m_memory_config->m_lhb_size_kb * 1024) / 4096;
      unsigned pages_per_stack = total_pages / num_stacks;
      if (m_memory_config->m_lhb_double_buffer) {
        unsigned half_pages = pages_per_stack / 2;
        for (unsigned s = 0; s < num_stacks; s++) {
          m_stack_lhb.push_back(new lhb_t(half_pages, policy, s,
                                           m_memory_config->m_lhb_assoc));
          m_stack_lhb_fill.push_back(new lhb_t(half_pages, policy, s,
                                                m_memory_config->m_lhb_assoc));
        }
        fprintf(stdout,
                "LHB: %u stacks, DOUBLE-BUFFERED: %u pages/buffer (%u KB/buffer), "
                "%u pages total (%u KB total)\n",
                num_stacks, half_pages, half_pages * 4,
                total_pages, m_memory_config->m_lhb_size_kb);
      } else {
        for (unsigned s = 0; s < num_stacks; s++) {
          m_stack_lhb.push_back(new lhb_t(pages_per_stack, policy, s,
                                           m_memory_config->m_lhb_assoc));
        }
        fprintf(stdout,
                "LHB: %u stacks, %u pages/stack (%u KB/stack), %u pages total (%u KB total)\n",
                num_stacks, pages_per_stack, pages_per_stack * 4,
                total_pages, m_memory_config->m_lhb_size_kb);
      }
    } else if (m_memory_config->m_hbf_enabled) {
      // HBF-naive: capacity-1 LHB (always misses, coalesces via inflight tracking)
      for (unsigned s = 0; s < num_stacks; s++) {
        m_stack_lhb.push_back(new lhb_t(1, LHB_LRU, s, 0));
      }
      fprintf(stdout, "LHB: %u stacks, HBF-NAIVE (capacity=1)\n", num_stacks);
    }

    // BW rate-limiting: 250 GB/s HBF BW, banked across N channels per stack.
    unsigned total_bw_gbps = m_memory_config->m_total_hbf_bw_gbps;
    if (total_bw_gbps == 0) total_bw_gbps = 250;
    unsigned num_ch = m_memory_config->m_lhb_num_channels;
    if (num_ch == 0) num_ch = 1;
    double dram_period_ns = get_config().get_dram_period() * 1e9;
    double bw_per_channel = (double)total_bw_gbps * 1e9 / (double)(num_stacks * num_ch);

    // Per-channel install BW: one 4KB page per interval
    double page_transfer_ns = 4096.0 / bw_per_channel * 1e9;
    unsigned install_interval = (unsigned)(page_transfer_ns / dram_period_ns);
    if (install_interval == 0) install_interval = 1;

    // Per-channel read BW: one 32B sector per interval (L2 sector cache, atom_sz=32B)
    double line_transfer_ns = 32.0 / bw_per_channel * 1e9;
    unsigned read_interval = (unsigned)(line_transfer_ns / dram_period_ns);
    if (read_interval == 0) read_interval = 1;

    // Mode-3 drop-and-refetch: a dropped arrival retries after a full HBF flight
    unsigned long long retry_latency = (unsigned long long)(
        (double)m_memory_config->m_hbf_latency_ns / dram_period_ns);
    if (retry_latency == 0) retry_latency = 1;

    for (auto *lhb : m_stack_lhb) {
      lhb->set_num_channels(num_ch);
      lhb->set_channel_hash(m_memory_config->m_lhb_channel_hash);
      lhb->set_shared_priority(m_memory_config->m_lhb_shared_priority);
      lhb->set_install_interval(install_interval);
      lhb->set_read_interval(read_interval);
      lhb->set_live_evict_timeout(m_memory_config->m_lhb_live_evict_timeout);
      lhb->set_dead_lines(m_memory_config->m_lhb_dead_lines);
      lhb->set_retry_latency(retry_latency);
      lhb->set_stage_slots(m_memory_config->m_lhb_stage_slots);
    }
    for (auto *lhb : m_stack_lhb_fill) {
      lhb->set_num_channels(num_ch);
      lhb->set_channel_hash(m_memory_config->m_lhb_channel_hash);
      lhb->set_shared_priority(m_memory_config->m_lhb_shared_priority);
      lhb->set_install_interval(install_interval);
      lhb->set_read_interval(read_interval);
      lhb->set_live_evict_timeout(m_memory_config->m_lhb_live_evict_timeout);
      lhb->set_dead_lines(m_memory_config->m_lhb_dead_lines);
      lhb->set_retry_latency(retry_latency);
      lhb->set_stage_slots(m_memory_config->m_lhb_stage_slots);
    }
    fprintf(stdout, "LHB: %u channels, install_interval=%u DRAM cycles/ch (%.1f ns), "
            "read_interval=%u DRAM cycles/ch (%.1f ns), %.1f GB/s per channel, "
            "%.1f GB/s aggregate\n",
            num_ch, install_interval, page_transfer_ns,
            read_interval, line_transfer_ns, bw_per_channel / 1e9,
            (double)total_bw_gbps / num_stacks);
  }

  // Initialize page lifecycle trace (env: PAGE_TRACE_COUNT=N)
  g_page_trace.init();

  // H3 prefetch: initialize per-partition prefetch queues and load page sets
  if (m_memory_config->m_h3_prefetch_enabled) {
    m_prefetch_queues.resize(m_memory_config->m_n_mem);
    m_pf_next_cycle.assign(m_memory_config->m_n_mem, 0);  // S55 fair drain
    m_subkernel_weight_pages.clear();

    // Load from scaled weight pages JSON (from gen_touch_schedule.py)
    const char *pages_file = m_memory_config->m_weight_pages_file;
    if (pages_file && pages_file[0] != '\0') {
      FILE *f = fopen(pages_file, "r");
      if (!f) {
        fprintf(stderr, "H3_PREFETCH: Cannot open weight pages file: %s\n", pages_file);
      } else {
        // Simple JSON parser: find "pages": [...] arrays per sub-kernel
        fseek(f, 0, SEEK_END);
        long fsize = ftell(f);
        fseek(f, 0, SEEK_SET);
        char *buf = (char *)malloc(fsize + 1);
        fread(buf, 1, fsize, f);
        buf[fsize] = '\0';
        fclose(f);

        // Parse sub-kernel page lists and kernel_ids
        // Look for "kernel_id": N and "pages": ["0xNNN", ...] sections
        std::vector<int> subkernel_kids;
        char *pos = buf;
        // Find each sub-kernel block by looking for "index":
        while ((pos = strstr(pos, "\"index\"")) != NULL) {
          // Extract kernel_id from this block
          char *kid_pos = strstr(pos, "\"kernel_id\"");
          char *pages_pos = strstr(pos, "\"pages\"");
          int kid = -1;
          if (kid_pos && (!pages_pos || kid_pos < pages_pos)) {
            char *colon = strchr(kid_pos, ':');
            if (colon) kid = (int)strtol(colon + 1, NULL, 10);
          }
          subkernel_kids.push_back(kid);

          // Extract pages array
          std::vector<unsigned long long> pages;
          if (pages_pos) {
            pos = strchr(pages_pos, '[');
            if (!pos) break;
            pos++;  // skip '['
            while (*pos && *pos != ']') {
              if (*pos == '"' && *(pos + 1) == '0' && *(pos + 2) == 'x') {
                pos++;  // skip opening quote
                unsigned long long page = strtoull(pos, &pos, 16);
                pages.push_back(page);
                if (*pos == '"') pos++;  // skip closing quote
              } else {
                pos++;
              }
            }
          }
          m_subkernel_weight_pages.push_back(pages);
          fprintf(stdout, "H3_PREFETCH: sub-kernel %zu (kid=%d): %zu weight pages (from %s)\n",
                  m_subkernel_weight_pages.size() - 1, kid, pages.size(), pages_file);
          if (pos) pos++;
        }
        free(buf);

        // Build per-sub-kernel weight ranges for MEM_HBF tagging.
        // Safe to cast: the underlying memory_config is owned non-const by
        // gpgpu_sim_config; gpgpu_sim only holds a const pointer to it.
        if (!subkernel_kids.empty()) {
          const_cast<memory_config *>(m_memory_config)
              ->build_subkernel_weight_ranges(subkernel_kids);
        }
      }
    }

    // Fallback: compute from weight ranges if no pages file
    if (m_subkernel_weight_pages.empty()) {
      for (const auto &r : m_memory_config->m_weight_ranges) {
        std::vector<unsigned long long> pages;
        for (unsigned long long p = r.base >> 12; p < r.end >> 12; p++) {
          pages.push_back(p);
        }
        m_subkernel_weight_pages.push_back(pages);
        fprintf(stdout, "H3_PREFETCH: sub-kernel %zu: %zu weight pages (from ranges)\n",
                m_subkernel_weight_pages.size() - 1, pages.size());
      }
    }

    // Trigger prefetch for sub-kernel 0 at simulation start
    trigger_h3_prefetch(0);
  }

  // Tactile: compute per-sub-kernel active SM counts from touch schedule,
  // set initial HTA_LIMIT, and initialize PDL.
  if (m_memory_config->m_tactile_enabled &&
      m_memory_config->m_tactile_touch_schedule &&
      m_memory_config->m_tactile_touch_schedule[0] != '\0') {
    // Scan touch schedule to count active SMs and pages per SM per sub-kernel
    FILE *f = fopen(m_memory_config->m_tactile_touch_schedule, "r");
    if (f) {
      std::unordered_map<int, std::set<unsigned>> sk_sms;
      // Per-SK per-SM page sets (for PDL expected demand counts)
      std::unordered_map<int, std::unordered_map<unsigned, std::set<unsigned long long>>> sk_sm_pages;
      char line[256];
      while (fgets(line, sizeof(line), f)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        unsigned sid;
        int sk;
        unsigned long long page;
        if (sscanf(line, "%u %d %llx", &sid, &sk, &page) == 3) {
          sk_sms[sk].insert(sid);
          sk_sm_pages[sk][sid].insert(page);
        }
      }
      fclose(f);
      // Find max sub-kernel index
      int max_sk = -1;
      for (auto &kv : sk_sms) {
        if (kv.first > max_sk) max_sk = kv.first;
      }
      m_tactile_active_sms.resize(max_sk + 1, m_shader_config->num_shader());
      for (auto &kv : sk_sms) {
        m_tactile_active_sms[kv.first] = kv.second.size();
        fprintf(stdout, "TACTILE: SK%d has %zu active SMs\n",
                kv.first, kv.second.size());
      }

      // Initialize PDL expected demands and state
      pdl_init(max_sk + 1);
      m_pdl_expected_demands.resize(max_sk + 1);
      for (auto &sk_kv : sk_sm_pages) {
        int sk = sk_kv.first;
        for (auto &sm_kv : sk_kv.second) {
          m_pdl_expected_demands[sk][sm_kv.first] = sm_kv.second.size();
        }
      }
      // Propagate expected demands to each SM's touch engine
      unsigned n_clusters = m_shader_config->n_simt_clusters;
      unsigned cores_per_cluster = m_shader_config->n_simt_cores_per_cluster;
      for (unsigned i = 0; i < n_clusters; i++) {
        for (unsigned j = 0; j < cores_per_cluster; j++) {
          unsigned sm_id = i * cores_per_cluster + j;
          auto *te = m_cluster[i]->get_core(j)->get_touch_engine();
          if (!te) continue;
          for (int sk = 0; sk <= max_sk; sk++) {
            auto it = m_pdl_expected_demands[sk].find(sm_id);
            unsigned count = (it != m_pdl_expected_demands[sk].end()) ? it->second : 0;
            te->set_expected_demands(sk, count);
          }
        }
      }
      // SK0 is always released (touch engines can start immediately)
      m_pdl_released[0] = true;
      // SMs idle in SK0 auto-signal PDL immediately
      for (unsigned sm = 0; sm < m_shader_config->num_shader(); sm++) {
        if (m_pdl_expected_demands[0].find(sm) == m_pdl_expected_demands[0].end() ||
            m_pdl_expected_demands[0][sm] == 0) {
          pdl_signal(sm, 0);
        }
      }
      fprintf(stdout, "TACTILE: PDL initialized for %d sub-kernels\n", max_sk + 1);
    }

    // Set initial HTA_LIMIT for sub-kernel 0
    unsigned active_sms = m_tactile_active_sms.empty()
                              ? m_shader_config->num_shader()
                              : m_tactile_active_sms[0];
    if (active_sms == 0) active_sms = m_shader_config->num_shader();
    unsigned hta_limit = (unsigned)(
        (double)m_memory_config->m_total_hbf_bw_gbps * 1e9 / active_sms
        * tactile_flight_seconds(m_memory_config) / 4096);
    unsigned probe = 0, cushion = 0;
    tactile_pacing_params(m_memory_config, active_sms, &probe, &cushion);
    fprintf(stdout, "TACTILE: init HTA_LIMIT=%u (active_sms=%u for SK0)"
            " pacing=%d probe=%u cushion=%u\n",
            hta_limit, active_sms,
            m_memory_config->m_tactile_pacing_enabled, probe, cushion);
    // S33: limit push (W-aware; unweighted = same scalars as the print above)
    apply_tactile_limits(0, "init");
  }

  // S54: per-CTA staging streams (native kernel launches)
  if (m_memory_config->m_tactile_enabled &&
      m_memory_config->m_tactile_cta_streams &&
      m_memory_config->m_tactile_cta_streams[0] != '\0') {
    tact_load_cta_streams(m_memory_config->m_tactile_cta_streams);
  }

// McPAT initialization function. Called on first launch of GPU
#ifdef GPGPUSIM_POWER_MODEL
  if (m_config.g_power_simulation_enabled) {
    init_mcpat(m_config, m_gpgpusim_wrapper, m_config.gpu_stat_sample_freq,
               gpu_tot_sim_insn, gpu_sim_insn);
  }
#endif

  reinit_clock_domains();
  gpgpu_ctx->func_sim->set_param_gpgpu_num_shaders(m_config.num_shader());
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++)
    m_cluster[i]->reinit();
  m_shader_stats->new_grid();
  // initialize the control-flow, memory access, memory latency logger
  if (m_config.g_visualizer_enabled) {
    create_thread_CFlogger(gpgpu_ctx, m_config.num_shader(),
                           m_shader_config->n_thread_per_shader, 0,
                           m_config.gpgpu_cflog_interval);
  }
  shader_CTA_count_create(m_config.num_shader(), m_config.gpgpu_cflog_interval);
  if (m_config.gpgpu_cflog_interval != 0) {
    insn_warp_occ_create(m_config.num_shader(), m_shader_config->warp_size);
    shader_warp_occ_create(m_config.num_shader(), m_shader_config->warp_size,
                           m_config.gpgpu_cflog_interval);
    shader_mem_acc_create(m_config.num_shader(), m_memory_config->m_n_mem, 4,
                          m_config.gpgpu_cflog_interval);
    shader_mem_lat_create(m_config.num_shader(), m_config.gpgpu_cflog_interval);
    shader_cache_access_create(m_config.num_shader(), 3,
                               m_config.gpgpu_cflog_interval);
    set_spill_interval(m_config.gpgpu_cflog_interval * 40);
  }

  if (g_network_mode) icnt_init();
}

void gpgpu_sim::update_stats() {
  m_memory_stats->memlatstat_lat_pw();
  gpu_tot_sim_cycle += gpu_sim_cycle;
  gpu_tot_sim_insn += gpu_sim_insn;
  gpu_tot_issued_cta += m_total_cta_launched;
  partiton_reqs_in_parallel_total += partiton_reqs_in_parallel;
  partiton_replys_in_parallel_total += partiton_replys_in_parallel;
  partiton_reqs_in_parallel_util_total += partiton_reqs_in_parallel_util;
  gpu_tot_sim_cycle_parition_util += gpu_sim_cycle_parition_util;
  gpu_tot_occupancy += gpu_occupancy;

  gpu_sim_cycle = 0;
  partiton_reqs_in_parallel = 0;
  partiton_replys_in_parallel = 0;
  partiton_reqs_in_parallel_util = 0;
  gpu_sim_cycle_parition_util = 0;
  gpu_sim_insn = 0;
  m_total_cta_launched = 0;
  gpu_completed_cta = 0;
  gpu_occupancy = occupancy_stats();
}

PowerscalingCoefficients *gpgpu_sim::get_scaling_coeffs() {
  return m_gpgpusim_wrapper->get_scaling_coeffs();
}

void gpgpu_sim::print_stats(unsigned long long streamID) {
  gpgpu_ctx->stats->ptx_file_line_stats_write_file();
  gpu_print_stat(streamID);

  if (g_network_mode) {
    printf(
        "----------------------------Interconnect-DETAILS----------------------"
        "----------\n");
    icnt_display_stats();
    icnt_display_overall_stats();
    printf(
        "----------------------------END-of-Interconnect-DETAILS---------------"
        "----------\n");
  }
}

void gpgpu_sim::deadlock_check() {
  if (m_config.gpu_deadlock_detect && gpu_deadlock) {
    fflush(stdout);
    printf(
        "\n\nGPGPU-Sim uArch: ERROR ** deadlock detected: last writeback core "
        "%u @ gpu_sim_cycle %u (+ gpu_tot_sim_cycle %u) (%u cycles ago)\n",
        gpu_sim_insn_last_update_sid, (unsigned)gpu_sim_insn_last_update,
        (unsigned)(gpu_tot_sim_cycle - gpu_sim_cycle),
        (unsigned)(gpu_sim_cycle - gpu_sim_insn_last_update));
    unsigned num_cores = 0;
    for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
      unsigned not_completed = m_cluster[i]->get_not_completed();
      if (not_completed) {
        if (!num_cores) {
          printf(
              "GPGPU-Sim uArch: DEADLOCK  shader cores no longer committing "
              "instructions [core(# threads)]:\n");
          printf("GPGPU-Sim uArch: DEADLOCK  ");
          m_cluster[i]->print_not_completed(stdout);
        } else if (num_cores < 8) {
          m_cluster[i]->print_not_completed(stdout);
        } else if (num_cores >= 8) {
          printf(" + others ... ");
        }
        num_cores += m_shader_config->n_simt_cores_per_cluster;
      }
    }
    printf("\n");
    for (unsigned i = 0; i < m_memory_config->m_n_mem; i++) {
      bool busy = m_memory_partition_unit[i]->busy();
      if (busy)
        printf("GPGPU-Sim uArch DEADLOCK:  memory partition %u busy\n", i);
    }
    if (icnt_busy()) {
      printf("GPGPU-Sim uArch DEADLOCK:  iterconnect contains traffic\n");
      icnt_display_state(stdout);
    }
    // Tactile deadlock diagnostic: dump HTA state for every SM
    if (m_memory_config->m_tactile_enabled) {
      printf("\n=== TACTILE DEADLOCK DUMP ===\n");
      unsigned n_clusters = m_shader_config->n_simt_clusters;
      unsigned cores_per = m_shader_config->n_simt_cores_per_cluster;
      for (unsigned i = 0; i < n_clusters; i++) {
        for (unsigned j = 0; j < cores_per; j++) {
          auto *te = m_cluster[i]->get_core(j)->get_touch_engine();
          if (!te) continue;
          unsigned sid = i * cores_per + j;
          auto &hta = te->get_hta();
          unsigned nif = 0, npres = 0;
          for (auto &e : hta) {
            if (e.second.state == touch_engine_t::IN_FLIGHT) nif++;
            else if (e.second.state == touch_engine_t::PRESENT) npres++;
          }
          printf("SM%u: hta=%zu IF=%u P=%u sched=%zu/%zu stalls=%llu touches=%llu pn=%llu consumed=%llu nack_rt=%llu nack_replay=%llu stall_buf=%zu(%zu pages) replay_q=%zu\n",
                 sid, hta.size(), nif, npres,
                 te->get_schedule_ptr(), te->get_schedule_size(),
                 te->get_stalls(), te->get_touches_issued(),
                 te->get_present_notifications(), te->get_pages_consumed(),
                 te->get_nack_retouches(), te->get_nack_replays(),
                 te->get_stall_buffer_size(), te->get_stall_buffer_pages(),
                 te->get_replay_queue_size());
          // Print stall buffer entries if non-empty
          if (te->get_stall_buffer_pages() > 0) {
            te->dump_stall_buffer();
          }
          // Print first 10 HTA entries for SMs with IF entries or stuck PRESENT pages
          if (nif > 0 || (npres > 0 && te->get_stall_buffer_pages() > 0)) {
            unsigned cnt = 0;
            for (auto &e : hta) {
              if (cnt++ >= 10) { printf("  ...\n"); break; }
              printf("  HTA[0x%llx] = %s\n", e.first,
                     e.second.state == touch_engine_t::IN_FLIGHT ? "IF" : "P");
            }
          }
        }
      }
      // Dump page liveness stats per SM
      printf("\n=== PAGE LIVENESS ===\n");
      for (unsigned i = 0; i < n_clusters; i++) {
        for (unsigned j = 0; j < cores_per; j++) {
          auto *te = m_cluster[i]->get_core(j)->get_touch_engine();
          if (te) te->dump_page_liveness();
        }
      }

      // Dump AMAT stats per SM
      printf("\n=== DEMAND AMAT (HBF loads) ===\n");
      for (unsigned i = 0; i < n_clusters; i++) {
        for (unsigned j = 0; j < cores_per; j++) {
          auto *te = m_cluster[i]->get_core(j)->get_touch_engine();
          if (te) te->dump_amat_stats();
        }
      }

      extern unsigned long long g_pn_created, g_pn_dram_l2, g_pn_l2_icnt,
          g_pn_icnt_push, g_pn_icnt_pop, g_pn_delivered;
      printf("PN_TRACE: created=%llu dram_l2=%llu l2_icnt=%llu icnt_push=%llu "
             "icnt_pop=%llu delivered=%llu\n",
             g_pn_created, g_pn_dram_l2, g_pn_l2_icnt, g_pn_icnt_push,
             g_pn_icnt_pop, g_pn_delivered);
      printf("=== END TACTILE DUMP ===\n");
      // Print LHB stats at deadlock
      for (size_t s = 0; s < m_stack_lhb.size(); s++) {
        if (m_stack_lhb[s]) m_stack_lhb[s]->dump_stats(stdout);
      }
    }

    printf(
        "\nRe-run the simulator in gdb and use debug routines in .gdbinit to "
        "debug this\n");
    fflush(stdout);
    abort();
  }
}

/// printing the names and uids of a set of executed kernels (usually there is
/// only one)
std::string gpgpu_sim::executed_kernel_info_string() {
  std::stringstream statout;

  statout << "kernel_name = ";
  for (unsigned int k = 0; k < m_executed_kernel_names.size(); k++) {
    statout << m_executed_kernel_names[k] << " ";
  }
  statout << std::endl;
  statout << "kernel_launch_uid = ";
  for (unsigned int k = 0; k < m_executed_kernel_uids.size(); k++) {
    statout << m_executed_kernel_uids[k] << " ";
  }
  statout << std::endl;

  return statout.str();
}

std::string gpgpu_sim::executed_kernel_name() {
  std::stringstream statout;
  if (m_executed_kernel_names.size() == 1)
    statout << m_executed_kernel_names[0];
  else {
    for (unsigned int k = 0; k < m_executed_kernel_names.size(); k++) {
      statout << m_executed_kernel_names[k] << " ";
    }
  }
  return statout.str();
}
void gpgpu_sim::set_cache_config(std::string kernel_name,
                                 FuncCache cacheConfig) {
  m_special_cache_config[kernel_name] = cacheConfig;
}

FuncCache gpgpu_sim::get_cache_config(std::string kernel_name) {
  for (std::map<std::string, FuncCache>::iterator iter =
           m_special_cache_config.begin();
       iter != m_special_cache_config.end(); iter++) {
    std::string kernel = iter->first;
    if (kernel_name.compare(kernel) == 0) {
      return iter->second;
    }
  }
  return (FuncCache)0;
}

bool gpgpu_sim::has_special_cache_config(std::string kernel_name) {
  for (std::map<std::string, FuncCache>::iterator iter =
           m_special_cache_config.begin();
       iter != m_special_cache_config.end(); iter++) {
    std::string kernel = iter->first;
    if (kernel_name.compare(kernel) == 0) {
      return true;
    }
  }
  return false;
}

void gpgpu_sim::set_cache_config(std::string kernel_name) {
  if (has_special_cache_config(kernel_name)) {
    change_cache_config(get_cache_config(kernel_name));
  } else {
    change_cache_config(FuncCachePreferNone);
  }
}

void gpgpu_sim::change_cache_config(FuncCache cache_config) {
  if (cache_config != m_shader_config->m_L1D_config.get_cache_status()) {
    printf("FLUSH L1 Cache at configuration change between kernels\n");
    for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
      m_cluster[i]->cache_invalidate();
    }
  }

  switch (cache_config) {
    case FuncCachePreferNone:
      m_shader_config->m_L1D_config.init(
          m_shader_config->m_L1D_config.m_config_string, FuncCachePreferNone);
      m_shader_config->gpgpu_shmem_size =
          m_shader_config->gpgpu_shmem_sizeDefault;
      break;
    case FuncCachePreferL1:
      if ((m_shader_config->m_L1D_config.m_config_stringPrefL1 == NULL) ||
          (m_shader_config->gpgpu_shmem_sizePrefL1 == (unsigned)-1)) {
        printf("WARNING: missing Preferred L1 configuration\n");
        m_shader_config->m_L1D_config.init(
            m_shader_config->m_L1D_config.m_config_string, FuncCachePreferNone);
        m_shader_config->gpgpu_shmem_size =
            m_shader_config->gpgpu_shmem_sizeDefault;

      } else {
        m_shader_config->m_L1D_config.init(
            m_shader_config->m_L1D_config.m_config_stringPrefL1,
            FuncCachePreferL1);
        m_shader_config->gpgpu_shmem_size =
            m_shader_config->gpgpu_shmem_sizePrefL1;
      }
      break;
    case FuncCachePreferShared:
      if ((m_shader_config->m_L1D_config.m_config_stringPrefShared == NULL) ||
          (m_shader_config->gpgpu_shmem_sizePrefShared == (unsigned)-1)) {
        printf("WARNING: missing Preferred L1 configuration\n");
        m_shader_config->m_L1D_config.init(
            m_shader_config->m_L1D_config.m_config_string, FuncCachePreferNone);
        m_shader_config->gpgpu_shmem_size =
            m_shader_config->gpgpu_shmem_sizeDefault;
      } else {
        m_shader_config->m_L1D_config.init(
            m_shader_config->m_L1D_config.m_config_stringPrefShared,
            FuncCachePreferShared);
        m_shader_config->gpgpu_shmem_size =
            m_shader_config->gpgpu_shmem_sizePrefShared;
      }
      break;
    default:
      break;
  }
}

void gpgpu_sim::clear_executed_kernel_info() {
  m_executed_kernel_names.clear();
  m_executed_kernel_uids.clear();
}

void gpgpu_sim::gpu_print_stat(unsigned long long streamID) {
  FILE *statfout = stdout;

  std::string kernel_info_str = executed_kernel_info_string();
  fprintf(statfout, "%s", kernel_info_str.c_str());

  printf("kernel_stream_id = %llu\n", streamID);

  printf("gpu_sim_cycle = %lld\n", gpu_sim_cycle);
  printf("gpu_sim_insn = %lld\n", gpu_sim_insn);
  printf("gpu_ipc = %12.4f\n", (float)gpu_sim_insn / gpu_sim_cycle);
  printf("gpu_tot_sim_cycle = %lld\n", gpu_tot_sim_cycle + gpu_sim_cycle);
  printf("gpu_tot_sim_insn = %lld\n", gpu_tot_sim_insn + gpu_sim_insn);
  printf("gpu_tot_ipc = %12.4f\n", (float)(gpu_tot_sim_insn + gpu_sim_insn) /
                                       (gpu_tot_sim_cycle + gpu_sim_cycle));
  printf("gpu_tot_issued_cta = %lld\n",
         gpu_tot_issued_cta + m_total_cta_launched);
  printf("gpu_occupancy = %.4f%% \n", gpu_occupancy.get_occ_fraction() * 100);
  printf("gpu_tot_occupancy = %.4f%% \n",
         (gpu_occupancy + gpu_tot_occupancy).get_occ_fraction() * 100);

  // HBF: dump per-SM page access liveness early (before dram stats that may crash)
  if (m_memory_config->m_hbf_enabled || m_memory_config->m_hbf_ideal) {
    unsigned n_clusters = m_shader_config->n_simt_clusters;
    unsigned cores_per = m_shader_config->n_simt_cores_per_cluster;
    printf("\n=== PAGE ACCESS LIVENESS (per-SM, demand loads) ===\n");
    for (unsigned i = 0; i < n_clusters; i++) {
      for (unsigned j = 0; j < cores_per; j++) {
        m_cluster[i]->get_core(j)->dump_page_access_stats();
      }
    }
    if (m_memory_config->m_tactile_enabled) {
      printf("\n=== TACTILE PACING SUMMARY ===\n");
      for (unsigned i = 0; i < n_clusters; i++) {
        for (unsigned j = 0; j < cores_per; j++) {
          auto *te = m_cluster[i]->get_core(j)->get_touch_engine();
          if (!te) continue;
          printf("PACING SM%u: touches=%llu hta_stalls=%llu window_stalls=%llu "
                 "brake_stalls=%llu U=%u S2=%u F=%u probe=%u cushion=%u "
                 "nack_buf_hwm=%zu access_stall_cy=%llu nack_stall_cy=%llu\n",
                 i * cores_per + j, te->get_touches_issued(), te->get_stalls(),
                 te->get_window_stalls(), te->get_brake_stalls(),
                 te->get_zero_fill_outstanding(), te->get_landed_unaccessed(),
                 te->get_first_fills(), te->get_probe_pages(),
                 te->get_cushion_cap(), te->get_nack_buffer_hwm(),
                 te->get_access_stall_cycles(), te->get_nack_stall_cycles());
        }
      }
      // S33b: separate line so the PACING format (parsed downstream) is
      // untouched
      if (m_memory_config->m_tactile_pour_budget) {
        for (unsigned i = 0; i < n_clusters; i++) {
          for (unsigned j = 0; j < cores_per; j++) {
            auto *te = m_cluster[i]->get_core(j)->get_touch_engine();
            if (te)
              printf("POUR SM%u: pour_stall_cy=%llu\n", i * cores_per + j,
                     te->get_pour_stalls());
          }
        }
        printf("POUR TOTAL: denied=%llu\n", m_tact_pour_denied);
      }
      // S39-T: SSHR-wait telemetry (scheduler-gate wait spans). NEW lines
      // only; PACING/POUR formats untouched. avg = closed spans / waited
      // warp-instructions; ns = core cycles / 1.41.
      {
        unsigned long long t_cy = 0, t_ld = 0, t_sp = 0, t_mx = 0, t_rp = 0;
        for (unsigned i = 0; i < n_clusters; i++) {
          for (unsigned j = 0; j < cores_per; j++) {
            auto *te = m_cluster[i]->get_core(j)->get_touch_engine();
            if (!te) continue;
            unsigned long long cy = te->get_sshr_wait_warp_cycles();
            unsigned long long ld = te->get_sshr_waited_loads();
            unsigned long long sp = te->get_sshr_wait_total();
            double avg = ld ? (double)sp / ld : 0.0;
            printf("SSHR SM%u: wait_warp_cy=%llu waited_loads=%llu span_cy=%llu "
                   "max_cy=%llu avg_cy=%.1f avg_ns=%.1f ldst_replay=%llu\n",
                   i * cores_per + j, cy, ld, sp, te->get_sshr_wait_max(), avg,
                   avg / 1.41, te->get_sshr_ldst_replays());
            t_cy += cy; t_ld += ld; t_sp += sp; t_rp += te->get_sshr_ldst_replays();
            if (te->get_sshr_wait_max() > t_mx) t_mx = te->get_sshr_wait_max();
          }
        }
        double avg = t_ld ? (double)t_sp / t_ld : 0.0;
        printf("SSHR TOTAL: wait_warp_cy=%llu waited_loads=%llu span_cy=%llu "
               "max_cy=%llu avg_cy=%.1f avg_ns=%.1f ldst_replay=%llu\n",
               t_cy, t_ld, t_sp, t_mx, avg, avg / 1.41, t_rp);
      }
      printf("\n=== TACTILE PAGE LIVENESS (touch engine) ===\n");
      for (unsigned i = 0; i < n_clusters; i++) {
        for (unsigned j = 0; j < cores_per; j++) {
          auto *te = m_cluster[i]->get_core(j)->get_touch_engine();
          if (te) te->dump_page_liveness();
        }
      }
      printf("\n=== DEMAND AMAT (HBF loads) ===\n");
      for (unsigned i = 0; i < n_clusters; i++) {
        for (unsigned j = 0; j < cores_per; j++) {
          auto *te = m_cluster[i]->get_core(j)->get_touch_engine();
          if (te) te->dump_amat_stats();
          if (te && m_memory_config->m_tactile_stream_reads)
            te->dump_stream_read_stats();  // S55
        }
      }
    }
    // LHB residence time stats
    printf("\n=== LHB RESIDENCE TIME ===\n");
    for (auto *lhb : m_stack_lhb) {
      if (lhb) {
        lhb->dump_stats(stdout);
        lhb->dump_residence_stats(stdout);
        lhb->dump_channel_stats(stdout);
      }
    }
    if (m_memory_config->m_wpx_window) wpx_dump_stats(stdout);  // S55
    fflush(stdout);

    // Close page lifecycle trace
    g_page_trace.close();
  }

  fprintf(statfout, "max_total_param_size = %llu\n",
          gpgpu_ctx->device_runtime->g_max_total_param_size);

  // performance counter for stalls due to congestion.
  printf("gpu_stall_dramfull = %d\n", gpu_stall_dramfull);
  printf("gpu_stall_icnt2sh    = %d\n", gpu_stall_icnt2sh);

  // printf("partiton_reqs_in_parallel = %lld\n", partiton_reqs_in_parallel);
  // printf("partiton_reqs_in_parallel_total    = %lld\n",
  // partiton_reqs_in_parallel_total );
  printf("partiton_level_parallism = %12.4f\n",
         (float)partiton_reqs_in_parallel / gpu_sim_cycle);
  printf("partiton_level_parallism_total  = %12.4f\n",
         (float)(partiton_reqs_in_parallel + partiton_reqs_in_parallel_total) /
             (gpu_tot_sim_cycle + gpu_sim_cycle));
  // printf("partiton_reqs_in_parallel_util = %lld\n",
  // partiton_reqs_in_parallel_util);
  // printf("partiton_reqs_in_parallel_util_total    = %lld\n",
  // partiton_reqs_in_parallel_util_total ); printf("gpu_sim_cycle_parition_util
  // = %lld\n", gpu_sim_cycle_parition_util);
  // printf("gpu_tot_sim_cycle_parition_util    = %lld\n",
  // gpu_tot_sim_cycle_parition_util );
  printf("partiton_level_parallism_util = %12.4f\n",
         (float)partiton_reqs_in_parallel_util / gpu_sim_cycle_parition_util);
  printf("partiton_level_parallism_util_total  = %12.4f\n",
         (float)(partiton_reqs_in_parallel_util +
                 partiton_reqs_in_parallel_util_total) /
             (gpu_sim_cycle_parition_util + gpu_tot_sim_cycle_parition_util));
  // printf("partiton_replys_in_parallel = %lld\n",
  // partiton_replys_in_parallel); printf("partiton_replys_in_parallel_total =
  // %lld\n", partiton_replys_in_parallel_total );
  printf("L2_BW  = %12.4f GB/Sec\n",
         ((float)(partiton_replys_in_parallel * 32) /
          (gpu_sim_cycle * m_config.core_period)) /
             1000000000);
  printf("L2_BW_total  = %12.4f GB/Sec\n",
         ((float)((partiton_replys_in_parallel +
                   partiton_replys_in_parallel_total) *
                  32) /
          ((gpu_tot_sim_cycle + gpu_sim_cycle) * m_config.core_period)) /
             1000000000);

  time_t curr_time;
  time(&curr_time);
  unsigned long long elapsed_time =
      MAX(curr_time - gpgpu_ctx->the_gpgpusim->g_simulation_starttime, 1);
  printf("gpu_total_sim_rate=%u\n",
         (unsigned)((gpu_tot_sim_insn + gpu_sim_insn) / elapsed_time));

  // shader_print_l1_miss_stat( stdout );
  shader_print_cache_stats(stdout);

  cache_stats core_cache_stats;
  core_cache_stats.clear();
  for (unsigned i = 0; i < m_config.num_cluster(); i++) {
    m_cluster[i]->get_cache_stats(core_cache_stats);
  }
  printf("\nTotal_core_cache_stats:\n");
  core_cache_stats.print_stats(stdout, streamID,
                               "Total_core_cache_stats_breakdown");
  printf("\nTotal_core_cache_fail_stats:\n");
  core_cache_stats.print_fail_stats(stdout, streamID,
                                    "Total_core_cache_fail_stats_breakdown");
  shader_print_scheduler_stat(stdout, false);

  m_shader_stats->print(stdout);
#ifdef GPGPUSIM_POWER_MODEL
  if (m_config.g_power_simulation_enabled) {
    if (m_config.g_power_simulation_mode > 0) {
      // if(!m_config.g_aggregate_power_stats)
      mcpat_reset_perf_count(m_gpgpusim_wrapper);
      calculate_hw_mcpat(m_config, getShaderCoreConfig(), m_gpgpusim_wrapper,
                         m_power_stats, m_config.gpu_stat_sample_freq,
                         gpu_tot_sim_cycle, gpu_sim_cycle, gpu_tot_sim_insn,
                         gpu_sim_insn, m_config.g_power_simulation_mode,
                         m_config.g_dvfs_enabled, m_config.g_hw_perf_file_name,
                         m_config.g_hw_perf_bench_name, executed_kernel_name(),
                         m_config.accelwattch_hybrid_configuration,
                         m_config.g_aggregate_power_stats);
    }
    m_gpgpusim_wrapper->print_power_kernel_stats(
        gpu_sim_cycle, gpu_tot_sim_cycle, gpu_tot_sim_insn + gpu_sim_insn,
        kernel_info_str, true);
    // if(!m_config.g_aggregate_power_stats)
    mcpat_reset_perf_count(m_gpgpusim_wrapper);
  }
#endif

  // performance counter that are not local to one shader
  m_memory_stats->memlatstat_print(m_memory_config->m_n_mem,
                                   m_memory_config->nbk);
  for (unsigned i = 0; i < m_memory_config->m_n_mem; i++)
    m_memory_partition_unit[i]->print(stdout);

  // L2 cache stats
  if (!m_memory_config->m_L2_config.disabled()) {
    cache_stats l2_stats;
    struct cache_sub_stats l2_css;
    struct cache_sub_stats total_l2_css;
    l2_stats.clear();
    l2_css.clear();
    total_l2_css.clear();

    printf("\n========= L2 cache stats =========\n");
    for (unsigned i = 0; i < m_memory_config->m_n_mem_sub_partition; i++) {
      m_memory_sub_partition[i]->accumulate_L2cache_stats(l2_stats);
      m_memory_sub_partition[i]->get_L2cache_sub_stats(l2_css);

      fprintf(stdout,
              "L2_cache_bank[%d]: Access = %llu, Miss = %llu, Miss_rate = "
              "%.3lf, Pending_hits = %llu, Reservation_fails = %llu\n",
              i, l2_css.accesses, l2_css.misses,
              (double)l2_css.misses / (double)l2_css.accesses,
              l2_css.pending_hits, l2_css.res_fails);

      total_l2_css += l2_css;
    }
    if (!m_memory_config->m_L2_config.disabled() &&
        m_memory_config->m_L2_config.get_num_lines()) {
      // L2c_print_cache_stat();
      printf("L2_total_cache_accesses = %llu\n", total_l2_css.accesses);
      printf("L2_total_cache_misses = %llu\n", total_l2_css.misses);
      if (total_l2_css.accesses > 0)
        printf("L2_total_cache_miss_rate = %.4lf\n",
               (double)total_l2_css.misses / (double)total_l2_css.accesses);
      printf("L2_total_cache_pending_hits = %llu\n", total_l2_css.pending_hits);
      printf("L2_total_cache_reservation_fails = %llu\n",
             total_l2_css.res_fails);
      printf("L2_total_cache_breakdown:\n");
      l2_stats.print_stats(stdout, streamID, "L2_cache_stats_breakdown");
      printf("L2_total_cache_reservation_fail_breakdown:\n");
      l2_stats.print_fail_stats(stdout, streamID,
                                "L2_cache_stats_fail_breakdown");
      total_l2_css.print_port_stats(stdout, "L2_cache");
    }
  }

  if (m_config.gpgpu_cflog_interval != 0) {
    spill_log_to_file(stdout, 1, gpu_sim_cycle);
    insn_warp_occ_print(stdout);
  }
  if (gpgpu_ctx->func_sim->gpgpu_ptx_instruction_classification) {
    StatDisp(gpgpu_ctx->func_sim->g_inst_classification_stat
                 [gpgpu_ctx->func_sim->g_ptx_kernel_count]);
    StatDisp(gpgpu_ctx->func_sim->g_inst_op_classification_stat
                 [gpgpu_ctx->func_sim->g_ptx_kernel_count]);
  }

#ifdef GPGPUSIM_POWER_MODEL
  if (m_config.g_power_simulation_enabled) {
    m_gpgpusim_wrapper->detect_print_steady_state(
        1, gpu_tot_sim_insn + gpu_sim_insn);
  }
#endif

  // Interconnect power stat print
  long total_simt_to_mem = 0;
  long total_mem_to_simt = 0;
  long temp_stm = 0;
  long temp_mts = 0;
  for (unsigned i = 0; i < m_config.num_cluster(); i++) {
    m_cluster[i]->get_icnt_stats(temp_stm, temp_mts);
    total_simt_to_mem += temp_stm;
    total_mem_to_simt += temp_mts;
  }
  printf("\nicnt_total_pkts_mem_to_simt=%ld\n", total_mem_to_simt);
  printf("icnt_total_pkts_simt_to_mem=%ld\n", total_simt_to_mem);

  time_vector_print();
  fflush(stdout);

  clear_executed_kernel_info();
}

// performance counter that are not local to one shader
unsigned gpgpu_sim::threads_per_core() const {
  return m_shader_config->n_thread_per_shader;
}

void shader_core_ctx::mem_instruction_stats(const warp_inst_t &inst) {
  unsigned active_count = inst.active_count();
  // this breaks some encapsulation: the is_[space] functions, if you change
  // those, change this.
  switch (inst.space.get_type()) {
    case undefined_space:
    case reg_space:
      break;
    case shared_space:
      m_stats->gpgpu_n_shmem_insn += active_count;
      break;
    case sstarr_space:
      m_stats->gpgpu_n_sstarr_insn += active_count;
      break;
    case const_space:
      m_stats->gpgpu_n_const_insn += active_count;
      break;
    case param_space_kernel:
    case param_space_local:
      m_stats->gpgpu_n_param_insn += active_count;
      break;
    case tex_space:
      m_stats->gpgpu_n_tex_insn += active_count;
      break;
    case global_space:
    case local_space:
      if (inst.is_store())
        m_stats->gpgpu_n_store_insn += active_count;
      else
        m_stats->gpgpu_n_load_insn += active_count;
      break;
    default:
      abort();
  }
}
bool shader_core_ctx::can_issue_1block(kernel_info_t &kernel) {
  // Jin: concurrent kernels on one SM
  if (m_config->gpgpu_concurrent_kernel_sm) {
    if (m_config->max_cta(kernel) < 1) return false;

    return occupy_shader_resource_1block(kernel, false);
  } else {
    return (get_n_active_cta() < m_config->max_cta(kernel));
  }
}

int shader_core_ctx::find_available_hwtid(unsigned int cta_size, bool occupy) {
  unsigned int step;
  for (step = 0; step < m_config->n_thread_per_shader; step += cta_size) {
    unsigned int hw_tid;
    for (hw_tid = step; hw_tid < step + cta_size; hw_tid++) {
      if (m_occupied_hwtid.test(hw_tid)) break;
    }
    if (hw_tid == step + cta_size)  // consecutive non-active
      break;
  }
  if (step >= m_config->n_thread_per_shader)  // didn't find
    return -1;
  else {
    if (occupy) {
      for (unsigned hw_tid = step; hw_tid < step + cta_size; hw_tid++)
        m_occupied_hwtid.set(hw_tid);
    }
    return step;
  }
}

bool shader_core_ctx::occupy_shader_resource_1block(kernel_info_t &k,
                                                    bool occupy) {
  unsigned threads_per_cta = k.threads_per_cta();
  const class function_info *kernel = k.entry();
  unsigned int padded_cta_size = threads_per_cta;
  unsigned int warp_size = m_config->warp_size;
  if (padded_cta_size % warp_size)
    padded_cta_size = ((padded_cta_size / warp_size) + 1) * (warp_size);

  if (m_occupied_n_threads + padded_cta_size > m_config->n_thread_per_shader)
    return false;

  if (find_available_hwtid(padded_cta_size, false) == -1) return false;

  const struct gpgpu_ptx_sim_info *kernel_info = ptx_sim_kernel_info(kernel);

  if (m_occupied_shmem + kernel_info->smem > m_config->gpgpu_shmem_size)
    return false;

  unsigned int used_regs = padded_cta_size * ((kernel_info->regs + 3) & ~3);
  if (m_occupied_regs + used_regs > m_config->gpgpu_shader_registers)
    return false;

  if (m_occupied_ctas + 1 > m_config->max_cta_per_core) return false;

  if (occupy) {
    m_occupied_n_threads += padded_cta_size;
    m_occupied_shmem += kernel_info->smem;
    m_occupied_regs += (padded_cta_size * ((kernel_info->regs + 3) & ~3));
    m_occupied_ctas++;

    SHADER_DPRINTF(LIVENESS,
                   "GPGPU-Sim uArch: Occupied %u threads, %u shared mem, %u "
                   "registers, %u ctas, on shader %d\n",
                   m_occupied_n_threads, m_occupied_shmem, m_occupied_regs,
                   m_occupied_ctas, m_sid);
  }

  return true;
}

void shader_core_ctx::release_shader_resource_1block(unsigned hw_ctaid,
                                                     kernel_info_t &k) {
  if (m_config->gpgpu_concurrent_kernel_sm) {
    unsigned threads_per_cta = k.threads_per_cta();
    const class function_info *kernel = k.entry();
    unsigned int padded_cta_size = threads_per_cta;
    unsigned int warp_size = m_config->warp_size;
    if (padded_cta_size % warp_size)
      padded_cta_size = ((padded_cta_size / warp_size) + 1) * (warp_size);

    assert(m_occupied_n_threads >= padded_cta_size);
    m_occupied_n_threads -= padded_cta_size;

    int start_thread = m_occupied_cta_to_hwtid[hw_ctaid];

    for (unsigned hwtid = start_thread; hwtid < start_thread + padded_cta_size;
         hwtid++)
      m_occupied_hwtid.reset(hwtid);
    m_occupied_cta_to_hwtid.erase(hw_ctaid);

    const struct gpgpu_ptx_sim_info *kernel_info = ptx_sim_kernel_info(kernel);

    assert(m_occupied_shmem >= (unsigned int)kernel_info->smem);
    m_occupied_shmem -= kernel_info->smem;

    unsigned int used_regs = padded_cta_size * ((kernel_info->regs + 3) & ~3);
    assert(m_occupied_regs >= used_regs);
    m_occupied_regs -= used_regs;

    assert(m_occupied_ctas >= 1);
    m_occupied_ctas--;
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////

/**
 * Launches a cooperative thread array (CTA).
 *
 * @param kernel
 *    object that tells us which kernel to ask for a CTA from
 */

unsigned exec_shader_core_ctx::sim_init_thread(
    kernel_info_t &kernel, ptx_thread_info **thread_info, int sid, unsigned tid,
    unsigned threads_left, unsigned num_threads, core_t *core,
    unsigned hw_cta_id, unsigned hw_warp_id, gpgpu_t *gpu) {
  return ptx_sim_init_thread(kernel, thread_info, sid, tid, threads_left,
                             num_threads, core, hw_cta_id, hw_warp_id, gpu);
}

void shader_core_ctx::issue_block2core(kernel_info_t &kernel) {
  if (!m_config->gpgpu_concurrent_kernel_sm)
    set_max_cta(kernel);
  else
    assert(occupy_shader_resource_1block(kernel, true));

  kernel.inc_running();

  // find a free CTA context
  unsigned free_cta_hw_id = (unsigned)-1;

  unsigned max_cta_per_core;
  if (!m_config->gpgpu_concurrent_kernel_sm)
    max_cta_per_core = kernel_max_cta_per_shader;
  else
    max_cta_per_core = m_config->max_cta_per_core;
  for (unsigned i = 0; i < max_cta_per_core; i++) {
    if (m_cta_status[i] == 0) {
      free_cta_hw_id = i;
      break;
    }
  }
  assert(free_cta_hw_id != (unsigned)-1);

  // determine hardware threads and warps that will be used for this CTA
  int cta_size = kernel.threads_per_cta();

  // hw warp id = hw thread id mod warp size, so we need to find a range
  // of hardware thread ids corresponding to an integral number of hardware
  // thread ids
  int padded_cta_size = cta_size;
  if (cta_size % m_config->warp_size)
    padded_cta_size =
        ((cta_size / m_config->warp_size) + 1) * (m_config->warp_size);

  unsigned int start_thread, end_thread;

  if (!m_config->gpgpu_concurrent_kernel_sm) {
    start_thread = free_cta_hw_id * padded_cta_size;
    end_thread = start_thread + cta_size;
  } else {
    start_thread = find_available_hwtid(padded_cta_size, true);
    assert((int)start_thread != -1);
    end_thread = start_thread + cta_size;
    assert(m_occupied_cta_to_hwtid.find(free_cta_hw_id) ==
           m_occupied_cta_to_hwtid.end());
    m_occupied_cta_to_hwtid[free_cta_hw_id] = start_thread;
  }

  // reset the microarchitecture state of the selected hardware thread and warp
  // contexts
  reinit(start_thread, end_thread, false);

  // initalize scalar threads and determine which hardware warps they are
  // allocated to bind functional simulation state of threads to hardware
  // resources (simulation)
  warp_set_t warps;
  unsigned nthreads_in_block = 0;
  function_info *kernel_func_info = kernel.entry();
  symbol_table *symtab = kernel_func_info->get_symtab();
  unsigned ctaid = kernel.get_next_cta_id_single();
  printf("CTA_MAP: kernel_uid=%u logical_cta=%u SM=%u\n",
         kernel.get_uid(), ctaid, get_sid());
  checkpoint *g_checkpoint = new checkpoint();
  for (unsigned i = start_thread; i < end_thread; i++) {
    m_threadState[i].m_cta_id = free_cta_hw_id;
    unsigned warp_id = i / m_config->warp_size;
    nthreads_in_block += sim_init_thread(
        kernel, &m_thread[i], m_sid, i, cta_size - (i - start_thread),
        m_config->n_thread_per_shader, this, free_cta_hw_id, warp_id,
        m_cluster->get_gpu());
    m_threadState[i].m_active = true;
    // load thread local memory and register file
    if (m_gpu->resume_option == 1 && kernel.get_uid() == m_gpu->resume_kernel &&
        ctaid >= m_gpu->resume_CTA && ctaid < m_gpu->checkpoint_CTA_t) {
      char fname[2048];
      snprintf(fname, 2048, "checkpoint_files/thread_%d_%d_reg.txt",
               i % cta_size, ctaid);
      m_thread[i]->resume_reg_thread(fname, symtab);
      char f1name[2048];
      snprintf(f1name, 2048, "checkpoint_files/local_mem_thread_%d_%d_reg.txt",
               i % cta_size, ctaid);
      g_checkpoint->load_global_mem(m_thread[i]->m_local_mem, f1name);
    }
    //
    warps.set(warp_id);
  }
  assert(nthreads_in_block > 0 &&
         nthreads_in_block <=
             m_config->n_thread_per_shader);  // should be at least one, but
                                              // less than max
  m_cta_status[free_cta_hw_id] = nthreads_in_block;

  if (m_gpu->resume_option == 1 && kernel.get_uid() == m_gpu->resume_kernel &&
      ctaid >= m_gpu->resume_CTA && ctaid < m_gpu->checkpoint_CTA_t) {
    char f1name[2048];
    snprintf(f1name, 2048, "checkpoint_files/shared_mem_%d.txt", ctaid);

    g_checkpoint->load_global_mem(m_thread[start_thread]->m_shared_mem, f1name);
  }
  // now that we know which warps are used in this CTA, we can allocate
  // resources for use in CTA-wide barrier operations
  m_barriers.allocate_barrier(free_cta_hw_id, warps);

  // initialize the SIMT stacks and fetch hardware
  init_warps(free_cta_hw_id, start_thread, end_thread, ctaid, cta_size, kernel);
  m_n_active_cta++;
  // S54: attach this CTA's staging stream to the SM's touch engine
  if (m_touch_engine && m_touch_engine->cta_mode()) {
    unsigned kseq = m_gpu->tact_kernel_seq(kernel.get_uid());
    m_touch_engine->cta_launch(free_cta_hw_id, kseq, ctaid,
                               m_gpu->tact_cta_stream(kseq, ctaid),
                               m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
  }

  shader_CTA_count_log(m_sid, 1);
  SHADER_DPRINTF(LIVENESS,
                 "GPGPU-Sim uArch: cta:%2u, start_tid:%4u, end_tid:%4u, "
                 "initialized @(%lld,%lld), kernel_uid:%u, kernel_name:%s\n",
                 free_cta_hw_id, start_thread, end_thread, m_gpu->gpu_sim_cycle,
                 m_gpu->gpu_tot_sim_cycle, kernel.get_uid(),
                 kernel.get_name().c_str());
}

///////////////////////////////////////////////////////////////////////////////////////////

void dram_t::dram_log(int task) {
  if (task == SAMPLELOG) {
    StatAddSample(mrqq_Dist, que_length());
  } else if (task == DUMPLOG) {
    printf("Queue Length DRAM[%d] ", id);
    StatDisp(mrqq_Dist);
  }
}

// Find next clock domain and increment its time
int gpgpu_sim::next_clock_domain(void) {
  double smallest = min3(core_time, icnt_time, dram_time);
  int mask = 0x00;
  if (l2_time <= smallest) {
    smallest = l2_time;
    mask |= L2;
    l2_time += m_config.l2_period;
  }
  if (icnt_time <= smallest) {
    mask |= ICNT;
    icnt_time += m_config.icnt_period;
  }
  if (dram_time <= smallest) {
    mask |= DRAM;
    dram_time += m_config.dram_period;
  }
  if (core_time <= smallest) {
    mask |= CORE;
    core_time += m_config.core_period;
  }
  return mask;
}

void gpgpu_sim::issue_block2core() {
  unsigned last_issued = m_last_cluster_issue;
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
    unsigned idx = (i + last_issued + 1) % m_shader_config->n_simt_clusters;
    unsigned num = m_cluster[idx]->issue_block2core();
    if (num) {
      m_last_cluster_issue = idx;
      m_total_cta_launched += num;
    }
  }
}

unsigned long long g_single_step =
    0;  // set this in gdb to single step the pipeline

void gpgpu_sim::cycle() {
  int clock_mask = next_clock_domain();

  if (clock_mask & CORE) {
    // shader core loading (pop from ICNT into core) follows CORE clock
    for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++)
      m_cluster[i]->icnt_cycle();
  }
  unsigned partiton_replys_in_parallel_per_cycle = 0;
  if (clock_mask & ICNT) {
    // pop from memory controller to interconnect
    for (unsigned i = 0; i < m_memory_config->m_n_mem_sub_partition; i++) {
      mem_fetch *mf = m_memory_sub_partition[i]->top();
      if (mf) {
        unsigned response_size =
            mf->get_is_write() ? mf->get_ctrl_size() : mf->size();
        if (::icnt_has_buffer(m_shader_config->mem2device(i), response_size)) {
          // if (!mf->get_is_write())
          mf->set_return_timestamp(gpu_sim_cycle + gpu_tot_sim_cycle);
          mf->set_status(IN_ICNT_TO_SHADER, gpu_sim_cycle + gpu_tot_sim_cycle);
          if (mf->get_type() == PRESENT_NOTIFY) {
            extern unsigned long long g_pn_icnt_push; g_pn_icnt_push++;
          }
          if (mf->get_type() == READ_REQUEST || mf->get_type() == WRITE_REQUEST) {
            fprintf(stderr, "ICNT_PUSH_BADTYPE: uid=%u subpart=%u dst_tpc=%u sid=%u type=%d acc=%d addr=0x%llx cycle=%llu\n",
                    mf->get_request_uid(), i, mf->get_tpc(), mf->get_sid(),
                    mf->get_type(), mf->get_access_type(),
                    (unsigned long long)mf->get_addr(),
                    gpu_sim_cycle + gpu_tot_sim_cycle);
          }
          ::icnt_push(m_shader_config->mem2device(i), mf->get_tpc(), mf,
                      response_size);
          m_memory_sub_partition[i]->pop();
          partiton_replys_in_parallel_per_cycle++;
        } else {
          gpu_stall_icnt2sh++;
        }
      } else {
        m_memory_sub_partition[i]->pop();
      }
    }
  }
  partiton_replys_in_parallel += partiton_replys_in_parallel_per_cycle;

  if (clock_mask & DRAM) {
    for (unsigned i = 0; i < m_memory_config->m_n_mem; i++) {
      if (m_memory_config->simple_dram_model)
        m_memory_partition_unit[i]->simple_dram_model_cycle();
      else
        m_memory_partition_unit[i]
            ->dram_cycle();  // Issue the dram command (scheduler + delay model)
      // Update performance counters for DRAM
      if (m_config.g_power_simulation_enabled) {
        m_memory_partition_unit[i]->set_dram_power_stats(
            m_power_stats->pwr_mem_stat->n_cmd[CURRENT_STAT_IDX][i],
            m_power_stats->pwr_mem_stat->n_activity[CURRENT_STAT_IDX][i],
            m_power_stats->pwr_mem_stat->n_nop[CURRENT_STAT_IDX][i],
            m_power_stats->pwr_mem_stat->n_act[CURRENT_STAT_IDX][i],
            m_power_stats->pwr_mem_stat->n_pre[CURRENT_STAT_IDX][i],
            m_power_stats->pwr_mem_stat->n_rd[CURRENT_STAT_IDX][i],
            m_power_stats->pwr_mem_stat->n_wr[CURRENT_STAT_IDX][i],
            m_power_stats->pwr_mem_stat->n_wr_WB[CURRENT_STAT_IDX][i],
            m_power_stats->pwr_mem_stat->n_req[CURRENT_STAT_IDX][i]);
      }
    }
  }

  // L2 operations follow L2 clock domain
  unsigned partiton_reqs_in_parallel_per_cycle = 0;
  if (clock_mask & L2) {
    m_power_stats->pwr_mem_stat->l2_cache_stats[CURRENT_STAT_IDX].clear();
    for (unsigned i = 0; i < m_memory_config->m_n_mem_sub_partition; i++) {
      // move memory request from interconnect into memory partition (if not
      // backed up) Note:This needs to be called in DRAM clock domain if there
      // is no L2 cache in the system In the worst case, we may need to push
      // SECTOR_CHUNCK_SIZE requests, so ensure you have enough buffer for them
      if (m_memory_sub_partition[i]->full(SECTOR_CHUNCK_SIZE)) {
        gpu_stall_dramfull++;
      } else {
        mem_fetch *mf = (mem_fetch *)icnt_pop(m_shader_config->mem2device(i));
        m_memory_sub_partition[i]->push(mf, gpu_sim_cycle + gpu_tot_sim_cycle);
        if (mf) partiton_reqs_in_parallel_per_cycle++;
      }
      m_memory_sub_partition[i]->cache_cycle(gpu_sim_cycle + gpu_tot_sim_cycle);
      if (m_config.g_power_simulation_enabled) {
        m_memory_sub_partition[i]->accumulate_L2cache_stats(
            m_power_stats->pwr_mem_stat->l2_cache_stats[CURRENT_STAT_IDX]);
      }
    }
  }
  partiton_reqs_in_parallel += partiton_reqs_in_parallel_per_cycle;
  if (partiton_reqs_in_parallel_per_cycle > 0) {
    partiton_reqs_in_parallel_util += partiton_reqs_in_parallel_per_cycle;
    gpu_sim_cycle_parition_util++;
  }

  if (clock_mask & ICNT) {
    icnt_transfer();
  }

  if (clock_mask & CORE) {
    // L1 cache + shader core pipeline stages
    m_power_stats->pwr_mem_stat->core_cache_stats[CURRENT_STAT_IDX].clear();
    for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
      if (m_cluster[i]->get_not_completed() || get_more_cta_left()) {
        m_cluster[i]->core_cycle();
        *active_sms += m_cluster[i]->get_n_active_sms();
      }
      // Update core icnt/cache stats for AccelWattch
      if (m_config.g_power_simulation_enabled) {
        m_cluster[i]->get_icnt_stats(
            m_power_stats->pwr_mem_stat->n_simt_to_mem[CURRENT_STAT_IDX][i],
            m_power_stats->pwr_mem_stat->n_mem_to_simt[CURRENT_STAT_IDX][i]);
        m_cluster[i]->get_cache_stats(
            m_power_stats->pwr_mem_stat->core_cache_stats[CURRENT_STAT_IDX]);
      }
      m_cluster[i]->get_current_occupancy(
          gpu_occupancy.aggregate_warp_slot_filled,
          gpu_occupancy.aggregate_theoretical_warp_slots);
    }
    if (m_memory_config->m_wpx_window) wpx_cycle();  // S55 WPX producers
    float temp = 0;
    for (unsigned i = 0; i < m_shader_config->num_shader(); i++) {
      temp += m_shader_stats->m_pipeline_duty_cycle[i];
    }
    temp = temp / m_shader_config->num_shader();
    *average_pipeline_duty_cycle = ((*average_pipeline_duty_cycle) + temp);
    // cout<<"Average pipeline duty cycle:
    // "<<*average_pipeline_duty_cycle<<endl;

    if (g_single_step &&
        ((gpu_sim_cycle + gpu_tot_sim_cycle) >= g_single_step)) {
      raise(SIGTRAP);  // Debug breakpoint
    }
    gpu_sim_cycle++;

    if (g_interactive_debugger_enabled) gpgpu_debug();

      // McPAT main cycle (interface with McPAT)
#ifdef GPGPUSIM_POWER_MODEL
    if (m_config.g_power_simulation_enabled) {
      if (m_config.g_power_simulation_mode == 0) {
        mcpat_cycle(m_config, getShaderCoreConfig(), m_gpgpusim_wrapper,
                    m_power_stats, m_config.gpu_stat_sample_freq,
                    gpu_tot_sim_cycle, gpu_sim_cycle, gpu_tot_sim_insn,
                    gpu_sim_insn, m_config.g_dvfs_enabled);
      }
    }
#endif

    // SM activity diagnostic: print per-SM summary every 10K cycles
    if (gpu_sim_cycle > 0 && (gpu_sim_cycle % 10000) == 0) {
      unsigned total_active_sms = 0;
      unsigned total_active_ctas = 0;
      unsigned total_not_completed = 0;
      unsigned long long total_insn = 0;
      for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
        for (unsigned j = 0; j < m_shader_config->n_simt_cores_per_cluster;
             j++) {
          unsigned sid = m_shader_config->cid_to_sid(j, i);
          unsigned nc = m_cluster[i]->get_core(j)->get_not_completed();
          unsigned ac = m_cluster[i]->get_core(j)->get_n_active_cta();
          if (nc > 0 || ac > 0) {
            total_active_sms++;
            total_active_ctas += ac;
            total_not_completed += nc;
          }
          total_insn += m_shader_stats->m_num_sim_insn[sid];
        }
      }
      fprintf(stderr,
              "SM_ACTIVITY cycle=%llu active_sms=%u active_ctas=%u "
              "not_completed=%u insn_retired=%llu\n",
              gpu_sim_cycle, total_active_sms, total_active_ctas,
              total_not_completed, total_insn);
    }

    issue_block2core();
    decrement_kernel_latency();

    // Depending on configuration, invalidate the caches once all of threads are
    // completed.
    int all_threads_complete = 1;
    if (m_config.gpgpu_flush_l1_cache) {
      for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
        if (m_cluster[i]->get_not_completed() == 0)
          m_cluster[i]->cache_invalidate();
        else
          all_threads_complete = 0;
      }
    }

    if (m_config.gpgpu_flush_l2_cache) {
      if (!m_config.gpgpu_flush_l1_cache) {
        for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
          if (m_cluster[i]->get_not_completed() != 0) {
            all_threads_complete = 0;
            break;
          }
        }
      }

      if (all_threads_complete && !m_memory_config->m_L2_config.disabled()) {
        printf("Flushed L2 caches...\n");
        if (m_memory_config->m_L2_config.get_num_lines()) {
          int dlc = 0;
          for (unsigned i = 0; i < m_memory_config->m_n_mem; i++) {
            dlc = m_memory_sub_partition[i]->flushL2();
            assert(dlc == 0);  // TODO: need to model actual writes to DRAM here
            printf("Dirty lines flushed from L2 %d is %d\n", i, dlc);
          }
        }
      }
    }

    if (!(gpu_sim_cycle % m_config.gpu_stat_sample_freq)) {
      time_t days, hrs, minutes, sec;
      time_t curr_time;
      time(&curr_time);
      unsigned long long elapsed_time =
          MAX(curr_time - gpgpu_ctx->the_gpgpusim->g_simulation_starttime, 1);
      if ((elapsed_time - last_liveness_message_time) >=
              m_config.liveness_message_freq &&
          DTRACE(LIVENESS)) {
        days = elapsed_time / (3600 * 24);
        hrs = elapsed_time / 3600 - 24 * days;
        minutes = elapsed_time / 60 - 60 * (hrs + 24 * days);
        sec = elapsed_time - 60 * (minutes + 60 * (hrs + 24 * days));

        unsigned long long active = 0, total = 0;
        for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
          m_cluster[i]->get_current_occupancy(active, total);
        }
        DPRINTFG(LIVENESS,
                 "uArch: inst.: %lld (ipc=%4.1f, occ=%0.4f%% [%llu / %llu]) "
                 "sim_rate=%u (inst/sec) elapsed = %u:%u:%02u:%02u / %s",
                 gpu_tot_sim_insn + gpu_sim_insn,
                 (double)gpu_sim_insn / (double)gpu_sim_cycle,
                 float(active) / float(total) * 100, active, total,
                 (unsigned)((gpu_tot_sim_insn + gpu_sim_insn) / elapsed_time),
                 (unsigned)days, (unsigned)hrs, (unsigned)minutes,
                 (unsigned)sec, ctime(&curr_time));
        fflush(stdout);
        last_liveness_message_time = elapsed_time;
      }
      visualizer_printstat();
      m_memory_stats->memlatstat_lat_pw();
      if (m_config.gpgpu_runtime_stat &&
          (m_config.gpu_runtime_stat_flag != 0)) {
        if (m_config.gpu_runtime_stat_flag & GPU_RSTAT_BW_STAT) {
          for (unsigned i = 0; i < m_memory_config->m_n_mem; i++)
            m_memory_partition_unit[i]->print_stat(stdout);
          printf("maxmrqlatency = %d \n", m_memory_stats->max_mrq_latency);
          printf("maxmflatency = %d \n", m_memory_stats->max_mf_latency);
        }
        if (m_config.gpu_runtime_stat_flag & GPU_RSTAT_SHD_INFO)
          shader_print_runtime_stat(stdout);
        if (m_config.gpu_runtime_stat_flag & GPU_RSTAT_L1MISS)
          shader_print_l1_miss_stat(stdout);
        if (m_config.gpu_runtime_stat_flag & GPU_RSTAT_SCHED)
          shader_print_scheduler_stat(stdout, false);
      }
    }

    if (!(gpu_sim_cycle % 50000)) {
      // deadlock detection
      if (m_config.gpu_deadlock_detect && gpu_sim_insn == last_gpu_sim_insn) {
        gpu_deadlock = true;
      } else {
        last_gpu_sim_insn = gpu_sim_insn;
      }
    }
    try_snap_shot(gpu_sim_cycle);
    spill_log_to_file(stdout, 0, gpu_sim_cycle);

#if (CUDART_VERSION >= 5000)
    // launch device kernel
    gpgpu_ctx->device_runtime->launch_one_device_kernel();
#endif
  }
}

void sst_gpgpu_sim::cycle() {
  SST_cycle();
  return;
}

void shader_core_ctx::dump_warp_state(FILE *fout) const {
  fprintf(fout, "\n");
  fprintf(fout, "per warp functional simulation status:\n");
  for (unsigned w = 0; w < m_config->max_warps_per_shader; w++)
    m_warp[w]->print(fout);
}

void gpgpu_sim::perf_memcpy_to_gpu(size_t dst_start_addr, size_t count) {
  if (m_memory_config->m_perf_sim_memcpy) {
    // if(!m_config.trace_driven_mode)    //in trace-driven mode, CUDA runtime
    // can start nre data structure at any position 	assert (dst_start_addr %
    // 32
    //== 0);

    for (unsigned counter = 0; counter < count; counter += 32) {
      const unsigned wr_addr = dst_start_addr + counter;
      addrdec_t raw_addr;
      mem_access_sector_mask_t mask;
      mask.set(wr_addr % 128 / 32);
      m_memory_config->m_address_mapping.addrdec_tlx(wr_addr, &raw_addr);
      const unsigned partition_id =
          raw_addr.sub_partition /
          m_memory_config->m_n_sub_partition_per_memory_channel;
      m_memory_partition_unit[partition_id]->handle_memcpy_to_gpu(
          wr_addr, raw_addr.sub_partition, mask);
    }
  }
}

void gpgpu_sim::dump_pipeline(int mask, int s, int m) const {
  /*
     You may want to use this function while running GPGPU-Sim in gdb.
     One way to do that is add the following to your .gdbinit file:

        define dp
           call g_the_gpu.dump_pipeline_impl((0x40|0x4|0x1),$arg0,0)
        end

     Then, typing "dp 3" will show the contents of the pipeline for shader
     core 3.
  */

  printf("Dumping pipeline state...\n");
  if (!mask) mask = 0xFFFFFFFF;
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
    if (s != -1) {
      i = s;
    }
    if (mask & 1)
      m_cluster[m_shader_config->sid_to_cluster(i)]->display_pipeline(
          i, stdout, 1, mask & 0x2E);
    if (s != -1) {
      break;
    }
  }
  if (mask & 0x10000) {
    for (unsigned i = 0; i < m_memory_config->m_n_mem; i++) {
      if (m != -1) {
        i = m;
      }
      printf("DRAM / memory controller %u:\n", i);
      if (mask & 0x100000) m_memory_partition_unit[i]->print_stat(stdout);
      if (mask & 0x1000000) m_memory_partition_unit[i]->visualize();
      if (mask & 0x10000000) m_memory_partition_unit[i]->print(stdout);
      if (m != -1) {
        break;
      }
    }
  }
  fflush(stdout);
}

const shader_core_config *gpgpu_sim::getShaderCoreConfig() {
  return m_shader_config;
}

const memory_config *gpgpu_sim::getMemoryConfig() { return m_memory_config; }

simt_core_cluster *gpgpu_sim::getSIMTCluster() { return *m_cluster; }

void sst_gpgpu_sim::SST_gpgpusim_numcores_equal_check(unsigned sst_numcores) {
  if (m_shader_config->n_simt_clusters != sst_numcores) {
    assert(
        "\nSST core is not equal the GPGPU-sim cores. Open gpgpu-sim.config "
        "file and ensure n_simt_clusters"
        "is the same as SST gpu cores.\n" &&
        0);
  } else {
    printf("\nSST GPU core is equal the GPGPU-sim cores = %d\n", sst_numcores);
  }
}

void sst_gpgpu_sim::SST_cycle() {
  // shader core loading (pop from ICNT into core) follows CORE clock
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++)
    static_cast<sst_simt_core_cluster *>(m_cluster[i])->icnt_cycle_SST();

  // L1 cache + shader core pipeline stages
  m_power_stats->pwr_mem_stat->core_cache_stats[CURRENT_STAT_IDX].clear();
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
    if (m_cluster[i]->get_not_completed() || get_more_cta_left()) {
      m_cluster[i]->core_cycle();
      *active_sms += m_cluster[i]->get_n_active_sms();
    }
    // Update core icnt/cache stats for GPUWattch
    m_cluster[i]->get_icnt_stats(
        m_power_stats->pwr_mem_stat->n_simt_to_mem[CURRENT_STAT_IDX][i],
        m_power_stats->pwr_mem_stat->n_mem_to_simt[CURRENT_STAT_IDX][i]);
    m_cluster[i]->get_cache_stats(
        m_power_stats->pwr_mem_stat->core_cache_stats[CURRENT_STAT_IDX]);
  }
  float temp = 0;
  for (unsigned i = 0; i < m_shader_config->num_shader(); i++) {
    temp += m_shader_stats->m_pipeline_duty_cycle[i];
  }
  temp = temp / m_shader_config->num_shader();
  *average_pipeline_duty_cycle = ((*average_pipeline_duty_cycle) + temp);
  // cout<<"Average pipeline duty cycle: "<<*average_pipeline_duty_cycle<<endl;

  if (g_single_step && ((gpu_sim_cycle + gpu_tot_sim_cycle) >= g_single_step)) {
    asm("int $03");
  }
  gpu_sim_cycle++;
  if (g_interactive_debugger_enabled) gpgpu_debug();

    // McPAT main cycle (interface with McPAT)
#ifdef GPGPUSIM_POWER_MODEL
  if (m_config.g_power_simulation_enabled) {
    mcpat_cycle(m_config, getShaderCoreConfig(), m_gpgpusim_wrapper,
                m_power_stats, m_config.gpu_stat_sample_freq, gpu_tot_sim_cycle,
                gpu_sim_cycle, gpu_tot_sim_insn, gpu_sim_insn,
                m_config.g_dvfs_enabled);
  }
#endif

  issue_block2core();

  if (!(gpu_sim_cycle % m_config.gpu_stat_sample_freq)) {
    time_t days, hrs, minutes, sec;
    time_t curr_time;
    time(&curr_time);
    unsigned long long elapsed_time =
        MAX(curr_time - gpgpu_ctx->the_gpgpusim->g_simulation_starttime, 1);
    if ((elapsed_time - last_liveness_message_time) >=
        m_config.liveness_message_freq) {
      days = elapsed_time / (3600 * 24);
      hrs = elapsed_time / 3600 - 24 * days;
      minutes = elapsed_time / 60 - 60 * (hrs + 24 * days);
      sec = elapsed_time - 60 * (minutes + 60 * (hrs + 24 * days));

      last_liveness_message_time = elapsed_time;
    }
    visualizer_printstat();
    m_memory_stats->memlatstat_lat_pw();
    if (m_config.gpgpu_runtime_stat && (m_config.gpu_runtime_stat_flag != 0)) {
      if (m_config.gpu_runtime_stat_flag & GPU_RSTAT_BW_STAT) {
        for (unsigned i = 0; i < m_memory_config->m_n_mem; i++)
          m_memory_partition_unit[i]->print_stat(stdout);
        printf("maxmrqlatency = %d \n", m_memory_stats->max_mrq_latency);
        printf("maxmflatency = %d \n", m_memory_stats->max_mf_latency);
      }
      if (m_config.gpu_runtime_stat_flag & GPU_RSTAT_SHD_INFO)
        shader_print_runtime_stat(stdout);
      if (m_config.gpu_runtime_stat_flag & GPU_RSTAT_L1MISS)
        shader_print_l1_miss_stat(stdout);
      if (m_config.gpu_runtime_stat_flag & GPU_RSTAT_SCHED)
        shader_print_scheduler_stat(stdout, false);
    }
  }

  if (!(gpu_sim_cycle % 20000)) {
    // deadlock detection
    if (m_config.gpu_deadlock_detect && gpu_sim_insn == last_gpu_sim_insn) {
      gpu_deadlock = true;
    } else {
      last_gpu_sim_insn = gpu_sim_insn;
    }
  }
  try_snap_shot(gpu_sim_cycle);
  spill_log_to_file(stdout, 0, gpu_sim_cycle);

#if (CUDART_VERSION >= 5000)
  // launch device kernel
  gpgpu_ctx->device_runtime->launch_one_device_kernel();
#endif
}
