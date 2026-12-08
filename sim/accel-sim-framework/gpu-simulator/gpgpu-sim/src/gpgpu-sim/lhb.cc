// LHB (Local High-bandwidth Buffer) implementation.
// Supports fully-associative (assoc=0) and set-associative (assoc>0) modes.

#include "lhb.h"
#include <cassert>
#include <limits>

// Global page lifecycle trace instance
page_trace_t g_page_trace;

lhb_t::lhb_t(unsigned capacity_pages, lhb_policy_t policy, unsigned stack_id,
              unsigned assoc)
    : m_capacity(capacity_pages),
      m_assoc(assoc),
      m_num_sets(1),
      m_policy(policy),
      m_stack_id(stack_id),
      m_total_entries(0),
      m_num_accessed(0),
      m_inflight_prefetches(0),
      m_hits(0),
      m_misses(0),
      m_evictions(0),
      m_evictions_unaccessed(0),
      m_installs(0),
      m_prefetch_gated(0) {
  // Default: 1 channel (overridden by set_num_channels)
  m_next_read_cycle.assign(1, 0);
  m_next_install_cycle.assign(1, 0);
  if (m_assoc > 0) {
    m_num_sets = m_capacity / m_assoc;
    if (m_num_sets == 0) m_num_sets = 1;
    m_sa_sets.resize(m_num_sets);
  }
  fprintf(stdout,
          "LHB: Stack %u initialized: capacity=%u pages (%u KB), "
          "policy=%s, assoc=%u, sets=%u\n",
          stack_id, capacity_pages, capacity_pages * 4,
          policy == LHB_LRU ? "LRU" : "FIFO",
          m_assoc == 0 ? capacity_pages : m_assoc, m_num_sets);
}

// ========== Lookup ==========

bool lhb_t::lookup(unsigned long long page_addr) const {
  if (m_assoc == 0) {
    return m_fa_entries.count(page_addr) > 0;
  }
  return m_sa_index.count(page_addr) > 0;
}

// ========== Install ==========

bool lhb_t::install(unsigned long long page_addr, unsigned long long cycle) {
  bool evicted = false;

  if (m_assoc == 0) {
    // --- Fully-associative ---
    auto it = m_fa_entries.find(page_addr);
    if (it != m_fa_entries.end()) {
      it->second.install_cycle = cycle;
      it->second.last_access_cycle = cycle;
      return false;
    }

    if (m_fa_entries.size() >= m_capacity) {
      unsigned long long victim;
      if (m_policy == LHB_FIFO) {
        assert(!m_fa_fifo_order.empty());
        victim = m_fa_fifo_order.front();
        m_fa_fifo_order.pop_front();
      } else {
        victim = find_lru_victim_fa();
      }
      // Residence time tracking
      auto &ve = m_fa_entries[victim];
      unsigned long long residence = cycle - ve.install_cycle;
      unsigned bucket = (unsigned)(residence / 1000);
      m_residence_hist[bucket]++;
      if (ve.accessed) m_residence_hist_accessed[bucket]++;
      else m_residence_hist_unaccessed[bucket]++;
      m_residence_total += residence;
      if (residence > m_residence_max) m_residence_max = residence;
      if (residence < m_residence_min) m_residence_min = residence;
      // Page trace: log eviction for traced pages
      g_page_trace.log(cycle, "LHB_EVICT", victim, m_stack_id,
                        "residence=%llu accessed=%d install_cy=%llu",
                        residence, (int)ve.accessed, ve.install_cycle);
      if (ve.accessed) m_num_accessed--;
      else m_evictions_unaccessed++;
      note_entry_removed(ve);
      forget_share(victim);
      m_fa_entries.erase(victim);
      m_evictions++;
      m_total_entries--;
      evicted = true;
    }

    entry_t e;
    e.page_addr = page_addr;
    e.install_cycle = cycle;
    e.last_access_cycle = cycle;
    e.accessed = false;
    // Credit wire-served sectors + preserved partial counts
    seed_entry(e, page_addr);
    m_fa_entries[page_addr] = e;
    m_total_entries++;

    if (m_policy == LHB_FIFO) {
      m_fa_fifo_order.push_back(page_addr);
    }
  } else {
    // --- Set-associative ---
    auto idx_it = m_sa_index.find(page_addr);
    if (idx_it != m_sa_index.end()) {
      idx_it->second->install_cycle = cycle;
      idx_it->second->last_access_cycle = cycle;
      // Move to back (MRU) for LRU
      if (m_policy == LHB_LRU) {
        unsigned set_idx = get_set_idx(page_addr);
        auto &set = m_sa_sets[set_idx];
        entry_t e = *idx_it->second;
        set.entries.erase(idx_it->second);
        set.entries.push_back(e);
        m_sa_index[page_addr] = std::prev(set.entries.end());
      }
      return false;
    }

    unsigned set_idx = get_set_idx(page_addr);
    auto &set = m_sa_sets[set_idx];

    if (set.entries.size() >= m_assoc) {
      // Evict: front = LRU (least recently used) or FIFO (oldest)
      auto victim_it = set.entries.begin();
      // Residence time tracking
      unsigned long long residence = cycle - victim_it->install_cycle;
      unsigned bucket = (unsigned)(residence / 1000);
      m_residence_hist[bucket]++;
      if (victim_it->accessed) m_residence_hist_accessed[bucket]++;
      else m_residence_hist_unaccessed[bucket]++;
      m_residence_total += residence;
      if (residence > m_residence_max) m_residence_max = residence;
      if (residence < m_residence_min) m_residence_min = residence;
      g_page_trace.log(cycle, "LHB_EVICT", victim_it->page_addr, m_stack_id,
                        "residence=%llu accessed=%d install_cy=%llu",
                        residence, (int)victim_it->accessed, victim_it->install_cycle);
      if (victim_it->accessed) m_num_accessed--;
      else m_evictions_unaccessed++;
      note_entry_removed(*victim_it);
      m_sa_index.erase(victim_it->page_addr);
      set.entries.erase(victim_it);
      m_evictions++;
      m_total_entries--;
      evicted = true;
    }

    entry_t e;
    e.page_addr = page_addr;
    e.install_cycle = cycle;
    e.last_access_cycle = cycle;
    e.accessed = false;
    seed_entry(e, page_addr);
    set.entries.push_back(e);
    m_sa_index[page_addr] = std::prev(set.entries.end());
    m_total_entries++;
  }

  m_ever_installed.insert(page_addr);
  m_installs++;
  g_page_trace.log(cycle, "LHB_INSTALL", page_addr, m_stack_id,
                    "occ=%u/%u evicted=%d", m_total_entries, m_capacity, (int)evicted);
  return evicted;
}

// ========== Install bookkeeping helper (S30) ==========
// Credit sectors served from the wire while inflight, plus sector counts
// preserved across a preemption (both ride the request tag in hardware),
// and maintain the accessed/dead counters.

void lhb_t::seed_entry(entry_t &e, unsigned long long page_addr) {
  auto dt = m_inflight_demand_touched.find(page_addr);
  if (dt != m_inflight_demand_touched.end()) {
    if (!e.accessed) {
      e.accessed = true;
      m_num_accessed++;
    }
    e.lines_seen += dt->second;
    m_inflight_demand_touched.erase(dt);
  }
  auto ep = m_evicted_partial.find(page_addr);
  if (ep != m_evicted_partial.end()) {
    if (ep->second > 0 && !e.accessed) {
      e.accessed = true;
      m_num_accessed++;
    }
    e.lines_seen += ep->second;
    m_evicted_partial.erase(ep);
  }
  if (e.lines_seen >= m_dead_lines) m_num_dead++;
}

// ========== Live-aware install (S30) ==========
// Evict only accessed (dead) pages; return false (defer) when the buffer is
// full of live pages. Victim = oldest accessed page in FIFO install order,
// i.e. the head of a dead-page queue in hardware.

bool lhb_t::install_live_aware(unsigned long long page_addr,
                                unsigned long long cycle, unsigned mode,
                                bool is_retry) {
  if (m_assoc != 0) {  // SA mode not supported — baseline behavior
    install(page_addr, cycle);
    return true;
  }

  auto it = m_fa_entries.find(page_addr);
  if (it != m_fa_entries.end()) {
    it->second.install_cycle = cycle;
    it->second.last_access_cycle = cycle;
    return true;
  }

  if (m_fa_entries.size() < m_capacity) {
    install(page_addr, cycle);  // not full — normal path, no eviction
    return true;
  }

  // Full: pick a victim.
  // Mode 1: dead = accessed (first touch), no reservation machinery.
  // Modes 2/3: dead = fully consumed. Mode 3 additionally BANKS deaths for
  // outstanding retries (fresh arrivals only claim deaths in excess of the
  // retry count) and lets a returning retry PREEMPT the youngest unaccessed
  // live resident when no death is available (wound-wait; livelock-free).
  auto fi = m_fa_fifo_order.end();
  bool preempted = false;
  if (mode == 1) {
    for (fi = m_fa_fifo_order.begin(); fi != m_fa_fifo_order.end(); ++fi) {
      auto ve = m_fa_entries.find(*fi);
      if (ve != m_fa_entries.end() && ve->second.accessed) break;
    }
  } else {
    // Bank deaths for true retries only, and only in pure-drop mode 3 (in
    // mode 4 the channel heads must be free to take deaths — a banked death
    // for a retry queued behind a waiting head elsewhere would sit unusable
    // until the valve). Staged pages already get first crack each cycle
    // (counting them double-reserves -> preemption ping-pong, measured).
    unsigned reserved = (mode == 3 && !is_retry)
                            ? (unsigned)m_retry_outstanding.size()
                            : 0;
    if (m_num_dead > reserved) {
      // S54-S3: with shared priority, skip dead shared pages unless no dead
      // unshared page exists (then take the oldest dead shared one).
      auto first_shared = m_fa_fifo_order.end();
      for (fi = m_fa_fifo_order.begin(); fi != m_fa_fifo_order.end(); ++fi) {
        auto ve = m_fa_entries.find(*fi);
        if (ve != m_fa_entries.end() && ve->second.lines_seen >= m_dead_lines) {
          if (!m_shared_priority || !is_shared(*fi)) break;
          if (first_shared == m_fa_fifo_order.end()) first_shared = fi;
        }
      }
      if (fi == m_fa_fifo_order.end()) fi = first_shared;
    } else if (mode >= 3 && is_retry &&
               m_retry_outstanding.count(page_addr) > 0) {
      // Preemption is reserved for true retries (pages that already lost a
      // flight); staged pages sit safely in their RX slot and just wait.
      // Preempt: youngest unaccessed live resident (scan FIFO from the back)
      for (auto ri = m_fa_fifo_order.rbegin(); ri != m_fa_fifo_order.rend();
           ++ri) {
        auto ve = m_fa_entries.find(*ri);
        if (ve != m_fa_entries.end() && !ve->second.accessed) {
          fi = std::prev(ri.base());  // convert to forward iterator
          preempted = true;
          break;
        }
      }
    }
  }
  if (fi == m_fa_fifo_order.end()) {
    m_live_evict_deferrals++;
    return false;  // no victim — defer (mode 2) or self-drop (mode 3)
  }

  unsigned long long victim = *fi;
  auto &ve = m_fa_entries[victim];
  if (preempted) {
    // Victim re-flies as a retry: keep its served-sector count on the tag,
    // mark it inflight so future demands coalesce (no NACK possible).
    m_evicted_partial[victim] = ve.lines_seen;
    if (ve.accessed && m_num_accessed > 0) m_num_accessed--;
    note_entry_removed(ve);
    m_fa_fifo_order.erase(fi);
    m_fa_entries.erase(victim);
    m_total_entries--;
    m_preempts++;
    unsigned long long retry = cycle + m_retry_latency;
    m_inflight_pages[victim] = retry;
    if (m_pending_install_set.count(victim) == 0) {
      unsigned vch = channel_of(victim);
      m_pending_install_queues[vch].push_back({victim, retry});
      m_pending_install_set.insert(victim);
    }
    m_retry_outstanding.insert(victim);
    g_page_trace.log(cycle, "LHB_PREEMPT_YOUNG", victim, m_stack_id,
                      "for=0x%llx retry=%llu", page_addr, retry);
  } else {
    unsigned long long residence = cycle - ve.install_cycle;
    unsigned bucket = (unsigned)(residence / 1000);
    m_residence_hist[bucket]++;
    m_residence_hist_accessed[bucket]++;  // victim is dead by construction
    m_residence_total += residence;
    if (residence > m_residence_max) m_residence_max = residence;
    if (residence < m_residence_min) m_residence_min = residence;
    g_page_trace.log(cycle, "LHB_EVICT_LIVEAWARE", victim, m_stack_id,
                      "residence=%llu install_cy=%llu", residence,
                      ve.install_cycle);
    if (m_shared_priority) {
      if (is_shared(victim)) m_evict_dead_shared++;
      else m_evict_dead_unshared++;
      forget_share(victim);
    }
    if (ve.accessed && m_num_accessed > 0) m_num_accessed--;
    note_entry_removed(ve);
    m_fa_fifo_order.erase(fi);
    m_fa_entries.erase(victim);
    m_evictions++;
    m_total_entries--;
  }

  entry_t e;
  e.page_addr = page_addr;
  e.install_cycle = cycle;
  e.last_access_cycle = cycle;
  e.accessed = false;
  seed_entry(e, page_addr);
  m_fa_entries[page_addr] = e;
  m_fa_fifo_order.push_back(page_addr);
  m_total_entries++;
  m_ever_installed.insert(page_addr);
  m_installs++;
  g_page_trace.log(cycle, "LHB_INSTALL", page_addr, m_stack_id,
                    "occ=%u/%u live_aware=1", m_total_entries, m_capacity);
  return true;
}

// ========== Touch (LRU update) ==========

void lhb_t::touch_access(unsigned long long page_addr,
                          unsigned long long cycle) {
  if (m_assoc == 0) {
    auto it = m_fa_entries.find(page_addr);
    if (it != m_fa_entries.end()) {
      it->second.last_access_cycle = cycle;
      it->second.lines_seen++;  // 32B sector served (mode-2/3 dead test)
      if (it->second.lines_seen == m_dead_lines) m_num_dead++;
      bool first_access = !it->second.accessed;
      if (first_access) {
        it->second.accessed = true;
        m_num_accessed++;
      }
      m_hits++;
      if (first_access)
        g_page_trace.log(cycle, "LHB_FIRST_ACCESS", page_addr, m_stack_id,
                          "since_install=%llu", cycle - it->second.install_cycle);
    } else {
      m_misses++;
      g_page_trace.log(cycle, "LHB_MISS", page_addr, m_stack_id, "demand_read");
    }
  } else {
    auto idx_it = m_sa_index.find(page_addr);
    if (idx_it != m_sa_index.end()) {
      idx_it->second->last_access_cycle = cycle;
      if (!idx_it->second->accessed) {
        idx_it->second->accessed = true;
        m_num_accessed++;
      }
      // Move to back (MRU) for LRU
      if (m_policy == LHB_LRU) {
        unsigned set_idx = get_set_idx(page_addr);
        auto &set = m_sa_sets[set_idx];
        entry_t e = *idx_it->second;
        set.entries.erase(idx_it->second);
        set.entries.push_back(e);
        m_sa_index[page_addr] = std::prev(set.entries.end());
      }
      m_hits++;
    } else {
      m_misses++;
    }
  }
}

// ========== Invalidate ==========

void lhb_t::invalidate(unsigned long long page_addr) {
  forget_share(page_addr);
  if (m_assoc == 0) {
    auto it = m_fa_entries.find(page_addr);
    if (it == m_fa_entries.end()) return;
    if (it->second.accessed) m_num_accessed--;
    note_entry_removed(it->second);
    m_fa_entries.erase(it);
    m_total_entries--;
    if (m_policy == LHB_FIFO) {
      for (auto fi = m_fa_fifo_order.begin(); fi != m_fa_fifo_order.end(); ++fi) {
        if (*fi == page_addr) {
          m_fa_fifo_order.erase(fi);
          break;
        }
      }
    }
  } else {
    auto idx_it = m_sa_index.find(page_addr);
    if (idx_it == m_sa_index.end()) return;
    if (idx_it->second->accessed) m_num_accessed--;
    unsigned set_idx = get_set_idx(page_addr);
    m_sa_sets[set_idx].entries.erase(idx_it->second);
    m_sa_index.erase(idx_it);
    m_total_entries--;
  }
}

// ========== Flush ==========

void lhb_t::flush() {
  m_fa_entries.clear();
  m_fa_fifo_order.clear();
  for (auto &set : m_sa_sets) set.entries.clear();
  m_sa_index.clear();
  m_total_entries = 0;
  m_num_accessed = 0;
  m_inflight_prefetches = 0;
  m_ever_installed.clear();
  m_inflight_pages.clear();
  for (auto &q : m_pending_install_queues) q.clear();
  m_pending_install_set.clear();
  m_pending_demand.clear();
  m_inflight_demand_touched.clear();
  m_notice_wanted.clear();
  m_install_notice.clear();
  m_num_dead = 0;
  m_retry_outstanding.clear();
  m_evicted_partial.clear();
  m_staged.clear();
  m_staged_set.clear();
  m_share.clear();
}

// ========== History ==========

bool lhb_t::was_ever_installed(unsigned long long page_addr) const {
  return m_ever_installed.count(page_addr) > 0;
}

bool lhb_t::evict_oldest_unconsumed(unsigned long long current_cycle) {
  // S36 demand force-fill: victim = oldest-installed unconsumed page
  // (front of the install FIFO among !accessed; it has resided >= 20us).
  if (m_assoc != 0) return false;  // SA path unused by paper configs
  unsigned long long victim = 0;
  unsigned long long min_cycle = std::numeric_limits<unsigned long long>::max();
  bool found = false;
  for (const auto &kv : m_fa_entries) {
    if (!kv.second.accessed && kv.second.install_cycle < min_cycle) {
      min_cycle = kv.second.install_cycle;
      victim = kv.first;
      found = true;
    }
  }
  if (!found) return false;
  if (m_policy == LHB_FIFO) {
    for (auto fi = m_fa_fifo_order.begin(); fi != m_fa_fifo_order.end(); ++fi) {
      if (*fi == victim) {
        m_fa_fifo_order.erase(fi);
        break;
      }
    }
  }
  note_entry_removed(m_fa_entries[victim]);
  forget_share(victim);
  m_fa_entries.erase(victim);
  m_evictions++;
  m_evictions_unaccessed++;
  m_total_entries--;
  g_page_trace.log(current_cycle, "DEMAND_EVICT", victim, m_stack_id,
                    "unconsumed victim for demand fill occ=%u", m_total_entries);
  return true;
}

// ========== FA LRU victim ==========

unsigned long long lhb_t::find_lru_victim_fa() const {
  assert(!m_fa_entries.empty());
  unsigned long long victim = 0;
  unsigned long long min_cycle = std::numeric_limits<unsigned long long>::max();
  for (const auto &kv : m_fa_entries) {
    if (kv.second.last_access_cycle < min_cycle) {
      min_cycle = kv.second.last_access_cycle;
      victim = kv.first;
    }
  }
  return victim;
}

// ========== In-flight tracking (unchanged, shared across FA/SA) ==========

bool lhb_t::is_page_inflight(unsigned long long page_addr) const {
  return m_inflight_pages.count(page_addr) > 0;
}

unsigned long long lhb_t::mark_inflight(unsigned long long page_addr,
                                         unsigned long long ready_cycle) {
  auto it = m_inflight_pages.find(page_addr);
  if (it != m_inflight_pages.end()) {
    return it->second;  // already in-flight, return existing ready_cycle
  }
  m_inflight_pages[page_addr] = ready_cycle;
  if (!m_install_notice.empty()) m_install_notice.erase(page_addr);  // S48: new flight
  return 0;  // new fetch
}

void lhb_t::want_install_notice(unsigned long long page_addr) {
  m_notice_wanted.insert(page_addr);
  // A demand is now waiting on this page: give its install demand priority
  // (H3 backpressure path force-evicts an unconsumed page instead of dropping).
  if (m_pending_install_set.count(page_addr)) m_pending_demand.insert(page_addr);
}

void lhb_t::mark_inflight_demand_touched(unsigned long long page_addr) {
  m_inflight_demand_touched[page_addr]++;  // one 32B sector served from the wire
}

void lhb_t::schedule_install(unsigned long long page_addr,
                              unsigned long long ready_cycle,
                              bool is_demand) {
  if (m_pending_install_set.count(page_addr) == 0) {
    unsigned ch = channel_of(page_addr);
    m_pending_install_queues[ch].push_back({page_addr, ready_cycle});
    m_pending_install_set.insert(page_addr);
    if (is_demand) m_pending_demand.insert(page_addr);
    if (m_pending_install_set.size() > m_pending_hwm)
      m_pending_hwm = (unsigned)m_pending_install_set.size();
  }
}

unsigned lhb_t::process_pending_installs(unsigned long long current_cycle,
                                          bool demand_gated,
                                          unsigned live_evict,
                                          bool h3_backpressure) {
  unsigned count = 0;
  // Mode 3 + staging: staged pages (already delivered, sitting in the K
  // RX slots) get first claim on deaths each cycle, FIFO among themselves.
  if (live_evict >= 3) {
    while (!m_staged.empty()) {
      unsigned long long sp = m_staged.front();
      if (!install_live_aware(sp, current_cycle, live_evict,
                              /*is_retry=*/true))
        break;  // no death available — staged pages keep waiting
      m_staged.pop_front();
      m_staged_set.erase(sp);
      m_retry_outstanding.erase(sp);
      m_inflight_pages.erase(sp);
      m_pending_install_set.erase(sp);
      if (!m_notice_wanted.empty()) note_install(sp, current_cycle);
      m_stage_installs++;
      count++;
    }
  }
  // Process each channel's FIFO queue: front = oldest (first touched)
  for (unsigned ch = 0; ch < m_num_channels; ch++) {
    auto &q = m_pending_install_queues[ch];
    while (!q.empty()) {
      unsigned long long page = q.front().first;
      unsigned long long ready = q.front().second;
      if (ready > current_cycle) break;  // not ready yet — FIFO, so nothing behind is ready either with same ready_cycle
      // Per-channel rate-limit
      if (m_install_interval > 0 && current_cycle < m_next_install_cycle[ch]) break;
      bool installed;
      if (demand_gated) {
        installed = install_prefetch(page, current_cycle);
        if (!installed && h3_backpressure) {
          if (m_pending_demand.count(page)) {
            // Demand must fill: evict the oldest-installed unconsumed page
            // (it has already had >= one full flight of residence).
            if (evict_oldest_unconsumed(current_cycle)) {
              installed = install_prefetch(page, current_cycle);
              if (installed) m_demand_forced_evicts++;
            }
          } else {
            // Prefetch arrival with no free slot and no consumed victim:
            // DROP. The fill queue must not become a buffer; the transfer
            // crossed the link so the install BW slot is still charged.
            // The page's later demand becomes a capacity stall.
            m_fill_drops++;
            if (m_inflight_prefetches > 0) m_inflight_prefetches--;
            m_inflight_pages.erase(page);
            m_pending_install_set.erase(page);
            m_inflight_demand_touched.erase(page);
            g_page_trace.log(current_cycle, "FILL_DROP", page, m_stack_id,
                              "occ=%u acc=%u", m_total_entries, m_num_accessed);
            q.pop_front();
            if (m_install_interval > 0) {
              m_next_install_cycle[ch] = current_cycle + m_install_interval;
              m_ch_xfers[ch]++;
            }
            continue;
          }
        }
      } else if (live_evict) {
        bool is_retry = m_retry_outstanding.count(page) > 0;
        installed = install_live_aware(page, current_cycle, live_evict, is_retry);
        if (installed) m_retry_outstanding.erase(page);
        if (!installed && live_evict >= 4) {
          // Mode 4 (head-wait + drop-behind): the HEAD waits in its single
          // plane register (order preserved for the oldest page — the one
          // some SM is parked on; it lands on the first death and never
          // re-flies). Everything that matures BEHIND the blocked head has
          // nowhere to go (register pool is streaming-scale) — drop it and
          // re-fly (+T_hbf; no link slot consumed, it never crossed).
          while (q.size() > 1 && q[1].second <= current_cycle) {
            unsigned long long bp = q[1].first;
            unsigned long long retry = current_cycle + m_retry_latency;
            m_inflight_pages[bp] = retry;
            q.erase(q.begin() + 1);
            q.push_back({bp, retry});
            m_drops++;
            m_retry_outstanding.insert(bp);
            unsigned &rc = m_retry_counts[bp];
            rc++;
            if (rc > m_retry_max) m_retry_max = rc;
            g_page_trace.log(current_cycle, "LHB_DROP_BEHIND", bp, m_stack_id,
                              "retry=%llu nth=%u", retry, rc);
          }
          // Liveness valve on the waiting head (essential in this mode).
          if (m_live_evict_timeout > 0 &&
              current_cycle > ready + m_live_evict_timeout) {
            install(page, current_cycle);
            m_live_evict_forced++;
            installed = true;
          }
          if (!installed) break;  // head keeps waiting, channel stalled
        } else if (!installed && live_evict >= 3) {
          // Bounded staging: park the arrival in a free RX slot (K x 4KB of
          // declared SRAM); the channel unblocks behind it. The link slot is
          // charged (the transfer happened).
          if (m_stage_slots > 0 && m_staged.size() < m_stage_slots &&
              m_staged_set.count(page) == 0) {
            m_staged.push_back(page);
            m_staged_set.insert(page);
            if ((unsigned)m_staged.size() > m_stage_hwm2)
              m_stage_hwm2 = (unsigned)m_staged.size();
            q.pop_front();
            g_page_trace.log(current_cycle, "LHB_STAGE", page, m_stack_id,
                              "staged=%zu/%u", m_staged.size(), m_stage_slots);
            if (m_install_interval > 0) {
              m_next_install_cycle[ch] = current_cycle + m_install_interval;
              m_ch_xfers[ch]++;
            }
            continue;
          }
          // Mode 3: drop-and-refetch. The arrival crossed the link but has
          // nowhere to land — discard it and re-enqueue the read with a fresh
          // flight. No storage anywhere: the page's only state is its tag
          // (still inflight/pending) and demands just wait for the retry.
          unsigned long long retry = current_cycle + m_retry_latency;
          m_inflight_pages[page] = retry;  // demands coalesce to the retry
          q.pop_front();
          q.push_back({page, retry});      // same channel by construction
          m_drops++;
          m_retry_outstanding.insert(page);
          unsigned &rc = m_retry_counts[page];
          rc++;
          if (rc > m_retry_max) m_retry_max = rc;
          g_page_trace.log(current_cycle, "LHB_DROP_REFETCH", page, m_stack_id,
                            "retry=%llu nth=%u", retry, rc);
          // Charge the wasted link slot: the discarded transfer consumed the
          // channel's install bandwidth.
          if (m_install_interval > 0) {
            m_next_install_cycle[ch] = current_cycle + m_install_interval;
            m_ch_xfers[ch]++;
          }
          continue;
        }
        // Modes 1-2 deadlock valve: a page deferred longer than the timeout
        // forces a baseline FIFO eviction (may evict a live page — counted).
        if (!installed && m_live_evict_timeout > 0 &&
            current_cycle > ready + m_live_evict_timeout) {
          install(page, current_cycle);
          m_live_evict_forced++;
          installed = true;
        }
      } else {
        install(page, current_cycle);
        installed = true;
      }
      if (installed) {
        m_inflight_pages.erase(page);
        m_pending_install_set.erase(page);
        m_pending_demand.erase(page);
        if (!m_notice_wanted.empty()) note_install(page, current_cycle);
        q.pop_front();
        count++;
        if (m_install_interval > 0) {
          m_next_install_cycle[ch] = current_cycle + m_install_interval;
          m_ch_xfers[ch]++;
        }
      } else {
        break;  // FIFO: if front can't install, don't skip to next
      }
    }
  }
  return count;
}

// ========== Demand-gated prefetch ==========

unsigned lhb_t::prefetch_slots_available() const {
  unsigned free_slots = (m_total_entries < m_capacity)
                            ? (m_capacity - m_total_entries)
                            : 0;
  unsigned total_available = free_slots + m_num_accessed;
  return (total_available > m_inflight_prefetches)
             ? (total_available - m_inflight_prefetches)
             : 0;
}

bool lhb_t::install_prefetch(unsigned long long page_addr,
                              unsigned long long cycle) {
  // If already present, just update
  if (m_assoc == 0) {
    if (m_fa_entries.count(page_addr)) {
      m_fa_entries[page_addr].install_cycle = cycle;
      if (m_inflight_prefetches > 0) m_inflight_prefetches--;
      return true;
    }
  } else {
    if (m_sa_index.count(page_addr)) {
      m_sa_index[page_addr]->install_cycle = cycle;
      if (m_inflight_prefetches > 0) m_inflight_prefetches--;
      return true;
    }
  }

  // If not full, just install normally
  if (m_total_entries < m_capacity) {
    if (m_inflight_prefetches > 0) m_inflight_prefetches--;
    install(page_addr, cycle);
    return true;
  }

  // Full: must evict an accessed page
  if (m_assoc == 0) {
    // Find oldest accessed page (lowest last_access_cycle among accessed entries)
    unsigned long long victim = 0;
    unsigned long long min_cycle = std::numeric_limits<unsigned long long>::max();
    bool found = false;
    for (const auto &kv : m_fa_entries) {
      if (kv.second.accessed && kv.second.last_access_cycle < min_cycle) {
        min_cycle = kv.second.last_access_cycle;
        victim = kv.first;
        found = true;
      }
    }
    if (!found) {
      m_prefetch_gated++;
      return false;  // no accessed victim — shouldn't happen if slots were checked
    }
    // Remove from FIFO order if needed
    if (m_policy == LHB_FIFO) {
      for (auto fi = m_fa_fifo_order.begin(); fi != m_fa_fifo_order.end(); ++fi) {
        if (*fi == victim) {
          m_fa_fifo_order.erase(fi);
          break;
        }
      }
    }
    m_num_accessed--;  // victim was accessed
    note_entry_removed(m_fa_entries[victim]);
    m_fa_entries.erase(victim);
    m_evictions++;
    m_total_entries--;
  } else {
    // SA: find an accessed victim across the target set
    unsigned set_idx = get_set_idx(page_addr);
    auto &set = m_sa_sets[set_idx];
    auto victim_it = set.entries.end();
    for (auto it = set.entries.begin(); it != set.entries.end(); ++it) {
      if (it->accessed) {
        victim_it = it;
        break;  // front of list = oldest (LRU/FIFO)
      }
    }
    if (victim_it == set.entries.end()) {
      m_prefetch_gated++;
      return false;
    }
    m_num_accessed--;
    note_entry_removed(*victim_it);
    m_sa_index.erase(victim_it->page_addr);
    set.entries.erase(victim_it);
    m_evictions++;
    m_total_entries--;
  }

  // Now install the new page
  if (m_inflight_prefetches > 0) m_inflight_prefetches--;

  entry_t e;
  e.page_addr = page_addr;
  e.install_cycle = cycle;
  e.last_access_cycle = cycle;
  e.accessed = false;
  seed_entry(e, page_addr);
  if (m_assoc == 0) {
    m_fa_entries[page_addr] = e;
    if (m_policy == LHB_FIFO) {
      m_fa_fifo_order.push_back(page_addr);
    }
  } else {
    unsigned set_idx = get_set_idx(page_addr);
    m_sa_sets[set_idx].entries.push_back(e);
    m_sa_index[page_addr] = std::prev(m_sa_sets[set_idx].entries.end());
  }
  m_total_entries++;
  m_ever_installed.insert(page_addr);
  m_installs++;
  return true;
}

void lhb_t::dump_stats(FILE *fp) const {
  fprintf(fp,
          "  LHB Stack %u: capacity=%u assoc=%u sets=%u occupancy=%u "
          "hits=%llu misses=%llu evictions=%llu evictions_unaccessed=%llu installs=%llu "
          "accessed=%u prefetch_gated=%llu\n",
          m_stack_id, m_capacity,
          m_assoc == 0 ? m_capacity : m_assoc, m_num_sets,
          m_total_entries, m_hits, m_misses, m_evictions, m_evictions_unaccessed,
          m_installs, m_num_accessed, m_prefetch_gated);
  if (m_fill_drops > 0 || m_demand_forced_evicts > 0) {
    fprintf(fp, "  LHB_H3BP Stack %u: fill_drops=%llu demand_forced_evicts=%llu\n",
            m_stack_id, m_fill_drops, m_demand_forced_evicts);
  }
  if (m_shared_priority) {
    unsigned dead_sh = 0, dead_un = 0, live_sh = 0;
    for (const auto &kv : m_fa_entries) {
      bool sh = is_shared(kv.first);
      if (kv.second.lines_seen >= m_dead_lines) (sh ? dead_sh : dead_un)++;
      else if (sh) live_sh++;
    }
    fprintf(fp,
            "  LHB_SHARED Stack %u: marks=%llu evict_dead_shared=%llu "
            "evict_dead_unshared=%llu resident_dead_shared=%u "
            "resident_dead_unshared=%u resident_live_shared=%u records=%zu\n",
            m_stack_id, m_shared_marks, m_evict_dead_shared,
            m_evict_dead_unshared, dead_sh, dead_un, live_sh, m_share.size());
  }
  if (m_live_evict_deferrals > 0 || m_live_evict_forced > 0 || m_drops > 0) {
    fprintf(fp,
            "  LHB_LIVE_EVICT Stack %u: deferrals=%llu forced=%llu pending_hwm=%u"
            " drops=%llu drop_pages=%u retry_max=%u preempts=%llu\n",
            m_stack_id, m_live_evict_deferrals, m_live_evict_forced,
            m_pending_hwm, m_drops, (unsigned)m_retry_counts.size(),
            m_retry_max, m_preempts);
  }
}

// S54: per-channel link transfers (install slots charged) and per-bank sector
// reads; max/mean = 1 is perfectly balanced. Print-only.
void lhb_t::dump_channel_stats(FILE *fp) const {
  if (m_num_channels == 0) return;
  for (int which = 0; which < 2; which++) {
    const std::vector<unsigned long long> &v = which ? m_ch_reads : m_ch_xfers;
    unsigned long long tot = 0, mx = 0;
    for (auto x : v) { tot += x; if (x > mx) mx = x; }
    if (tot == 0) continue;
    fprintf(fp, "  LHB_CH Stack %u: hash=%u %s total=%llu max/mean=%.3f [",
            m_stack_id, m_channel_hash, which ? "reads" : "xfers", tot,
            (double)mx * m_num_channels / tot);
    for (unsigned c = 0; c < v.size(); c++)
      fprintf(fp, "%s%llu", c ? " " : "", v[c]);
    fprintf(fp, "]\n");
  }
}

void lhb_t::dump_residence_stats(FILE *fp) const {
  if (m_evictions == 0) return;
  unsigned long long avg = m_residence_total / m_evictions;
  fprintf(fp, "  LHB_RESIDENCE Stack %u: evictions=%llu avg=%llu min=%llu max=%llu cycles\n",
          m_stack_id, m_evictions, avg,
          m_residence_min == ~0ULL ? 0 : m_residence_min, m_residence_max);
  // All evictions histogram
  fprintf(fp, "  LHB_RESIDENCE_HIST (1K-cycle buckets, all): ");
  for (const auto &kv : m_residence_hist)
    fprintf(fp, "[%uK-%uK)=%u ", kv.first, kv.first + 1, kv.second);
  fprintf(fp, "\n");
  // Accessed-only histogram
  if (!m_residence_hist_accessed.empty()) {
    fprintf(fp, "  LHB_RESIDENCE_HIST (accessed pages): ");
    for (const auto &kv : m_residence_hist_accessed)
      fprintf(fp, "[%uK-%uK)=%u ", kv.first, kv.first + 1, kv.second);
    fprintf(fp, "\n");
  }
  // Unaccessed-only histogram
  if (!m_residence_hist_unaccessed.empty()) {
    fprintf(fp, "  LHB_RESIDENCE_HIST (unaccessed pages): ");
    for (const auto &kv : m_residence_hist_unaccessed)
      fprintf(fp, "[%uK-%uK)=%u ", kv.first, kv.first + 1, kv.second);
    fprintf(fp, "\n");
  }
  fflush(fp);
}
