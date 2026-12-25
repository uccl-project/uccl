#include "proxy.hpp"
#include "bench_utils.hpp"
#include "d2h_queue_host.hpp"
#include "ep_util.hpp"
#include "rdma.hpp"
#include "rdma_fork_init.hpp"
#include "rdma_util.hpp"
#include "util/util.h"
#include <arpa/inet.h>  // for htonl, ntohl
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static int ranks_per_node_for_proxy(Proxy::Config const& cfg) {
  if (cfg.num_nodes > 0 && cfg.num_ranks > 0) {
    return std::max(1, cfg.num_ranks / cfg.num_nodes);
  }
  return MAX_NUM_GPUS;
}

static bool is_normal_mode_remote_peer(Proxy::Config const& cfg, int my_rank,
                                       int peer) {
  if (!cfg.use_normal_mode) return true;
  int const ranks_per_node = ranks_per_node_for_proxy(cfg);
  return std::abs(peer - my_rank) % ranks_per_node == 0;
}

static constexpr uint64_t kCxiInternalWrId = UINT64_MAX;

// NUMA node of the CXI NIC that CxiTransport selects for this local rank
// (cxi<local_rank>), or -1 if sysfs does not report it.
static int cxi_nic_numa_node(int local_rank) {
  std::string const path =
      "/sys/class/cxi/cxi" + std::to_string(local_rank) + "/device/numa_node";
  std::ifstream file(path);

  int node = -1;
  if (!(file >> node)) return -1;
  return node;
}

#ifndef USE_SUBSET_BARRIER
static std::string shm_name_for_barrier(std::string const& ip,
                                        bool use_normal_mode, int thread_idx) {
  // Include UID to avoid cross-user collisions on /dev/shm which cause EACCES
  // when a leftover object is owned by a different user.
  // Include mode ("ht" for high-throughput vs "ll" for low-latency) so that
  // two coexisting Buffers on the same node (e.g. one HT + one LL) get
  // distinct barrier namespaces; otherwise their proxy threads (sharing
  // thread_idx 0..N-1) would collide on /dev/shm and corrupt each other's
  // LocalBarrier counters.
  uid_t uid = getuid();
  return "/uccl_barrier_" + ip + "_uid" + std::to_string(uid) +
         (use_normal_mode ? "_ht" : "_ll") + "_th" + std::to_string(thread_idx);
}

LocalBarrier* map_local_barrier_shm(std::string const& name, bool* out_owner) {
  *out_owner = false;
  size_t const kSize = sizeof(LocalBarrier);
  mode_t const kMode = 0600;
  int fd = shm_open(name.c_str(), O_RDWR | O_CREAT | O_EXCL, kMode);
  if (fd >= 0) {
    *out_owner = true;
    if (ftruncate(fd, kSize) != 0) {
      perror("ftruncate(LocalBarrier)");
      close(fd);
      shm_unlink(name.c_str());
      return nullptr;
    }
  } else {
    if (errno != EEXIST) {
      perror("shm_open");
      return nullptr;
    }
    fd = shm_open(name.c_str(), O_RDWR, kMode);
    if (fd < 0) {
      perror("shm_open(existing)");
      return nullptr;
    }
    struct stat st {};
    int tries = 1000;
    while (tries-- > 0) {
      if (fstat(fd, &st) == 0 && static_cast<size_t>(st.st_size) >= kSize)
        break;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (tries < 0) {
      fprintf(stderr,
              "map_local_barrier_shm: existing shm '%s' never sized to %zu\n",
              name.c_str(), kSize);
      close(fd);
      return nullptr;
    }
  }
  void* p = mmap(nullptr, kSize, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  int saved_errno = errno;
  close(fd);
  if (p == MAP_FAILED) {
    errno = saved_errno;
    perror("mmap(LocalBarrier)");
    return nullptr;
  }
  return reinterpret_cast<LocalBarrier*>(p);
}

void unmap_local_barrier_shm(std::string const& name, LocalBarrier* lb,
                             bool owner) {
  if (lb) munmap(lb, sizeof(LocalBarrier));
  if (owner) shm_unlink(name.c_str());
}
#endif

Proxy::Proxy(Config const& cfg) : cfg_(cfg) {
  char const* transport = std::getenv("UCCL_EP_TRANSPORT");
  use_cxi_transport_ = transport && std::string(transport) == "cxi";

  if (get_cpu_affinity_disabled()) {
    cfg_.pin_thread = false;
  }

  // Unset (-1) device/NIC ranks fall back to local_rank.
  if (cfg_.device_index < 0) cfg_.device_index = cfg_.local_rank;
  if (cfg_.nic_local_rank < 0) cfg_.nic_local_rank = cfg_.local_rank;
#ifndef USE_MSCCLPP_FIFO_BACKEND
  ring_tails_.resize(cfg_.d2h_queues.size(), 0);
  ring_seen_.resize(cfg_.d2h_queues.size(), 0);
#endif
  listen_port_ = uccl::create_listen_socket(&listen_fd_);
}

Proxy::~Proxy() {
  if (!ring.ack_mr && ack_send_buf_) {
    free(ack_send_buf_);
    ack_send_buf_ = nullptr;
  }
  if (!ctx_.atomic_old_values_mr && ctx_.atomic_old_values_buf) {
    free(ctx_.atomic_old_values_buf);
    ctx_.atomic_old_values_buf = nullptr;
  }
  close(listen_fd_);
}

double Proxy::avg_rdma_write_us() const {
  if (kIterations == 0) return 0.0;
  return total_rdma_write_durations_.count() / static_cast<double>(kIterations);
}

double Proxy::avg_wr_latency_us() const {
  if (completion_count_ <= kWarmupOps) return 0.0;
  return static_cast<double>(wr_time_total_us_) /
         static_cast<double>(completion_count_ - kWarmupOps);
}

uint64_t Proxy::completed_wr() const { return completion_count_; }

bool Proxy::use_cxi_transport() const { return use_cxi_transport_; }

bool Proxy::should_connect_peer(int peer) const {
  return peer != cfg_.rank && peers_[peer].ip != peers_[cfg_.rank].ip &&
         is_normal_mode_remote_peer(cfg_, cfg_.rank, peer);
}

void Proxy::exchange_peer_connection_info(int num_ranks) {
  int const my_rank = cfg_.rank;
  std::thread receiver_thread([this, num_ranks, my_rank]() {
    for (int peer = 0; peer < num_ranks; ++peer) {
      if (!should_connect_peer(peer)) continue;
      int actual_peer;
      recv_connection_info_as_server(my_rank, &actual_peer, listen_fd_,
                                     remote_infos_.data());
    }
  });

  for (int peer = 0; peer < num_ranks; ++peer) {
    if (!should_connect_peer(peer)) continue;
    char const* peer_ip = peers_[peer].ip.c_str();
    int const peer_listen_port = peers_[peer].listen_ports[cfg_.thread_idx];
    send_connection_info_as_client(my_rank, peer, peer_ip, peer_listen_port,
                                   &local_infos_[peer]);
  }

  receiver_thread.join();
}

void Proxy::pin_thread_to_cpu_wrapper() {
  if (cfg_.pin_thread) {
    // TODO(MaoZiming): improves pinning.
    // Offset LL-mode proxies onto a separate CPU range so a high-throughput
    // Buffer and an LL-mode Buffer running in the same process don't fight
    // for the same cores. Range size = kNumProxyThs * UCCL_MAX_LOCAL_RANKS.
    int const mode_offset =
        cfg_.use_normal_mode ? 0 : (kNumProxyThs * UCCL_MAX_LOCAL_RANKS);
    int const cpu_local_rank = cfg_.nic_local_rank;
    pin_thread_to_cpu(mode_offset + cfg_.thread_idx +
                      cpu_local_rank * kNumProxyThs);
    int cpu = sched_getcpu();
    if (cpu == -1) {
      perror("sched_getcpu");
    } else {
      printf(
          "Local CPU thread pinned to core %d, thread_idx: %d, "
          "local_rank: %d, mode: %s\n",
          cpu, cfg_.thread_idx, cpu_local_rank,
          cfg_.use_normal_mode ? "high_throughput" : "low_latency");
    }
  }
}

void Proxy::pin_thread_to_numa_wrapper() {
  if (cfg_.pin_thread) {
    assert(ctx_.numa_node != -1);
    int const cpu_local_rank = cfg_.nic_local_rank;
    pin_thread_unique(ctx_.numa_node, cpu_local_rank, cfg_.thread_idx,
                      kNumProxyThs);

    // Get the actual CPU this thread is running on
    int cpu = sched_getcpu();

    // Get the affinity mask (optional but useful)
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    pthread_getaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);

    printf(
        "Local CPU thread pinned to NUMA node %d, thread_idx: %d, local_rank: "
        "%d, "
        "running on CPU %d.\n",
        ctx_.numa_node, cfg_.thread_idx, cpu_local_rank, cpu);
  }
}

void Proxy::set_peers_meta(std::vector<PeerMeta> const& peers) {
  peers_.clear();
  peers_.reserve(peers.size());
  for (auto const& p : peers) {
    peers_.push_back(p);
  }
  ctxs_for_all_ranks_.clear();
  ctxs_for_all_ranks_.resize(peers.size());
  for (size_t i = 0; i < peers.size(); ++i) {
    ctxs_for_all_ranks_[i] = std::make_unique<ProxyCtx>();
    ctxs_for_all_ranks_[i]->udp_sport_base = get_udp_sport_base_from_env();
  }
}

void Proxy::set_bench_d2h_channel_addrs(std::vector<uintptr_t> const& addrs) {
#ifndef USE_MSCCLPP_FIFO_BACKEND
  ring_tails_.clear();
  ring_seen_.clear();

  ring_tails_.resize(addrs.size(), 0);
  ring_seen_.resize(addrs.size(), 0);
#endif
  cfg_.d2h_queues.clear();
  cfg_.d2h_queues.reserve(addrs.size());

  for (auto addr : addrs) {
    d2hq::HostD2HHandle h{};
    d2hq::init_from_addr(h, addr);  // unified initialization
    cfg_.d2h_queues.push_back(h);
  }
}

void Proxy::init_common() {
  int const my_rank = cfg_.rank;
  ctx_.local_rank = cfg_.local_rank;
  ctx_.thread_idx = cfg_.thread_idx;

  if (use_cxi_transport()) {
    if (ctxs_for_all_ranks_.empty()) {
      fprintf(stderr,
              "Error: peers metadata not set before init_common (peers_.size() "
              "=%zu)\n",
              peers_.size());
      std::abort();
    }
    if (!atomic_buffer_ptr_) {
      throw std::runtime_error(
          "UCCL_EP_TRANSPORT=cxi requires atomic_buffer_ptr to be set");
    }

    int num_ranks = ctxs_for_all_ranks_.size();
    local_infos_.assign(num_ranks, RDMAConnectionInfo{});
    remote_infos_.assign(num_ranks, RDMAConnectionInfo{});
    cxi_transports_by_rank_.clear();
    cxi_transports_by_rank_.resize(num_ranks);
    cxi_transport_ = nullptr;
    for (int peer = 0; peer < num_ranks; ++peer) {
      if (!should_connect_peer(peer)) continue;

      auto transport = std::make_unique<CxiTransport>();
      transport->init(ctx_);
      transport->register_main_buffer(cfg_.gpu_buffer, cfg_.total_size,
                                      cfg_.local_rank);
      transport->register_atomic_buffer(atomic_buffer_ptr_, kAtomicBufferSize,
                                        cfg_.local_rank);
      local_infos_[peer] = transport->local_info();
      if (!cxi_transport_) cxi_transport_ = transport.get();
      cxi_transports_by_rank_[peer] = std::move(transport);
    }

    exchange_peer_connection_info(num_ranks);

    ctx_by_tag_.clear();
    ctx_by_tag_.resize(ctxs_for_all_ranks_.size() + 1, nullptr);
    for (int peer = 0; peer < num_ranks; ++peer) {
      auto& c = *ctxs_for_all_ranks_[peer];
      c.tag = static_cast<uint32_t>(peer + 1);
      if (c.tag >= ctx_by_tag_.size()) ctx_by_tag_.resize(c.tag + 1, nullptr);
      ctx_by_tag_[c.tag] = &c;
      if (!should_connect_peer(peer)) continue;

      c.remote_addr = remote_infos_[peer].addr;
      c.remote_len = remote_infos_[peer].len;
      c.remote_rkey = remote_infos_[peer].rkey;
      c.remote_atomic_buffer_addr = remote_infos_[peer].atomic_buffer_addr;
      c.remote_atomic_buffer_len = remote_infos_[peer].atomic_buffer_len;
      c.remote_atomic_buffer_rkey = remote_infos_[peer].atomic_buffer_rkey;
      CxiTransport* transport = cxi_transport_for_rank(peer);
      if (!transport) {
        throw std::runtime_error("CXI peer transport is not initialized");
      }
      transport->connect_peer(peer, remote_infos_[peer]);
    }

    if (cfg_.use_normal_mode) {
      std::string const my_ip = peers_[cfg_.rank].ip;
      std::vector<int> local_ranks;
      local_ranks.reserve(ctxs_for_all_ranks_.size());
      int leader_rank = cfg_.rank;
      for (int r = 0; r < static_cast<int>(peers_.size()); ++r) {
        if (peers_[r].ip == my_ip) {
          local_ranks.push_back(r);
          if (r < leader_rank) leader_rank = r;
        }
      }
      ctx_.num_local_ranks = static_cast<int>(local_ranks.size());
      ctx_.node_leader_rank = leader_rank;
      ctx_.local_rank = cfg_.local_rank;
      ctx_.thread_idx = cfg_.thread_idx;

      if (ctx_.num_local_ranks > UCCL_MAX_LOCAL_RANKS) {
        fprintf(stderr, "num_local_ranks=%d exceeds UCCL_MAX_LOCAL_RANKS=%d\n",
                ctx_.num_local_ranks, static_cast<int>(UCCL_MAX_LOCAL_RANKS));
        std::abort();
      }
#ifndef USE_SUBSET_BARRIER
      std::string const shm_name =
          shm_name_for_barrier(my_ip, cfg_.use_normal_mode, cfg_.thread_idx);
      ctx_.lb = map_local_barrier_shm(shm_name, &ctx_.lb_owner);
      if (!ctx_.lb) {
        fprintf(stderr, "Failed to map local barrier shm: %s\n",
                shm_name.c_str());
        std::abort();
      }
      if (ctx_.lb_owner) {
        ctx_.lb->full_mask = (ctx_.num_local_ranks >= 64)
                                 ? ~0ULL
                                 : ((1ULL << ctx_.num_local_ranks) - 1ULL);
        for (int i = 0; i < ctx_.num_local_ranks; ++i) {
          ctx_.lb->arrive_seq[i].store(0, std::memory_order_relaxed);
          ctx_.lb->release_seq[i].store(0, std::memory_order_relaxed);
        }
      } else {
        while (ctx_.lb->full_mask == 0ULL) cpu_relax();
      }
#endif
    }

    fprintf(stderr,
            "[Proxy] UCCL_EP_TRANSPORT=cxi initialized for rank %d thread %d\n",
            cfg_.rank, cfg_.thread_idx);
#ifdef USE_MSCCLPP_FIFO_BACKEND
    fifo_seq_.assign(cfg_.d2h_queues.size(), 0);
    fifo_pending_.assign(cfg_.d2h_queues.size(),
                         std::deque<std::pair<uint64_t, size_t>>{});
    fifo_pending_dst_.assign(cfg_.d2h_queues.size(), std::deque<int>{});
    dst_pending_.assign(256, 0);  // TransferCmd::dst_rank is a uint8_t
#endif

    ctx_.numa_node = cxi_nic_numa_node(cfg_.local_rank);
    if (ctx_.numa_node >= 0) {
      pin_thread_to_numa_wrapper();
    } else if (cfg_.pin_thread) {
      fprintf(stderr,
              "[Proxy] NUMA node of cxi%d is unknown; proxy thread %d is not "
              "pinned\n",
              cfg_.local_rank, cfg_.thread_idx);
    }

    return;
  }

  per_thread_rdma_init(ctx_, cfg_.gpu_buffer, cfg_.total_size, my_rank,
                       cfg_.thread_idx, cfg_.device_index, cfg_.nic_local_rank);
  pin_thread_to_numa_wrapper();
  if (!get_cq(ctx_)) {
    (void)create_per_thread_comp_channel(ctx_);
    (void)create_per_thread_cq(ctx_);
  }

  // Register atomic_buffer_ptr as a separate RDMA memory region if it was set
  // This must be done after PD is initialized by per_thread_rdma_init
  // TODO(MaoZiming): Skip registering for EFA.
  if (atomic_buffer_ptr_ && !ctx_.atomic_buffer_mr) {
    ctx_.atomic_buffer_mr =
        ibv_reg_mr(ctx_.pd, atomic_buffer_ptr_, kAtomicBufferSize,
                   IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
#ifdef EFA
                       IBV_ACCESS_REMOTE_READ
#else
                       IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_ATOMIC
#endif
        );

    if (!ctx_.atomic_buffer_mr) {
      perror("Failed to register atomic_buffer_ptr MR");
      std::abort();
    }

    fprintf(stderr,
            "[Proxy] Registered atomic_buffer_ptr MR: addr=0x%llx, len=%zu, "
            "rkey=0x%x\n",
            (unsigned long long)ctx_.atomic_buffer_mr->addr,
            (size_t)ctx_.atomic_buffer_mr->length, ctx_.atomic_buffer_mr->rkey);
  }

  if (ctxs_for_all_ranks_.empty()) {
    fprintf(stderr,
            "Error: peers metadata not set before init_common (peers_.size() "
            "=%zu)\n",
            peers_.size());
    std::abort();
  }

  // Allocate/register local scratch buffer for native RDMA atomics.
  // NOTE: This must NOT alias cfg_.gpu_buffer (which is used for other
  // layouts). For IBV_WR_ATOMIC_FETCH_AND_ADD the NIC DMA-writes the old value
  // here.
  if (!ctx_.atomic_old_values_buf || !ctx_.atomic_old_values_mr) {
    size_t const atomic_buf_size = ProxyCtx::kMaxAtomicOps * sizeof(uint64_t);
    if (!ctx_.atomic_old_values_buf) {
      void* p = alloc_ibv_fork_safe_host_buf(atomic_buf_size);
      if (!p) {
        fprintf(stderr,
                "alloc_ibv_fork_safe_host_buf failed for "
                "atomic_old_values_buf\n");
        std::abort();
      }
      ctx_.atomic_old_values_buf = static_cast<uint64_t*>(p);
    }

    ctx_.atomic_old_values_mr =
        ibv_reg_mr(ctx_.pd, ctx_.atomic_old_values_buf, atomic_buf_size,
                   IBV_ACCESS_LOCAL_WRITE);
    if (!ctx_.atomic_old_values_mr) {
      perror("Failed to register atomic_old_values_buf MR");
      std::abort();
    }
  }

  int num_ranks = ctxs_for_all_ranks_.size();
  local_infos_.assign(num_ranks, RDMAConnectionInfo{});
  remote_infos_.assign(num_ranks, RDMAConnectionInfo{});

#ifdef EFA
  // SRD is connectionless: create one set of QPs on ctx_ and alias them into
  // each peer ctx; per-peer dst_ah selects the destination per WR.
  RDMAConnectionInfo template_local_info{};
  if (!ctx_.qp) {
    create_per_thread_qp(
        ctx_, cfg_.gpu_buffer, cfg_.total_size, &template_local_info, cfg_.rank,
        cfg_.d2h_queues.size(), cfg_.use_normal_mode, atomic_buffer_ptr_);
    // Pre-post recv WRs once on the shared recv_ack_qp, sized for all peers.
    int num_active_peers = 0;
    for (int p = 0; p < num_ranks; ++p) {
      if (should_connect_peer(p)) ++num_active_peers;
    }
    int const ack_depth =
        std::min(static_cast<int>(kMaxOutstandingRecvs),
                 kSenderAckQueueDepth * std::max(1, num_active_peers));
    local_post_ack_buf(ctx_, ack_depth);
  }
#endif

  uint32_t next_tag = 1;
  ctx_by_tag_.clear();
  ctx_by_tag_.resize(ctxs_for_all_ranks_.size() + 1, nullptr);
  // Per peer QP initialization
  for (int peer = 0; peer < num_ranks; ++peer) {
    auto& c = *ctxs_for_all_ranks_[peer];

    c.tag = next_tag++;
    if (c.tag >= ctx_by_tag_.size()) ctx_by_tag_.resize(c.tag + 1, nullptr);
    ctx_by_tag_[c.tag] = &c;

    c.context = ctx_.context;
    c.pd = ctx_.pd;
    c.mr = ctx_.mr;
    c.rkey = ctx_.rkey;
#ifdef USE_DMABUF
    c.gpu_mr_chunks = ctx_.gpu_mr_chunks;
#endif
    // Share cq/pd/mr; non-EFA QPs are per-peer, EFA QPs are aliased below.
    c.cq = ctx_.cq;
    c.cq_ex = ctx_.cq_ex;
    // Share the atomic buffer MR with peer contexts
    c.atomic_buffer_mr = ctx_.atomic_buffer_mr;
    // Share local atomic scratch buffer MR (used for native atomics)
    c.atomic_old_values_buf = ctx_.atomic_old_values_buf;
    c.atomic_old_values_mr = ctx_.atomic_old_values_mr;

    if (!should_connect_peer(peer)) continue;
#ifdef EFA
    // Alias the shared SRD QPs from ctx_; dst_ah/dst_qpn (set later in
    // modify_qp_to_rtr) routes per WR via ibv_wr_set_ud_addr.
    c.qp = ctx_.qp;
    c.ack_qp = ctx_.ack_qp;
    c.recv_ack_qp = ctx_.recv_ack_qp;
    c.data_qps_by_channel = ctx_.data_qps_by_channel;
    c.gid_index = ctx_.gid_index;
    c.qps_are_shared = true;
    // Advertised local info is identical for all peers (shared QPs/MR/GID).
    local_infos_[peer] = template_local_info;
#else
    create_per_thread_qp(c, cfg_.gpu_buffer, cfg_.total_size,
                         &local_infos_[peer], my_rank, cfg_.d2h_queues.size(),
                         cfg_.use_normal_mode, atomic_buffer_ptr_);
#endif
    modify_qp_to_init(c);
  }

  usleep(50 * 1000);

  exchange_peer_connection_info(num_ranks);

  // Verify remote info correctness
  for (int peer = 0; peer < num_ranks; ++peer) {
    if (!should_connect_peer(peer)) continue;
    if (remote_infos_[peer].addr != peers_[peer].ptr) {
      fprintf(stderr,
              "Rank %d thread %d: Warning: remote addr mismatch for peer %d: "
              "got 0x%lx, expected 0x%lx\n",
              my_rank, cfg_.thread_idx, peer, remote_infos_[peer].addr,
              peers_[peer].ptr);
      std::abort();
    }
  }

  // Bring each per-peer QP to RTR/RTS
  for (int peer = 0; peer < num_ranks; ++peer) {
    if (!should_connect_peer(peer)) continue;
    auto& c = *ctxs_for_all_ranks_[peer];

    // qp is different from each rank.
    modify_qp_to_rtr(c, &remote_infos_[peer], cfg_.use_normal_mode);
    modify_qp_to_rts(c, &local_infos_[peer]);

    c.remote_addr = remote_infos_[peer].addr;
    c.remote_rkey = remote_infos_[peer].rkey;
    c.remote_len = remote_infos_[peer].len;

#ifdef USE_DMABUF
    // Populate remote MR chunks from exchanged connection info.
    if (remote_infos_[peer].num_mr_chunks > 0) {
      c.remote_mr_chunks.resize(remote_infos_[peer].num_mr_chunks);
      for (uint32_t ci = 0; ci < remote_infos_[peer].num_mr_chunks; ++ci) {
        c.remote_mr_chunks[ci] = {remote_infos_[peer].mr_chunk_info[ci].addr,
                                  remote_infos_[peer].mr_chunk_info[ci].len,
                                  remote_infos_[peer].mr_chunk_info[ci].rkey};
      }
      if (cfg_.thread_idx == 0) {
        fprintf(stderr, "[Proxy] Received %u remote MR chunks from peer %d:\n",
                remote_infos_[peer].num_mr_chunks, peer);
        for (uint32_t ci = 0; ci < remote_infos_[peer].num_mr_chunks; ++ci) {
          fprintf(stderr, "  [%u] base=0x%llx len=%zu rkey=0x%x\n", ci,
                  (unsigned long long)c.remote_mr_chunks[ci].base,
                  c.remote_mr_chunks[ci].len, c.remote_mr_chunks[ci].rkey);
        }
      }
    } else {
      if (cfg_.thread_idx == 0) {
        fprintf(stderr,
                "[Proxy] Peer %d has num_mr_chunks=0 (single MR: rkey=0x%x)\n",
                peer, remote_infos_[peer].rkey);
      }
    }
#endif

    // Set remote atomic buffer info from exchanged connection info
    c.remote_atomic_buffer_addr = remote_infos_[peer].atomic_buffer_addr;
    c.remote_atomic_buffer_len = remote_infos_[peer].atomic_buffer_len;
    c.remote_atomic_buffer_rkey = remote_infos_[peer].atomic_buffer_rkey;

    if (c.remote_atomic_buffer_addr == 0) {
      fprintf(
          stderr,
          "[Proxy] WARNING: Remote atomic buffer not registered for peer %d "
          "(local atomic_buffer_ptr=%p, local atomic_buffer_mr=%p)\n",
          peer, atomic_buffer_ptr_, (void*)ctx_.atomic_buffer_mr);
    } else {
      fprintf(stderr,
              "[Proxy] Remote atomic buffer info for peer %d: addr=0x%llx, "
              "len=%zu, rkey=0x%x\n",
              peer, (unsigned long long)c.remote_atomic_buffer_addr,
              (size_t)c.remote_atomic_buffer_len, c.remote_atomic_buffer_rkey);
    }
  }
  usleep(50 * 1000);
  if (cfg_.use_normal_mode) {
    // if (cfg_.thread_idx != 0) {
    //   return;
    // }
    // Discover local ranks (same IP as me)
    std::string const my_ip = peers_[cfg_.rank].ip;
    std::vector<int> local_ranks;
    local_ranks.reserve(ctxs_for_all_ranks_.size());
    int leader_rank = cfg_.rank;
    for (int r = 0; r < (int)peers_.size(); ++r) {
      if (peers_[r].ip == my_ip) {
        local_ranks.push_back(r);
        if (r < leader_rank) leader_rank = r;
      }
    }
    ctx_.num_local_ranks = (int)local_ranks.size();
    ctx_.node_leader_rank = leader_rank;
    ctx_.local_rank = cfg_.barrier_local_rank >= 0 ? cfg_.barrier_local_rank
                                                   : cfg_.local_rank;
    ctx_.thread_idx = cfg_.thread_idx;

    if (ctx_.num_local_ranks > UCCL_MAX_LOCAL_RANKS) {
      fprintf(stderr, "num_local_ranks=%d exceeds UCCL_MAX_LOCAL_RANKS=%d\n",
              ctx_.num_local_ranks, (int)UCCL_MAX_LOCAL_RANKS);
      std::abort();
    }
    if (ctx_.local_rank < 0 || ctx_.local_rank >= ctx_.num_local_ranks) {
      fprintf(stderr,
              "barrier_local_rank=%d invalid for num_local_ranks=%d "
              "(rank=%d, local_rank=%d)\n",
              ctx_.local_rank, ctx_.num_local_ranks, cfg_.rank,
              cfg_.local_rank);
      std::abort();
    }
#ifndef USE_SUBSET_BARRIER
    std::string const shm_name =
        shm_name_for_barrier(my_ip, cfg_.use_normal_mode, cfg_.thread_idx);
    ctx_.lb = map_local_barrier_shm(shm_name, &ctx_.lb_owner);
    if (!ctx_.lb) {
      fprintf(stderr, "Failed to map local barrier shm: %s\n",
              shm_name.c_str());
      std::abort();
    }
    if (ctx_.lb_owner) {
      ctx_.lb->full_mask = (ctx_.num_local_ranks >= 64)
                               ? ~0ULL
                               : ((1ULL << ctx_.num_local_ranks) - 1ULL);
      for (int i = 0; i < ctx_.num_local_ranks; ++i) {
        ctx_.lb->arrive_seq[i].store(0, std::memory_order_relaxed);
        ctx_.lb->release_seq[i].store(0, std::memory_order_relaxed);
      }
    } else {
      while (ctx_.lb->full_mask == 0ULL) cpu_relax();
    }
#endif
  }

#ifdef USE_MSCCLPP_FIFO_BACKEND
  fifo_seq_.assign(cfg_.d2h_queues.size(), 0);
  fifo_pending_.assign(cfg_.d2h_queues.size(),
                       std::deque<std::pair<uint64_t, size_t>>{});
  fifo_pending_dst_.assign(cfg_.d2h_queues.size(), std::deque<int>{});
  dst_pending_.assign(256, 0);  // TransferCmd::dst_rank is a uint8_t
#endif
}

void Proxy::init_sender() {
  init_common();
  assert(cfg_.rank == 0);
  auto& ctx_ptr = ctxs_for_all_ranks_[1];
#ifndef EFA
  local_post_ack_buf(*ctx_ptr, kSenderAckQueueDepth);
#else
  // EFA: posted once on the shared recv_ack_qp in init_common.
  (void)ctx_ptr;
#endif
}

void Proxy::init_remote() {
  init_common();
  assert(cfg_.rank == 1);
  auto& ctx_ptr = ctxs_for_all_ranks_[0];
#ifndef EFA
  local_post_ack_buf(*ctx_ptr, kSenderAckQueueDepth);
#endif
  if (!ack_send_buf_) {
    ack_send_buf_ = static_cast<uint64_t*>(
        alloc_ibv_fork_safe_host_buf(sizeof(uint64_t) * RECEIVER_BATCH_SIZE));
    if (!ack_send_buf_) {
      fprintf(stderr, "alloc_ibv_fork_safe_host_buf failed for ack_send_buf\n");
      std::abort();
    }
  }
  remote_reg_ack_buf(ctx_ptr->pd, ack_send_buf_, ring.ack_mr);
  ring.ack_qp = ctx_ptr->ack_qp;
#ifndef EFA
  post_receive_buffer_for_imm(*ctx_ptr);
#endif
}

void Proxy::run_sender() {
  if (use_cxi_transport()) {
    throw std::runtime_error(
        "CXI transport currently requires Proxy::run_dual");
  }
  printf("CPU sender thread %d started\n", cfg_.thread_idx);
  init_sender();
  size_t seen = 0;
  uint64_t my_tail = 0;
  while (ctx_.progress_run.load(std::memory_order_acquire)) {
    local_poll_completions(ctx_, acked_wrs_, cfg_.thread_idx, ctx_by_tag_);
    notify_gpu_completion(my_tail);
    post_gpu_command(my_tail, seen);
  }
}

void Proxy::run_remote() {
  if (use_cxi_transport()) {
    throw std::runtime_error(
        "CXI transport currently requires Proxy::run_dual");
  }
  printf("Remote CPU thread %d started\n", cfg_.thread_idx);
  init_remote();
  std::set<PendingUpdate> pending_atomic_updates;
  while (ctx_.progress_run.load(std::memory_order_acquire)) {
    remote_poll_completions(ctx_, cfg_.thread_idx, ring, ctx_by_tag_,
                            atomic_buffer_ptr_, cfg_.num_ranks,
                            cfg_.num_experts, pending_atomic_updates, cfg_.rank,
                            cfg_.num_nodes, cfg_.use_normal_mode);
#ifdef USE_RECEIVER_BARRIER
    if (!cfg_.use_normal_mode) {
      apply_pending_updates(ctx_, pending_atomic_updates, atomic_buffer_ptr_,
                            cfg_.num_experts, cfg_.num_ranks);
    }
#endif
  }
}

void Proxy::run_dual() {
  init_common();
  for (int peer = 0; peer < (int)ctxs_for_all_ranks_.size(); ++peer) {
    if (peer == cfg_.rank) continue;
    if (peers_[peer].ip == peers_[cfg_.rank].ip) continue;
    if (!is_normal_mode_remote_peer(cfg_, cfg_.rank, peer)) continue;
    auto& ctx_ptr = ctxs_for_all_ranks_[peer];
    if (!ctx_ptr) continue;
    if (use_cxi_transport()) continue;
#ifndef EFA
    // EFA: posted once on the shared recv_ack_qp in init_common.
    local_post_ack_buf(*ctx_ptr, kSenderAckQueueDepth);
#endif
    if (!ack_send_buf_) {
      ack_send_buf_ = static_cast<uint64_t*>(
          alloc_ibv_fork_safe_host_buf(sizeof(uint64_t) * RECEIVER_BATCH_SIZE));
      if (!ack_send_buf_) {
        fprintf(stderr,
                "alloc_ibv_fork_safe_host_buf failed for ack_send_buf\n");
        std::abort();
      }
    }
    remote_reg_ack_buf(ctx_ptr->pd, ack_send_buf_, ring.ack_mr);
    ring.ack_qp = ctx_ptr->ack_qp;
#ifndef EFA
    post_receive_buffer_for_imm(*ctx_ptr);
#endif
  }
  uint64_t my_tail = 0;
  size_t seen = 0;
  std::set<PendingUpdate> pending_atomic_updates;
  adaptive_sleeper_.update_timer();
  while (ctx_.progress_run.load(std::memory_order_acquire)) {
    adaptive_sleeper_.maybe_sleep(ctx_);

    if (use_cxi_transport()) {
      poll_cxi_completions();
    } else {
      poll_cq_dual(ctx_, acked_wrs_, cfg_.thread_idx, ring, ctx_by_tag_,
                   atomic_buffer_ptr_, cfg_.num_ranks, cfg_.num_experts,
                   pending_atomic_updates, cfg_.rank, cfg_.num_nodes,
                   adaptive_sleeper_, cfg_.use_normal_mode);
    }
    notify_gpu_completion(my_tail);
    post_gpu_command(my_tail, seen);
#ifdef USE_RECEIVER_BARRIER
    if (!cfg_.use_normal_mode) {
      apply_pending_updates(ctx_, pending_atomic_updates, atomic_buffer_ptr_,
                            cfg_.num_experts, cfg_.num_ranks);
    }
#endif

#ifdef USE_SENDER_BARRIER
    if (!cfg_.use_normal_mode) {
      auto postponed_wr_ids = postponed_wr_ids_;
      auto postponed_atomics = postponed_atomics_;
      postponed_wr_ids_.clear();
      postponed_atomics_.clear();
      assert(postponed_wr_ids.size() == postponed_atomics.size());
      assert(postponed_wr_ids_.size() == 0);
      post_gpu_commands_mixed(postponed_wr_ids, postponed_atomics);
    }
#endif

    if (cfg_.use_normal_mode) {
      barrier_check();
    }
  }
}

void Proxy::notify_gpu_completion(uint64_t& my_tail) {
  if (acked_wrs_.empty()) return;

    // Mark all acked command slots in each ring's bitmask
#ifdef USE_MSCCLPP_FIFO_BACKEND
  // FIFO path: pop in order using the pending deque and the completion set.
  for (size_t rb_idx = 0; rb_idx < cfg_.d2h_queues.size(); ++rb_idx) {
    auto* fifo = cfg_.d2h_queues[rb_idx].fifo;
    if (!fifo) continue;
    auto& pend = fifo_pending_[rb_idx];
    while (!pend.empty()) {
      auto [front_wr, front_bytes] = pend.front();
      if (acked_wrs_.find(front_wr) == acked_wrs_.end()) break;
      acked_wrs_.erase(front_wr);  // consume this completion
      pend.pop_front();            // retire pending entry
      auto& pend_dst = fifo_pending_dst_[rb_idx];
      if (pend_dst.front() >= 0) --dst_pending_[pend_dst.front()];
      pend_dst.pop_front();

      if (front_bytes) {
        current_inflight_bytes.fetch_sub(front_bytes,
                                         std::memory_order_release);
      }

      if (ctx_.quiet_wr != -1 && front_wr == (uint64_t)ctx_.quiet_wr) {
        ctx_.quiet_inflight = false;
        ctx_.quiet_wr = -1;
        fifo->pop();
      }

      if (ctx_.barrier_wr != -1 && front_wr == (uint64_t)ctx_.barrier_wr) {
        ctx_.barrier_inflight = false;
        ctx_.barrier_wr = -1;
        fifo->pop();
      }
    }
  }
#else
  for (auto wr_id : acked_wrs_) {
    size_t const rb_idx = (wr_id >> 32) & 0xFFFFFFFF;
    size_t const cmd_idx = wr_id & 0xFFFFFFFF;

    if (rb_idx >= cfg_.d2h_queues.size()) {
      fprintf(stderr, "Invalid rb_idx %zu in acked_wrs_\n", rb_idx);
      continue;
    }

    d2hq::HostD2HHandle* h = &cfg_.d2h_queues[rb_idx];
    h->volatile_clear_cmd_type(cmd_idx);
    h->mark_acked(cmd_idx % h->capacity());
  }
  acked_wrs_.clear();

  // Advance tails for each ring buffer based on contiguous acked bits
  for (size_t rb_idx = 0; rb_idx < cfg_.d2h_queues.size(); ++rb_idx) {
    d2hq::HostD2HHandle* h = &cfg_.d2h_queues[rb_idx];
    ring_tails_[rb_idx] = h->advance_tail_from_mask();
  }
#endif

  adaptive_sleeper_.update_timer();
}

void Proxy::post_gpu_command(uint64_t& my_tail, size_t& seen) {
#ifdef USE_MSCCLPP_FIFO_BACKEND
  // All FIFOs of this thread post on the same QPs per peer, so the per-FIFO
  // in-flight limit alone can overrun a send queue (max_send_wr =
  // kMaxOutstandingSends) when it is raised; ibv_post_send then fails with
  // ENOMEM. Cap the commands pending per destination (this thread's QPs to
  // that peer), in WRs: a command is one WR, or with DMA-BUF up to three
  // (split_for_chunks cuts at a local and at a remote MR chunk boundary), and
  // barrier / ack writes the proxy posts itself are not FIFO commands. A full
  // destination holds back its FIFO (backpressure) without limiting traffic
  // to the other peers.
  constexpr size_t kProxyWrs = 2;
  auto const dst_cap = [this](int dst) -> size_t {
#ifdef USE_DMABUF
    // A transfer splits only where a local or a remote MR chunk ends; with
    // single-chunk MRs on both sides every command is one WR.
    auto const* c = ctxs_for_all_ranks_[dst].get();
    bool const single_chunk =
        c && c->gpu_mr_chunks.size() <= 1 && c->remote_mr_chunks.size() <= 1;
    size_t const wrs_per_cmd = single_chunk ? 1 : 3;
#else
    size_t const wrs_per_cmd = 1;
#endif
    return (kMaxOutstandingSends - kProxyWrs) / wrs_per_cmd;
  };
  // All of this thread's QPs complete into one CQ (kMaxOutstandingSends * 2
  // entries) and every command signals one completion (its last WR), so the
  // thread's total is capped as well, leaving room for the barrier / ack
  // sends and receives that complete into the same CQ.
  size_t const thread_cap =
      kMaxOutstandingSends * 2 - 2 * ctxs_for_all_ranks_.size() - 16;
  size_t thread_pending = 0;
  for (auto const& pend : fifo_pending_) thread_pending += pend.size();
#endif
  // A CXI QUIET read in pass k is acked at the end of pass k+1 (or later) if
  // that pass read every sibling ring until empty; a ring that stops early
  // keeps it pending. Assumes no other producer pushes to these rings while
  // the QUIET is pending.
  bool const check_cxi_quiet = cxi_quiet_pending_;
  size_t const cxi_quiet_rb_idx =
      check_cxi_quiet ? static_cast<size_t>(cxi_quiet_wr_ >> 32) : SIZE_MAX;
  bool cxi_siblings_drained = true;
  // Multi-ring buffer processing: collect commands from all ring buffers
  // Process each ring buffer (similar to test_multi_ring_throughput.cu)
  for (size_t rb_idx = 0; rb_idx < cfg_.d2h_queues.size(); rb_idx++) {
    d2hq::HostD2HHandle* h = &cfg_.d2h_queues[rb_idx];
#ifdef USE_MSCCLPP_FIFO_BACKEND
    assert(h && "h is empty!\n");
    assert(h->fifo && "h->fifo is empty!\n");
    // FIFO path: one trigger == one command. Do NOT pop yet.
    auto* fifo = h->fifo;
    if (!fifo) continue;

    // Available budget for this FIFO, constrainted by the 32bit imm.
    size_t pending = fifo_pending_[rb_idx].size();
    size_t kMaxInflight = cfg_.use_normal_mode ? get_max_inflight_normal()
                                               : get_max_inflight_low_latency();
    size_t budget = (kMaxInflight > pending) ? (kMaxInflight - pending) : 0;
    budget = std::min(budget, thread_cap > thread_pending
                                  ? thread_cap - thread_pending
                                  : size_t{0});
    size_t max_inflight_bytes = get_max_inflight_bytes() / kNumProxyThs;

    // Pop commands from the FIFO until the budget is reached or the max
    // inflight bytes is reached.
    bool ring_drained = false;
    for (size_t take = 0; take < budget; ++take) {
      if (current_inflight_bytes.load(std::memory_order_acquire) >=
          max_inflight_bytes) {
        break;
      }
      auto trig = fifo->poll();
      if (trig.fst == 0) {
        ring_drained = true;
        break;
      }
      adaptive_sleeper_.update_timer();
      TransferCmd cmd = d2hq::decode_from_trigger(trig);

      /* For some reason, this is important for correctness */
      /* It cannot be if (ctx_.barrier_inflight) */
      if (get_base_cmd(cmd.cmd_type) == CmdType::BARRIER &&
          ctx_.barrier_inflight) {
        break;
      }

      if (get_base_cmd(cmd.cmd_type) == CmdType::QUIET && ctx_.quiet_inflight) {
        break;
      }

      int const dst = (get_base_cmd(cmd.cmd_type) == CmdType::BARRIER ||
                       get_base_cmd(cmd.cmd_type) == CmdType::QUIET)
                          ? -1
                          : static_cast<int>(cmd.dst_rank);
      if (dst >= 0 && dst_pending_[dst] >= dst_cap(dst)) break;

      uint64_t unique_wr_id = (static_cast<uint64_t>(rb_idx) << 32) |
                              (fifo_seq_[rb_idx]++ & 0xFFFFFFFFULL);
      wrs_to_post.push_back(unique_wr_id);
      cmds_to_post.push_back(cmd);
      fifo_pending_[rb_idx].push_back(
          std::make_pair(unique_wr_id, static_cast<size_t>(cmd.bytes)));
      fifo_pending_dst_[rb_idx].push_back(dst);
      if (dst >= 0) ++dst_pending_[dst];
      ++thread_pending;
      if (get_base_cmd(cmd.cmd_type) == CmdType::WRITE && cmd.bytes > 0) {
        current_inflight_bytes.fetch_add(static_cast<size_t>(cmd.bytes),
                                         std::memory_order_release);
      }

      if (get_base_cmd(cmd.cmd_type) == CmdType::BARRIER ||
          get_base_cmd(cmd.cmd_type) == CmdType::QUIET) {
        if (get_base_cmd(cmd.cmd_type) == CmdType::BARRIER) {
          assert(!ctx_.barrier_inflight);
          assert(ctx_.barrier_wr == -1);
          ctx_.barrier_inflight = true;
          if (use_cxi_transport()) ctx_.barrier_wr = unique_wr_id;
        } else if (get_base_cmd(cmd.cmd_type) == CmdType::QUIET) {
          assert(!ctx_.quiet_inflight);
          assert(ctx_.quiet_wr == -1);
          ctx_.quiet_inflight = true;
          if (use_cxi_transport()) ctx_.quiet_wr = unique_wr_id;
        }
        break;
      } else {
        // Other operations just pop.
        fifo->pop();
      }
    }

    if (!ring_drained && rb_idx != cxi_quiet_rb_idx) {
      cxi_siblings_drained = false;
    }

#else
    uint64_t& ring_tail = ring_tails_[rb_idx];
    size_t& ring_seen = ring_seen_[rb_idx];

    // Force load head from DRAM (like original code)
    uint64_t cur_head = h->volatile_head();
    if (cur_head == ring_tail) {
      continue;  // No new work in this ring
    }

    // Batch processing for this ring buffer
    size_t batch_size = cur_head - ring_seen;
    if (batch_size == 0) continue;

    // Reserve space for new commands
    size_t current_size = wrs_to_post.size();
    wrs_to_post.reserve(current_size + batch_size);
    cmds_to_post.reserve(current_size + batch_size);

    // Collect batch of commands from this ring buffer
    for (size_t i = ring_seen; i < cur_head; ++i) {
      CmdType cmd = h->volatile_load_cmd_type(i);
      // NOTE(MaoZiming): Non-blocking. prevent local and remote both while
      // loop.
      if (cmd == CmdType::EMPTY) {
        if (rb_idx != cxi_quiet_rb_idx) cxi_siblings_drained = false;
        break;
      }

      TransferCmd& cmd_entry = h->load_cmd_entry(i);
      if (cmd_entry.cmd_type == CmdType::EMPTY) {
        if (rb_idx != cxi_quiet_rb_idx) cxi_siblings_drained = false;
        break;
      }

      if (get_base_cmd(cmd_entry.cmd_type) == CmdType::WRITE ||
          get_base_cmd(cmd_entry.cmd_type) == CmdType::ATOMIC) {
        if (static_cast<int>(cmd_entry.dst_rank) == cfg_.rank) {
          fprintf(stderr,
                  "[ERROR] Local command!, cmd.dst_rank: %d, cfg_.rank: %d, "
                  "cmd_entry.cmd_type: %d, cur_head: %lu, i: %lu\n",
                  cmd_entry.dst_rank, cfg_.rank,
                  static_cast<int>(cmd_entry.cmd_type), cur_head, i);
          cudaDeviceSynchronize();
          std::abort();
        }
        if (peers_[cmd_entry.dst_rank].ip == peers_[cfg_.rank].ip) {
          fprintf(
              stderr,
              "[ERROR] Intra-node command!, cmd.dst_rank: %d, cfg_.rank: %d, "
              "cmd_entry.cmd_type: %d, cur_head: %lu, i: %lu\n",
              cmd_entry.dst_rank, cfg_.rank,
              static_cast<int>(cmd_entry.cmd_type), cur_head, i);
          cudaDeviceSynchronize();
          std::abort();
        }
      }

      // Use a unique ID combining ring buffer index and command index
      uint64_t unique_wr_id = (rb_idx << 32) | i;
      wrs_to_post.push_back(unique_wr_id);
      cmds_to_post.push_back(cmd_entry);
#ifdef MEASURE_PER_VERB_LATENCY
      wr_id_to_start_time_[unique_wr_id] =
          std::chrono::high_resolution_clock::now();
#endif
      ring_seen = i + 1;
    }
#endif
  }

  // Process all collected commands in batch
  if (!wrs_to_post.empty()) {
#ifdef MEASURE_PER_OP_LATENCY
    auto start = std::chrono::high_resolution_clock::now();
#endif
    // Post all commands: writes, atomics, barriers, quiets
    post_gpu_commands_mixed(wrs_to_post, cmds_to_post);
#ifdef MEASURE_PER_OP_LATENCY
    auto end = std::chrono::high_resolution_clock::now();
    total_rdma_write_durations_ +=
        std::chrono::duration_cast<std::chrono::microseconds>(end - start);
#endif
  }

  if (check_cxi_quiet && cxi_siblings_drained) complete_cxi_quiet();

  // This does not deallocate the memory, saving malloc overhead.
  wrs_to_post.clear();
  cmds_to_post.clear();
}

void Proxy::run_local() {
  pin_thread_to_cpu_wrapper();
  printf("Local CPU thread %d started with %zu ring buffers\n", cfg_.thread_idx,
         cfg_.d2h_queues.size());

  if (cfg_.d2h_queues.empty()) {
    printf("Error: No ring buffers available for local mode\n");
    return;
  }

  int total_seen = 0;
  while (true) {
    if (!ctx_.progress_run.load(std::memory_order_acquire)) {
      printf("Local thread %d stopping early at total_seen=%d\n",
             cfg_.thread_idx, total_seen);
      return;
    }

    bool found_work = false;

    // Multi-ring buffer polling (consistent with other modes)
    for (size_t rb_idx = 0; rb_idx < cfg_.d2h_queues.size(); rb_idx++) {
      d2hq::HostD2HHandle* h = &cfg_.d2h_queues[rb_idx];
#ifdef USE_MSCCLPP_FIFO_BACKEND
      auto* fifo = h->fifo;
      if (!fifo) continue;
      auto trig = fifo->poll();
      if (trig.fst != 0) {
        d2hq::decode_from_trigger(trig);
        fifo->pop();
        total_seen++;
        found_work = true;
      }
#else
      uint64_t& ring_tail = ring_tails_[rb_idx];

      // Check for new work in this ring buffer
      uint64_t cur_head = h->volatile_head();
      if (cur_head == ring_tail) {
        continue;  // No new work in this ring
      }

      // Process commands from this ring buffer
      while (ring_tail < cur_head) {
        uint64_t const idx = ring_tail & kQueueMask;
        CmdType cmd;
        auto last_print = std::chrono::steady_clock::now();
        size_t spin_count = 0;
        do {
          cmd = h->volatile_load_cmd_type(idx);
          cpu_relax();

          auto now = std::chrono::steady_clock::now();
          if (now - last_print > std::chrono::seconds(10)) {
            printf(
                "Still waiting at thread %d, ring %zu, total_seen=%d, "
                "spin_count=%zu, ring_tail=%lu, cmd: %d\n",
                cfg_.thread_idx, rb_idx, total_seen, spin_count, ring_tail,
                static_cast<int>(cmd));
            last_print = now;
            spin_count++;
          }

          if (!ctx_.progress_run.load(std::memory_order_acquire)) {
            printf("Local thread %d stopping early at total_seen=%d\n",
                   cfg_.thread_idx, total_seen);
            return;
          }
        } while (cmd == CmdType::EMPTY);

#ifdef DEBUG_PRINT
        printf(
            "Local thread %d, ring %zu, total_seen=%d head=%lu tail=%lu "
            "consuming cmd=%llu\n",
            cfg_.thread_idx, rb_idx, total_seen, h->head, ring_tail,
            static_cast<unsigned long long>(cmd));
#endif

        std::atomic_thread_fence(std::memory_order_acquire);

        // Mark command as processed
        h->volatile_clear_cmd_type(idx);
        ring_tail++;
        h->cpu_volatile_store_tail(ring_tail);
        total_seen++;
        found_work = true;

        // Break to check other ring buffers and progress_run flag
        break;
      }
#endif
    }

    // If no work found across all ring buffers, relax CPU
    if (!found_work) {
      cpu_relax();
    }
  }

  printf("Local thread %d finished %d commands across %zu ring buffers\n",
         cfg_.thread_idx, total_seen, cfg_.d2h_queues.size());
}

CxiTransport* Proxy::cxi_transport_for_rank(int rank) const {
  if (rank < 0 || rank >= static_cast<int>(cxi_transports_by_rank_.size())) {
    return nullptr;
  }
  return cxi_transports_by_rank_[rank].get();
}

uint64_t Proxy::load_cxi_barrier_word_sum(size_t slot) const {
  uint64_t total = 0;
  for (auto const& transport : cxi_transports_by_rank_) {
    if (transport) total += transport->load_barrier_word(slot);
  }
  return total;
}

void Proxy::poll_cxi_completions() {
  if (cxi_outstanding_ops_ == 0) return;
  TransportCompletion completions[kMaxOutstandingSends];
  int const max_poll = static_cast<int>(std::min(
      cxi_outstanding_ops_, static_cast<size_t>(kMaxOutstandingSends)));
  int ne = 0;
  for (auto& transport : cxi_transports_by_rank_) {
    if (!transport || ne >= max_poll) continue;
    int const got = transport->poll(completions + ne, max_poll - ne);
    if (got > 0) ne += got;
  }
  for (int i = 0; i < ne; ++i) {
    if (completions[i].status != 0) {
      throw std::runtime_error("CXI completion returned non-zero status");
    }
#ifdef USE_LIBFABRIC_CXI
    if (completions[i].wr_id != kCxiInternalWrId) {
      acked_wrs_.insert(completions[i].wr_id);
    }
#else
    if (completions[i].wr_id != 0) {
      acked_wrs_.insert(completions[i].wr_id);
    }
#endif
  }
  if (static_cast<size_t>(ne) > cxi_outstanding_ops_) {
    throw std::runtime_error("CXI completion count exceeded outstanding ops");
  }
  cxi_outstanding_ops_ -= static_cast<size_t>(ne);
  if (ne > 0) adaptive_sleeper_.update_timer();
}

void Proxy::complete_cxi_quiet() {
  while (cxi_outstanding_ops_ > 0) {
    poll_cxi_completions();
    if (cxi_outstanding_ops_ > 0) cpu_relax();
  }
  acked_wrs_.insert(cxi_quiet_wr_);
  cxi_quiet_pending_ = false;
}

void Proxy::post_cxi_commands(std::vector<uint64_t> const& wrs_to_post,
                              std::vector<TransferCmd> const& cmds_to_post) {
  if (!cxi_transport_) {
    throw std::runtime_error("CXI transport has not been initialized");
  }
  if (wrs_to_post.size() != cmds_to_post.size()) {
    throw std::runtime_error("CXI command/wr_id size mismatch");
  }

  for (size_t i = 0; i < cmds_to_post.size(); ++i) {
    auto const& cmd = cmds_to_post[i];
    int const dst_rank = static_cast<int>(cmd.dst_rank);
    CxiTransport* transport = cxi_transport_for_rank(dst_rank);
    switch (get_base_cmd(cmd.cmd_type)) {
      case CmdType::WRITE: {
        if (!transport) {
          throw std::runtime_error(
              "CXI destination transport is not initialized");
        }
        bool const low_latency = !cfg_.use_normal_mode;
        uint64_t const local_offset =
            decode_write_offset(cmd.req_lptr, low_latency);
        uint64_t const remote_offset =
            decode_write_offset(cmd.req_rptr, low_latency);
        bool const has_signaling_atomic =
            cfg_.use_normal_mode && cmd.atomic_offset > 0 && cmd.atomic_val > 0;
        transport->post_write(
            dst_rank, has_signaling_atomic ? kCxiInternalWrId : wrs_to_post[i],
            local_offset, remote_offset, cmd.bytes, low_latency);
        ++cxi_outstanding_ops_;

        if (has_signaling_atomic) {
          transport->post_atomic_add(
              dst_rank, wrs_to_post[i], cmd.atomic_offset,
              static_cast<int64_t>(cmd.atomic_val), /*fence=*/true);
          ++cxi_outstanding_ops_;
        }
        break;
      }
      case CmdType::ATOMIC: {
        if (!transport) {
          throw std::runtime_error(
              "CXI destination transport is not initialized");
        }
        int v = static_cast<int>(cmd.value);
        if (v == kLargeAtomicValue) v = kMaxSendAtomicValue;
        if (get_is_combine(cmd.cmd_type)) v = 1;
        transport->post_atomic_add(
            dst_rank, wrs_to_post[i], cmd.req_rptr,
            static_cast<int64_t>(static_cast<int32_t>(v)), /*fence=*/true);
        ++cxi_outstanding_ops_;
        break;
      }
      case CmdType::QUIET:
        // Do not drain here: commands of sibling rings that this batch holds
        // after the QUIET, or that are not read yet, would not be covered.
        // post_gpu_command() completes the QUIET after a full pass.
        if (cxi_quiet_pending_) {
          throw std::runtime_error("CXI QUIET posted while one is pending");
        }
        cxi_quiet_pending_ = true;
        cxi_quiet_wr_ = wrs_to_post[i];
        break;
      case CmdType::BARRIER:
        send_barrier(wrs_to_post[i]);
        break;
      default:
        throw std::runtime_error("Unknown CXI command type");
    }
  }
}

void Proxy::post_gpu_commands_mixed(
    std::vector<uint64_t> const& wrs_to_post,
    std::vector<TransferCmd> const& cmds_to_post) {
  if (use_cxi_transport()) {
    post_cxi_commands(wrs_to_post, cmds_to_post);
    return;
  }

  // Separate atomic operations from regular RDMA writes
  std::vector<uint64_t> rdma_wrs, atomic_wrs, quiet_wrs, barrier_wrs;
  std::vector<TransferCmd> rdma_cmds, atomic_cmds, quiet_cmds, barrier_cmds;

  for (size_t i = 0; i < cmds_to_post.size(); ++i) {
    switch (get_base_cmd(cmds_to_post[i].cmd_type)) {
      case (CmdType::ATOMIC): {
#ifdef USE_SENDER_BARRIER
        if (!cfg_.use_normal_mode) {
          int value = cmds_to_post[i].value;
          uint32_t offset = static_cast<int64_t>(cmds_to_post[i].req_rptr);
          uint32_t new_offset =
              offset - get_low_latency(cmds_to_post[i].cmd_type) *
                           align<size_t>(cfg_.num_experts * sizeof(int), 128);
          size_t new_index = new_offset / sizeof(int);
          int expected_value;
          int expert_idx;

          if (get_is_combine(cmds_to_post[i].cmd_type)) {
            expert_idx = new_index;
            expected_value = ctx_.combine_sent_counter.Get(
                {get_low_latency(cmds_to_post[i].cmd_type), expert_idx,
                 cmds_to_post[i].dst_rank});
          } else {
            expert_idx = new_index / cfg_.num_ranks;
            expected_value = ctx_.dispatch_sent_counter.Get(
                {get_low_latency(cmds_to_post[i].cmd_type), expert_idx,
                 cmds_to_post[i].dst_rank});
            value = -value - 1;
          }
          if (value != expected_value) {
            postponed_atomics_.push_back(cmds_to_post[i]);
            postponed_wr_ids_.push_back(wrs_to_post[i]);
            assert(postponed_atomics_.size() == postponed_wr_ids_.size());
            continue;
          }
        }
#endif

        atomic_wrs.push_back(wrs_to_post[i]);
        atomic_cmds.push_back(cmds_to_post[i]);

#ifdef USE_SENDER_BARRIER
        if (!cfg_.use_normal_mode) {
          uint32_t offset = static_cast<int64_t>(cmds_to_post[i].req_rptr);
          uint32_t new_offset =
              offset - get_low_latency(cmds_to_post[i].cmd_type) *
                           align<size_t>(cfg_.num_experts * sizeof(int), 128);
          size_t new_index = new_offset / sizeof(int);
          int expert_idx;
          if (get_is_combine(cmds_to_post[i].cmd_type)) {
            expert_idx = new_index;
            ctx_.combine_sent_counter.Reset(
                {get_low_latency(cmds_to_post[i].cmd_type), expert_idx,
                 cmds_to_post[i].dst_rank});
          } else {
            expert_idx = new_index / cfg_.num_ranks;
            ctx_.dispatch_sent_counter.Reset(
                {get_low_latency(cmds_to_post[i].cmd_type), expert_idx,
                 cmds_to_post[i].dst_rank});
          }
        }
#endif
        break;
      }
      case (CmdType::WRITE): {
        rdma_wrs.push_back(wrs_to_post[i]);
        rdma_cmds.push_back(cmds_to_post[i]);
        break;
      }
      case (CmdType::QUIET): {
        quiet_cmds.push_back(cmds_to_post[i]);
        quiet_wrs.push_back(wrs_to_post[i]);
        break;
      }
      case (CmdType::BARRIER): {
        barrier_cmds.push_back(cmds_to_post[i]);
        barrier_wrs.push_back(wrs_to_post[i]);
        break;
      }
      default: {
        fprintf(stderr, "Error: Unknown command type %d\n",
                static_cast<int>(cmds_to_post[i].cmd_type));
        std::abort();
      }
    }
  }
  if (rdma_wrs.size() + atomic_wrs.size() + barrier_cmds.size() +
          quiet_cmds.size() ==
      0) {
    return;
  }
  // Handle regular RDMA writes
  if (!rdma_wrs.empty()) {
    post_rdma_async_batched(ctx_, cfg_.gpu_buffer, rdma_wrs.size(), rdma_wrs,
                            rdma_cmds, ctxs_for_all_ranks_, cfg_.rank,
                            cfg_.thread_idx, cfg_.use_normal_mode);
    rdma_wrs.clear();
    rdma_cmds.clear();
  }

  if (!atomic_wrs.empty()) {
    post_atomic_operations(ctx_, atomic_wrs, atomic_cmds, ctxs_for_all_ranks_,
                           cfg_.rank, cfg_.thread_idx, acked_wrs_,
                           cfg_.use_normal_mode);
    atomic_wrs.clear();
    atomic_cmds.clear();
  }

  if (!barrier_cmds.empty()) {
#ifdef USE_MSCCLPP_FIFO_BACKEND
    assert(barrier_wrs.size() == 1 && ctx_.barrier_wr == -1);
#endif
    assert(quiet_wrs.empty() && "quiet_wrs should be empty");
    send_barrier(barrier_wrs[0]);
    barrier_wrs.clear();
    barrier_cmds.clear();
  }

  if (!quiet_cmds.empty()) {
#ifdef USE_MSCCLPP_FIFO_BACKEND
    assert(quiet_wrs.size() == 1 && ctx_.quiet_wr == -1);
#endif
    ctx_.quiet_wr = quiet_wrs[0];
    quiet(quiet_wrs, quiet_cmds);
    quiet_wrs.clear();
    quiet_cmds.clear();
  }
}

void Proxy::quiet_cq() {
  auto outstanding_batches = [&]() -> size_t { return 0; };
  constexpr int kConsecutiveEmptyToExit = 3;
  int empty_iters = 0;
  ibv_wc wc[kMaxOutstandingSends];
  using clock = std::chrono::steady_clock;
  auto last_log = clock::now();
  std::set<PendingUpdate> pending_atomic_updates;
  for (;;) {
    int ne = poll_cq_once(get_cq(ctx_), wc, kMaxOutstandingSends);
    if (ne > 0) {
      empty_iters = 0;
      local_process_completions(ctx_, acked_wrs_, cfg_.thread_idx, wc, ne,
                                ctx_by_tag_);
      remote_process_completions(
          ctx_, cfg_.thread_idx, ring, ne, wc, ctx_by_tag_, atomic_buffer_ptr_,
          cfg_.num_ranks, cfg_.num_experts, pending_atomic_updates, cfg_.rank,
          cfg_.num_nodes, cfg_.use_normal_mode);
#ifdef USE_RECEIVER_BARRIER
      if (!cfg_.use_normal_mode) {
        apply_pending_updates(ctx_, pending_atomic_updates, atomic_buffer_ptr_,
                              cfg_.num_experts, cfg_.num_ranks);
      }
#endif
    } else {
      ++empty_iters;
    }
    if (outstanding_batches() == 0 && empty_iters >= kConsecutiveEmptyToExit) {
      break;
    }
    auto now = clock::now();
    if (now - last_log > std::chrono::milliseconds(1000)) {
      fprintf(stderr, "[quiet] polling... outstanding=%zu\n",
              outstanding_batches());
      last_log = now;
    }
  }
}

void Proxy::quiet(std::vector<uint64_t> wrs, std::vector<TransferCmd> cmds) {
  assert(cmds.size() == 1 && "quiet size must be 1");
  quiet_cq();
  acked_wrs_.insert(wrs[0]);
}

void Proxy::destroy() {
  // Main scratch is borrowed. Its owner frees it after all users finish.
  if (cxi_transport_) {
    for (auto& transport : cxi_transports_by_rank_) {
      if (transport) transport->destroy();
    }
    cxi_transports_by_rank_.clear();
    cxi_transport_ = nullptr;

    acked_wrs_.clear();
    wr_id_to_start_time_.clear();
    ctxs_for_all_ranks_.clear();
    ctx_by_tag_.clear();
    local_infos_.clear();
    remote_infos_.clear();
#ifndef USE_SUBSET_BARRIER
    if (ctx_.lb) {
      std::string const my_ip = (cfg_.rank < static_cast<int>(peers_.size()))
                                    ? peers_[cfg_.rank].ip
                                    : "";
      std::string const shm_name =
          shm_name_for_barrier(my_ip, cfg_.use_normal_mode, cfg_.thread_idx);
      unmap_local_barrier_shm(shm_name, ctx_.lb, ctx_.lb_owner);
      ctx_.lb = nullptr;
      ctx_.lb_owner = false;
    }
#endif
    return;
  }

  for (auto& ctx_ptr : ctxs_for_all_ranks_) {
    if (!ctx_ptr) continue;
    if (ctx_ptr->qps_are_shared) continue;  // owned by ctx_ (EFA)
    qp_to_error(ctx_ptr->qp);
    qp_to_error(ctx_ptr->ack_qp);
    qp_to_error(ctx_ptr->recv_ack_qp);
    for (auto* q : ctx_ptr->data_qps_by_channel) {
      if (q) qp_to_error(q);
    }
  }
#ifdef EFA
  // Shared SRD QPs live on ctx_; transition before draining the CQ.
  qp_to_error(ctx_.qp);
  qp_to_error(ctx_.ack_qp);
  qp_to_error(ctx_.recv_ack_qp);
  for (auto* q : ctx_.data_qps_by_channel) {
    if (q) qp_to_error(q);
  }
#endif

  for (auto& ctx_ptr : ctxs_for_all_ranks_) {
    if (!ctx_ptr) continue;
  }
  if (get_cq(ctx_)) drain_cq(get_cq(ctx_));

  for (auto& ctx_ptr : ctxs_for_all_ranks_) {
    if (!ctx_ptr) continue;
    if (ctx_ptr->qps_are_shared) {
      // Drop aliases; ctx_ destroys these below.
      ctx_ptr->qp = nullptr;
      ctx_ptr->ack_qp = nullptr;
      ctx_ptr->recv_ack_qp = nullptr;
      ctx_ptr->data_qps_by_channel.clear();
      continue;
    }
    if (ctx_ptr->qp) {
      ibv_destroy_qp(ctx_ptr->qp);
      ctx_ptr->qp = nullptr;
    }
    for (auto*& q : ctx_ptr->data_qps_by_channel) {
      if (q) {
        ibv_destroy_qp(q);
        q = nullptr;
      }
    }
    ctx_ptr->data_qps_by_channel.clear();
    if (ctx_ptr->ack_qp) {
      ibv_destroy_qp(ctx_ptr->ack_qp);
      ctx_ptr->ack_qp = nullptr;
    }
    if (ctx_ptr->recv_ack_qp) {
      ibv_destroy_qp(ctx_ptr->recv_ack_qp);
      ctx_ptr->recv_ack_qp = nullptr;
    }
  }
#ifdef EFA
  // Destroy the shared SRD QPs owned by ctx_.
  if (ctx_.qp) {
    ibv_destroy_qp(ctx_.qp);
    ctx_.qp = nullptr;
  }
  for (auto*& q : ctx_.data_qps_by_channel) {
    if (q) {
      ibv_destroy_qp(q);
      q = nullptr;
    }
  }
  ctx_.data_qps_by_channel.clear();
  if (ctx_.ack_qp) {
    ibv_destroy_qp(ctx_.ack_qp);
    ctx_.ack_qp = nullptr;
  }
  if (ctx_.recv_ack_qp) {
    ibv_destroy_qp(ctx_.recv_ack_qp);
    ctx_.recv_ack_qp = nullptr;
  }
#endif
  ring.ack_qp = nullptr;

  for (auto& ctx_ptr : ctxs_for_all_ranks_) {
    if (!ctx_ptr) continue;
  }
  if (get_cq(ctx_)) drain_cq(get_cq(ctx_));

  for (auto& ctx_ptr : ctxs_for_all_ranks_) {
    if (!ctx_ptr) continue;
  }
  if (ctx_.cq_ex) {
    ibv_destroy_cq(ibv_cq_ex_to_cq(ctx_.cq_ex));
    ctx_.cq_ex = nullptr;
  } else if (ctx_.cq) {
    ibv_destroy_cq(ctx_.cq);
    ctx_.cq = nullptr;
  }

  // Destroy Address Handles before PD/context so the driver does not warn
  // "context freed with active resources"
  for (auto& ctx_ptr : ctxs_for_all_ranks_) {
    if (!ctx_ptr) continue;
    if (ctx_ptr->dst_ah) {
      ibv_destroy_ah(ctx_ptr->dst_ah);
      ctx_ptr->dst_ah = nullptr;
    }
  }

  auto dereg = [&](ibv_mr*& mr) {
    if (!mr) return;
    for (int i = 0; i < 5; ++i) {
      int ret = ibv_dereg_mr(mr);
      if (ret == 0) {
        mr = nullptr;
        return;
      }
      fprintf(stderr, "[destroy] ibv_dereg_mr ret=%d (%s), attempt=%d\n", ret,
              strerror(ret), i + 1);
      std::this_thread::sleep_for(std::chrono::milliseconds(2 << i));
    }
  };
  // Deregister per-peer MRs before shared ones
  for (auto& ctx_ptr : ctxs_for_all_ranks_) {
    if (!ctx_ptr) continue;
    dereg(ctx_ptr->ack_recv_mr);
    if (!ctx_ptr->qps_are_shared && !ctx_ptr->ack_recv_mr &&
        ctx_ptr->ack_recv_buf) {
      free(ctx_ptr->ack_recv_buf);
      ctx_ptr->ack_recv_buf = nullptr;
    }
    ctx_ptr->atomic_old_values_buf = nullptr;
    ctx_ptr->atomic_old_values_mr = nullptr;
  }
#ifdef EFA
  // Shared recv_ack_qp's recv MR lives on ctx_.
  dereg(ctx_.ack_recv_mr);
#endif
  if (!ctx_.qps_are_shared && !ctx_.ack_recv_mr && ctx_.ack_recv_buf) {
    free(ctx_.ack_recv_buf);
    ctx_.ack_recv_buf = nullptr;
  }
  dereg(ring.ack_mr);
  dereg(ctx_.atomic_old_values_mr);
  dereg(ctx_.atomic_buffer_mr);

#ifdef USE_DMABUF
  // If context/pd/mr are shared with other proxy threads (USE_DMABUF path),
  // release our reference.  If we're not the last holder, this nulls the
  // pointers so the dereg/dealloc/close below become no-ops.
  release_shared_rdma_resources(ctx_, cfg_.gpu_buffer);
#endif

  // Deregister all GPU buffer MR chunks (or the single MR).
#ifdef USE_DMABUF
  if (!ctx_.gpu_mr_chunks.empty()) {
    for (auto& c : ctx_.gpu_mr_chunks) dereg(c.mr);
    ctx_.gpu_mr_chunks.clear();
    ctx_.mr = nullptr;  // already deregistered as part of chunks
  } else {
    dereg(ctx_.mr);
  }
#else
  dereg(ctx_.mr);
#endif

  if (!ring.ack_mr && ack_send_buf_) {
    free(ack_send_buf_);
    ack_send_buf_ = nullptr;
  }
  if (!ctx_.atomic_old_values_mr && ctx_.atomic_old_values_buf) {
    free(ctx_.atomic_old_values_buf);
    ctx_.atomic_old_values_buf = nullptr;
  }

  if (ctx_.pd) {
    ibv_dealloc_pd(ctx_.pd);
    ctx_.pd = nullptr;
  }
  if (ctx_.context) {
    ibv_close_device(ctx_.context);
    ctx_.context = nullptr;
  }
#ifndef USE_SUBSET_BARRIER
  std::string const my_ip =
      (cfg_.rank < (int)peers_.size()) ? peers_[cfg_.rank].ip : "";
  std::string const shm_name =
      shm_name_for_barrier(my_ip, cfg_.use_normal_mode, cfg_.thread_idx);
  unmap_local_barrier_shm(shm_name, ctx_.lb, ctx_.lb_owner);
  ctx_.lb = nullptr;
  ctx_.lb_owner = false;
#endif

  acked_wrs_.clear();
  wr_id_to_start_time_.clear();
  ctxs_for_all_ranks_.clear();
  ctx_by_tag_.clear();
  local_infos_.clear();
  remote_infos_.clear();
}

void Proxy::post_barrier_msg(int dst_rank, bool ack, uint64_t seq) {
  ProxyCtx* ctx = ctxs_for_all_ranks_[dst_rank].get();
  if (!ctx || !ctx->qp || !ctx->mr) {
    fprintf(stderr, "barrier_msg: bad ctx for dst=%d\n", dst_rank);
    std::abort();
  }
  uint32_t imm = BarrierImm::Pack(ack, (uint32_t)seq, (uint8_t)cfg_.rank);
#ifdef EFA
  auto* qpx = (struct ibv_qp_ex*)ctx->qp;
  int barrier_seq = 0;
  ibv_wr_start(qpx);
  qpx->wr_id = kBarrierWrTag | (barrier_seq & kBarrierMask);
  qpx->comp_mask = 0;
  qpx->wr_flags = IBV_SEND_SIGNALED;
  // zero-length RDMA write with imm
  ibv_wr_rdma_write_imm(qpx, ctx->remote_rkey, ctx->remote_addr, htonl(imm));
  ibv_wr_set_ud_addr(qpx, ctx->dst_ah, ctx->dst_qpn, QKEY);
  ibv_wr_set_sge(qpx, ctx->mr->lkey, (uintptr_t)ctx->mr->addr, 0);
  int ret = ibv_wr_complete(qpx);
  if (ret) {
    fprintf(stderr, "post_barrier_msg (EFA) failed: %s (%d)\n", strerror(ret),
            ret);
    std::abort();
  }
#else
  ibv_sge sge{};
  sge.addr = (uintptr_t)ctx->mr->addr;
  sge.length = 0;
  sge.lkey = ctx->mr->lkey;

  ibv_send_wr wr{};
  int barrier_seq = 0;
  wr.wr_id = kBarrierWrTag | (barrier_seq & kBarrierMask);
  wr.sg_list = &sge;
  wr.num_sge = 1;
  wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
  wr.send_flags = IBV_SEND_SIGNALED;
  wr.imm_data = htonl(imm);
  wr.wr.rdma.remote_addr = ctx->remote_addr;
  wr.wr.rdma.rkey = ctx->remote_rkey;

  ibv_send_wr* bad = nullptr;
  int ret = ibv_post_send(ctx->qp, &wr, &bad);
  if (ret) {
    fprintf(stderr, "post_barrier_msg failed: %s (%d)\n", strerror(ret), ret);
    if (bad)
      fprintf(stderr, "  bad wr_id=%llu\n", (unsigned long long)bad->wr_id);
    std::abort();
  }
#endif
}

void Proxy::send_barrier(uint64_t wr) {
#ifndef USE_MSCCLPP_FIFO_BACKEND
  assert(!ctx_.barrier_inflight && "only one barrier at a time");
  ctx_.barrier_inflight = true;
#endif
  if (ctx_.barrier_wr == -1) {
    ctx_.barrier_wr = wr;
  } else {
    assert(use_cxi_transport() && static_cast<uint64_t>(ctx_.barrier_wr) == wr);
  }
  if (use_cxi_transport()) {
    ++ctx_.barrier_seq;
    if (ctx_.barrier_seq == 0) {
      throw std::runtime_error("CXI barrier sequence wrapped");
    }
  } else {
    ctx_.barrier_seq = (ctx_.barrier_seq + 1) & BarrierImm::kSeqMask;
  }

  if (cfg_.rank == ctx_.node_leader_rank) {
    if (ctx_.barrier_arrived.size() != static_cast<size_t>(cfg_.num_nodes)) {
      ctx_.barrier_arrived.assign(cfg_.num_nodes, 0);
      ctx_.barrier_arrival_count = 0;
    }
  }
#ifndef USE_SUBSET_BARRIER
  auto* lb = ctx_.lb;
  lb->seq.store(ctx_.barrier_seq, std::memory_order_release);
  lb->arrive_seq[ctx_.local_rank].store((uint32_t)ctx_.barrier_seq,
                                        std::memory_order_release);

  uint64_t bit = (1ULL << (uint64_t)ctx_.local_rank);
  lb->arrived_mask.fetch_or(bit, std::memory_order_acq_rel);
#endif
}

#ifdef USE_SUBSET_BARRIER
void Proxy::barrier_check() {
  if (!ctx_.barrier_inflight) return;

  uint64_t const seq = ctx_.barrier_seq;
  // Node leader aggregates local arrivals
  static thread_local uint64_t last_sent_seq = 0;
  if (last_sent_seq != seq) {
    last_sent_seq = seq;
    if (cfg_.node_idx == 0) {
      // Global leader: mark self-arrival; remote arrivals will come via
      // your existing CQ handler.
      if (ctx_.barrier_arrived.empty()) {
        ctx_.barrier_arrived.assign(ctxs_for_all_ranks_.size(), 0);
        ctx_.barrier_arrival_count = 0;
      }
      if (!ctx_.barrier_arrived[0]) {
        ctx_.barrier_arrived[0] = 1;
        ++ctx_.barrier_arrival_count;
      }
    } else {
      int rank = cfg_.rank - cfg_.node_idx * MAX_NUM_GPUS;
      if (rank < 0 || rank >= MAX_NUM_GPUS) {
        printf("rank: %d, node_idx: %d invalid for barrier\n", cfg_.rank,
               cfg_.node_idx);
      }
      assert(rank >= 0 && rank < MAX_NUM_GPUS);
      post_barrier_msg(/*dst=*/rank,
                       /*ack=*/false, seq);
    }
  }

  if (cfg_.node_idx == 0) {
    if (ctx_.barrier_arrival_count == cfg_.num_nodes) {
      std::unordered_map<std::string, int> leader_for_ip;
      for (int r = 0; r < (int)peers_.size(); ++r) {
        if (r >= MAX_NUM_GPUS && (r - cfg_.rank) % MAX_NUM_GPUS == 0) {
          leader_for_ip[peers_[r].ip] = r;
        }
      }
      for (auto const& kv : leader_for_ip) {
        std::string const& ip = kv.first;
        int leader_r = kv.second;
        if (ip == peers_[0].ip) continue;
        post_barrier_msg(leader_r, true, seq);
      }
      ctx_.barrier_arrived.clear();
      ctx_.barrier_arrival_count = 0;

      acked_wrs_.insert(ctx_.barrier_wr);
#ifndef USE_MSCCLPP_FIFO_BACKEND
      ctx_.barrier_inflight = false;
      ctx_.barrier_wr = -1;
#endif
      return;
    }
  }

  // When global release comes back (CQ handler should set these):
  // NOTE: BarrierImm is 21 bits, so we must mask the local seq.
  if (ctx_.barrier_released && ctx_.barrier_release_seq == seq) {
    // Reset local mask for next barrier and consume the global release
    ctx_.barrier_released = false;

    // Complete WR
    acked_wrs_.insert(ctx_.barrier_wr);
#ifndef USE_MSCCLPP_FIFO_BACKEND
    ctx_.barrier_inflight = false;
    ctx_.barrier_wr = -1;
#endif
  }
}
#else

void Proxy::barrier_check() {
  if (!ctx_.barrier_inflight) return;

  if (use_cxi_transport()) {
    constexpr size_t kArrivalSlot = 0;
    constexpr size_t kReleaseSlot = 1;
    uint64_t const seq = ctx_.barrier_seq;
    auto* lb = ctx_.lb;

    if (cfg_.rank == ctx_.node_leader_rank) {
      bool all_local_arrived = true;
      for (int lr = 0; lr < ctx_.num_local_ranks; ++lr) {
        uint32_t seen = lb->arrive_seq[lr].load(std::memory_order_acquire);
        if (seen != static_cast<uint32_t>(seq)) {
          all_local_arrived = false;
          break;
        }
      }
      if (!all_local_arrived) return;

      static thread_local uint64_t last_sent_seq = 0;
      if (last_sent_seq != seq) {
        last_sent_seq = seq;
        if (cfg_.rank != 0) {
          CxiTransport* transport = cxi_transport_for_rank(0);
          if (!transport) {
            throw std::runtime_error("CXI barrier transport to rank 0 missing");
          }
          transport->post_barrier_atomic_add(
              /*dst_rank=*/0, kCxiInternalWrId, kArrivalSlot, 1);
          ++cxi_outstanding_ops_;
        }
      }

      if (cfg_.rank == 0) {
        uint64_t const expected_arrivals =
            seq * static_cast<uint64_t>(std::max(0, cfg_.num_nodes - 1));
        if (load_cxi_barrier_word_sum(kArrivalSlot) < expected_arrivals) {
          return;
        }

        int const ranks_per_node = ranks_per_node_for_proxy(cfg_);
        for (int r = ranks_per_node; r < static_cast<int>(peers_.size());
             r += ranks_per_node) {
          CxiTransport* transport = cxi_transport_for_rank(r);
          if (!transport) {
            throw std::runtime_error("CXI barrier release transport missing");
          }
          transport->post_barrier_atomic_add(r, kCxiInternalWrId, kReleaseSlot,
                                             1);
          ++cxi_outstanding_ops_;
        }
        for (int lr = 0; lr < ctx_.num_local_ranks; ++lr) {
          lb->release_seq[lr].store(seq, std::memory_order_release);
        }

        acked_wrs_.insert(ctx_.barrier_wr);
#ifndef USE_MSCCLPP_FIFO_BACKEND
        ctx_.barrier_inflight = false;
        ctx_.barrier_wr = -1;
#endif
        return;
      }

      if (load_cxi_barrier_word_sum(kReleaseSlot) < seq) return;
      for (int lr = 0; lr < ctx_.num_local_ranks; ++lr) {
        lb->release_seq[lr].store(seq, std::memory_order_release);
      }
      acked_wrs_.insert(ctx_.barrier_wr);
#ifndef USE_MSCCLPP_FIFO_BACKEND
      ctx_.barrier_inflight = false;
      ctx_.barrier_wr = -1;
#endif
      return;
    }

    if (lb->release_seq[ctx_.local_rank].load(std::memory_order_acquire) ==
        seq) {
      acked_wrs_.insert(ctx_.barrier_wr);
#ifndef USE_MSCCLPP_FIFO_BACKEND
      ctx_.barrier_inflight = false;
      ctx_.barrier_wr = -1;
#endif
    }
    return;
  }

  auto* lb = ctx_.lb;
  uint64_t const seq = ctx_.barrier_seq;

  // Node leader aggregates local arrivals
  if (cfg_.rank == ctx_.node_leader_rank) {
    bool all_local_arrived = true;
    for (int lr = 0; lr < ctx_.num_local_ranks; ++lr) {
      uint32_t seen = lb->arrive_seq[lr].load(std::memory_order_acquire);
      if ((uint32_t)seen != seq) {
        all_local_arrived = false;
        break;
      }
    }
    if (all_local_arrived) {
      static thread_local uint64_t last_sent_seq = 0;
      if (last_sent_seq != seq) {
        last_sent_seq = seq;
        if (cfg_.rank == 0) {
          // Global leader: mark self-arrival; remote arrivals will come via
          // your existing CQ handler.
          if (ctx_.barrier_arrived.empty()) {
            ctx_.barrier_arrived.assign(ctxs_for_all_ranks_.size(), 0);
            ctx_.barrier_arrival_count = 0;
          }
          if (!ctx_.barrier_arrived[0]) {
            ctx_.barrier_arrived[0] = 1;
            ++ctx_.barrier_arrival_count;
          }
        } else {
          post_barrier_msg(/*dst=*/0, /*ack=*/false, seq);
        }
      }

      if (cfg_.rank == 0) {
        if (ctx_.barrier_arrival_count == cfg_.num_nodes) {
          std::unordered_map<std::string, int> leader_for_ip;
          for (int r = 0; r < (int)peers_.size(); ++r) {
            auto it = leader_for_ip.find(peers_[r].ip);
            if (it == leader_for_ip.end() || r < it->second) {
              assert(r % ranks_per_node_for_proxy(cfg_) == 0);
              leader_for_ip[peers_[r].ip] = r;
            }
          }
          for (auto const& kv : leader_for_ip) {
            std::string const& ip = kv.first;
            int leader_r = kv.second;
            if (ip == peers_[0].ip) continue;
            post_barrier_msg(leader_r, true, seq);
          }

          for (int lr = 0; lr < ctx_.num_local_ranks; ++lr) {
            lb->release_seq[lr].store(seq, std::memory_order_release);
          }
          ctx_.barrier_arrived.clear();
          ctx_.barrier_arrival_count = 0;

          acked_wrs_.insert(ctx_.barrier_wr);
#ifndef USE_MSCCLPP_FIFO_BACKEND
          ctx_.barrier_inflight = false;
          ctx_.barrier_wr = -1;
#endif
          return;
        }
      }

      // When global release comes back (CQ handler should set these):
      if (ctx_.barrier_released && ctx_.barrier_release_seq == seq) {
        // Fan-out to local ranks via shared memory
        for (int lr = 0; lr < ctx_.num_local_ranks; ++lr) {
          lb->release_seq[lr].store(seq, std::memory_order_release);
        }
        // Reset local mask for next barrier and consume the global release
        ctx_.barrier_released = false;

        // Complete WR
        acked_wrs_.insert(ctx_.barrier_wr);
#ifndef USE_MSCCLPP_FIFO_BACKEND
        ctx_.barrier_inflight = false;
        ctx_.barrier_wr = -1;
#endif
      }
    }
    return;
  } else {
    assert(!ctx_.barrier_released &&
           "This can only be set by local leader thread.");
  }

  // Followers: wait until leader sets our release_seq
  if (lb->release_seq[ctx_.local_rank].load(std::memory_order_acquire) == seq) {
    acked_wrs_.insert(ctx_.barrier_wr);
#ifndef USE_MSCCLPP_FIFO_BACKEND
    ctx_.barrier_inflight = false;
    ctx_.barrier_wr = -1;
#endif
  }
}
#endif
