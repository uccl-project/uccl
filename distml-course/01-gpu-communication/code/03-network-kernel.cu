// DistML matched-payload experiment. Build with the GPUNetIO sample host setup.
// Direct mode uses GPUNetIO. Proxy modes share this verbs batching/progress
// path.
#include "03-queues.cuh"
#include "verbs_common.h"
#include <chrono>
#include <deque>
#include <doca_gpunetio_dev_verbs_onesided.cuh>
#include <memory>

static int env_int(char const* s, int fallback) {
  auto v = getenv(s);
  return v ? atoi(v) : fallback;
}
struct QpInfo {
  uint32_t lid, qpn;
};
struct NetWorker {
  ibv_cq* cq;
  ibv_qp* qp;
};
struct Pending {
  std::vector<std::pair<int, uint64_t>> slots;
};
static std::vector<NetWorker> workers;
static std::vector<std::unique_ptr<Queue>> queues;
static std::vector<std::thread> proxies;
static QueueView* queue_views;
static uint64_t* gpu_heads;
static std::vector<doca_gpu_verbs_qp_hl*> extra_direct_qps;
static doca_gpu_dev_verbs_qp** direct_qps;
static std::atomic<bool> stop_proxy{false};
static std::atomic<int> ready_proxy{0};
static std::atomic<uint64_t> src_addr{0}, dst_addr{0};
static std::atomic<uint32_t> lkey{0}, rkey{0}, bytes{0};
static int kind, nwarps, nproxies, single, direct_mode, warps_per_cta;
static void require_net(bool ok, char const* why) {
  if (!ok) {
    fprintf(stderr, "%s: %s\n", why, strerror(errno));
    std::exit(2);
  }
}

static void connect_qp(ibv_qp* qp, QpInfo peer) {
  ibv_qp_attr a{};
  a.qp_state = IBV_QPS_INIT;
  a.pkey_index = 0;
  a.port_num = 1;
  a.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
  require_net(!ibv_modify_qp(qp, &a,
                             IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT |
                                 IBV_QP_ACCESS_FLAGS),
              "INIT");
  a.qp_state = IBV_QPS_RTR;
  a.path_mtu = IBV_MTU_4096;
  a.dest_qp_num = peer.qpn;
  a.rq_psn = 0;
  a.max_dest_rd_atomic = 1;
  a.min_rnr_timer = 12;
  a.ah_attr.dlid = peer.lid;
  a.ah_attr.port_num = 1;
  require_net(
      !ibv_modify_qp(qp, &a,
                     IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                         IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                         IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER),
      "RTR");
  a.qp_state = IBV_QPS_RTS;
  a.sq_psn = 0;
  a.timeout = 14;
  a.retry_cnt = 6;
  a.rnr_retry = 6;
  a.max_rd_atomic = 1;
  require_net(!ibv_modify_qp(qp, &a,
                             IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_TIMEOUT |
                                 IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                                 IBV_QP_MAX_QP_RD_ATOMIC),
              "RTS");
}
static void proxy_loop(int p) {
  pin(p + 1);
  auto& worker = workers[p];
  std::vector<uint64_t> next(queues.size(), 0);
  std::deque<Pending> pending;
  int inflight = 0;
  ++ready_proxy;
  while (!stop_proxy.load(std::memory_order_relaxed) || inflight) {
    ibv_wc wc[32];
    int completed = ibv_poll_cq(worker.cq, 32, wc);
    require_net(completed >= 0, "poll CQ");
    for (int i = 0; i < completed; ++i) {
      if (wc[i].status != IBV_WC_SUCCESS) {
        fprintf(stderr, "CQ: %s\n", ibv_wc_status_str(wc[i].status));
        std::exit(3);
      }
      require_net(!pending.empty(), "unexpected CQE");
      for (auto [q, end] : pending.front().slots) queues[q]->release(end);
      inflight -= pending.front().slots.size();
      pending.pop_front();
    }
    if (inflight >= 256 || stop_proxy.load(std::memory_order_relaxed)) continue;
    ibv_send_wr wr[32]{};
    ibv_sge sg[32]{};
    Pending batch;
    int count = 0;
    // At most one command per SPSC queue per pass. The MPSC queue may fill a
    // batch.
    for (int round = 0; round < 32 && count < 32 && inflight + count < 256;
         ++round) {
      bool got = false;
      for (int q = p;
           q < int(queues.size()) && count < 32 && inflight + count < 256;
           q += nproxies) {
        uint32_t producer, sequence;
        if (!queues[q]->peek(producer, sequence, next[q])) continue;
        require_net(producer < unsigned(nwarps), "producer out of range");
        uint32_t size = bytes.load(std::memory_order_acquire);
        uint64_t off = uint64_t(producer) * size;
        sg[count].addr = src_addr.load(std::memory_order_relaxed) + off;
        sg[count].length = size;
        sg[count].lkey = lkey.load(std::memory_order_relaxed);
        wr[count].sg_list = &sg[count];
        wr[count].num_sge = 1;
        wr[count].opcode = IBV_WR_RDMA_WRITE;
        wr[count].wr.rdma.remote_addr =
            dst_addr.load(std::memory_order_relaxed) + off;
        wr[count].wr.rdma.rkey = rkey.load(std::memory_order_relaxed);
        if (count) wr[count - 1].next = &wr[count];
        batch.slots.emplace_back(q, ++next[q]);
        ++count;
        got = true;
        if (single) break;
      }
      if (!got || single) break;
    }
    if (count) {
      wr[count - 1].send_flags = IBV_SEND_SIGNALED;
      ibv_send_wr* bad = nullptr;
      require_net(!ibv_post_send(worker.qp, wr, &bad), "post write batch");
      inflight += count;
      pending.push_back(std::move(batch));
    }
  }
}

extern "C" void distml_prepare(verbs_resources* r) {
  char const* name = getenv("DISTML_KIND");
  kind = (!name || !strncmp(name, "direct", 6)) ? -1
         : !strcmp(name, "msccl")               ? Msccl
                                                : Kiwi;
  direct_mode = name && !strcmp(name, "direct_cta")    ? 1
                : name && !strcmp(name, "direct_warp") ? 2
                                                       : 0;
  nwarps = env_int("DISTML_WARPS", 1);
  nproxies = env_int("DISTML_PROXIES", 1);
  single = env_int("DISTML_SINGLE", 0);
  warps_per_cta = std::min(nwarps, env_int("DISTML_WARPS_PER_CTA", 8));
  require_net(nwarps >= 1 && nwarps <= 256 &&
                  (kind < 0 || (nproxies >= 1 && nproxies <= 4)),
              "invalid worker count");
  require_net(warps_per_cta >= 1 && warps_per_cta <= 32,
              "invalid warps per CTA");
  if (kind < 0) {
    require_net(!r->qp->qp_gverbs->cpu_proxy,
                "Direct test unexpectedly selected CPU doorbell mode");
    int count = direct_mode == 0 ? 1
                : direct_mode == 1
                    ? (nwarps + warps_per_cta - 1) / warps_per_cta
                    : nwarps;
    std::vector<doca_gpu_dev_verbs_qp*> handles;
    for (int i = 0; i < count; ++i) {
      auto* qp = r->qp;
      if (i) {
        doca_gpu_verbs_qp_init_attr_hl init{};
        init.gpu_dev = r->gpu_dev;
        init.net_dev = r->net_dev;
        init.ibpd = r->verbs_pd;
        init.sq_nwqe = VERBS_TEST_QUEUE_SIZE;
        init.rq_nwqe = 0;
        init.nic_handler = DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB;
        init.mreg_type = DOCA_GPUNETIO_VERBS_MEM_REG_TYPE_DEFAULT;
        init.send_dbr_mode_ext = r->send_dbr_mode_ext;
        init.cq_type = DOCA_GPUNETIO_VERBS_CQ_UNKNOWN;
        init.cq_collapsed = r->cq_collapsed;
        init.ordering_semantic = DOCA_VERBS_QP_ORDERING_SEMANTIC_IBTA;
        init.enable_umem_cpu = r->enable_umem_cpu;
        require_net(doca_gpu_verbs_create_qp_hl(&init, &qp) == DOCA_SUCCESS,
                    "create direct QP");
        extra_direct_qps.push_back(qp);
        QpInfo local{uint32_t(r->lid), 0}, peer{};
        require_net(doca_verbs_qp_get_qpn(qp->qp, &local.qpn) == DOCA_SUCCESS,
                    "direct QPN");
        require_net(!verbs_oob_send(r->conn_socket, &local, sizeof(local)),
                    "send direct QPN");
        require_net(!verbs_oob_recv(r->conn_socket, &peer, sizeof(peer)),
                    "receive direct QPN");
        verbs_resources connection = *r;
        connection.qp = qp;
        connection.remote_qp_number = peer.qpn;
        connection.dlid = peer.lid;
        require_net(connect_verbs_qp(&connection) == DOCA_SUCCESS,
                    "connect direct QP");
      }
      require_net(!qp->qp_gverbs->cpu_proxy, "Unexpected CPU doorbell mode");
      doca_gpu_dev_verbs_qp* handle = nullptr;
      require_net(
          doca_gpu_verbs_get_qp_dev(qp->qp_gverbs, &handle) == DOCA_SUCCESS,
          "export direct QP");
      handles.push_back(handle);
    }
    if (!r->cfg->is_server) {
      direct_qps = device_alloc<doca_gpu_dev_verbs_qp*>(count);
      check(cudaMemcpy(direct_qps, handles.data(), count * sizeof(handles[0]),
                       cudaMemcpyHostToDevice));
    }
    printf("DISTML direct_mode=%d qps=%d warps_per_cta=%d\n", direct_mode,
           count, warps_per_cta);
    return;
  }
  for (int p = 0; p < nproxies; ++p) {
    auto* cq = ibv_create_cq(r->verbs_pd->context, 512, nullptr, nullptr, 0);
    ibv_qp_init_attr a{};
    a.send_cq = a.recv_cq = cq;
    a.qp_type = IBV_QPT_RC;
    a.cap.max_send_wr = 512;
    a.cap.max_recv_wr = 1;
    a.cap.max_send_sge = a.cap.max_recv_sge = 1;
    auto* qp = ibv_create_qp(r->verbs_pd, &a);
    require_net(cq && qp, "create proxy QP");
    QpInfo local{uint32_t(r->lid), qp->qp_num}, peer{};
    require_net(!verbs_oob_send(r->conn_socket, &local, sizeof(local)),
                "send QPN");
    require_net(!verbs_oob_recv(r->conn_socket, &peer, sizeof(peer)),
                "receive QPN");
    connect_qp(qp, peer);
    workers.push_back({cq, qp});
  }
  if (r->cfg->is_server) return;
  int nq = kind == Kiwi ? nwarps : nproxies;
  std::vector<QueueView> views;
  for (int q = 0; q < nq; ++q) {
    queues.emplace_back(new Queue(QueueKind(kind)));
    views.push_back(queues.back()->view);
  }
  queue_views = device_alloc<QueueView>(nq);
  gpu_heads = device_alloc<uint64_t>(nwarps);
  check(cudaMemcpy(queue_views, views.data(), nq * sizeof(QueueView),
                   cudaMemcpyHostToDevice));
  for (int p = 0; p < nproxies; ++p) proxies.emplace_back(proxy_loop, p);
  while (ready_proxy.load() < nproxies) std::this_thread::yield();
}
extern "C" void distml_cleanup() {
  stop_proxy.store(true);
  for (auto& t : proxies) t.join();
  queues.clear();
  if (queue_views) cudaFree(queue_views);
  if (gpu_heads) cudaFree(gpu_heads);
  for (auto w : workers) {
    ibv_destroy_qp(w.qp);
    ibv_destroy_cq(w.cq);
  }
  if (direct_qps) cudaFree(direct_qps);
  for (auto* qp : extra_direct_qps)
    require_net(doca_gpu_verbs_destroy_qp_hl(qp) == DOCA_SUCCESS,
                "destroy direct QP");
}
template <int K>
__global__ void network_proxy(QueueView* qs, uint64_t* heads, int warps, int np,
                              int count, bool one) {
  if (threadIdx.x % 32) return;
  int w = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (w >= warps) return;
  QueueView q = qs[K == Kiwi ? w : w % np];
  uint64_t head = heads[w], cache = 0;
  for (int i = w; i < count; i += warps) {
    enqueue<K>(q, w, i, head, cache);
    if (one) drain<K>(q, head);
  }
  drain<K>(q, head);
  heads[w] = head;
}
template <doca_gpu_dev_verbs_resource_sharing_mode Sharing>
__global__ void network_direct(doca_gpu_dev_verbs_qp** qps, int count,
                               int warps, uint32_t size, uint8_t* src,
                               uint32_t lk, uint8_t* dst, uint32_t rk,
                               bool one) {
  if (threadIdx.x % 32) return;
  int w = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (w >= warps) return;
  int q = Sharing == DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU ? 0
          : Sharing == DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_CTA
              ? blockIdx.x
              : w;
  auto* qp = qps[q];
  for (int i = w; i < count; i += warps) {
    doca_gpu_dev_verbs_put<Sharing, DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB,
                           DOCA_GPUNETIO_VERBS_EXEC_SCOPE_THREAD>(
        qp, {(uint64_t)(dst + uint64_t(w) * size), rk},
        {(uint64_t)(src + uint64_t(w) * size), lk}, size);
    if (one) doca_gpu_dev_verbs_wait<Sharing>(qp);
  }
  doca_gpu_dev_verbs_wait<Sharing>(qp);
}
extern "C" doca_error_t gpunetio_verbs_put_bw(
    cudaStream_t stream, doca_gpu_dev_verbs_qp* qp, uint32_t count,
    uint32_t blocks, uint32_t threads, uint32_t size, uint8_t* src, uint32_t lk,
    uint8_t* dst, uint32_t rk, doca_gpu_dev_verbs_exec_scope scope) {
  int ctas = (nwarps + warps_per_cta - 1) / warps_per_cta;
  if (kind < 0) {
    if (direct_mode == 0)
      network_direct<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>
          <<<ctas, warps_per_cta * 32, 0, stream>>>(
              direct_qps, count, nwarps, size, src, lk, dst, rk, single);
    else if (direct_mode == 1)
      network_direct<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_CTA>
          <<<ctas, warps_per_cta * 32, 0, stream>>>(
              direct_qps, count, nwarps, size, src, lk, dst, rk, single);
    else
      network_direct<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE>
          <<<ctas, warps_per_cta * 32, 0, stream>>>(
              direct_qps, count, nwarps, size, src, lk, dst, rk, single);
  } else {
    src_addr.store((uint64_t)src);
    dst_addr.store((uint64_t)dst);
    // GPUNetIO receives big-endian keys; libibverbs takes host-endian keys.
    lkey.store(be32toh(lk));
    rkey.store(be32toh(rk));
    bytes.store(size, std::memory_order_release);
    if (kind == Msccl)
      network_proxy<Msccl><<<ctas, warps_per_cta * 32, 0, stream>>>(
          queue_views, gpu_heads, nwarps, nproxies, count, single);
    else
      network_proxy<Kiwi><<<ctas, warps_per_cta * 32, 0, stream>>>(
          queue_views, gpu_heads, nwarps, nproxies, count, single);
  }
  check(cudaGetLastError());
  return DOCA_SUCCESS;
}
