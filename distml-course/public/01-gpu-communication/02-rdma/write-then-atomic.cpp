// Two RC peers on the same native InfiniBand subnet. stdin/stdout connect the
// control planes. Only stderr is used for messages to the person running it.
#include <infiniband/verbs.h>
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>

static void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << message << '\n';
        std::exit(EXIT_FAILURE);
    }
}

static void cuda_check(cudaError_t rc) {
    require(rc == cudaSuccess, cudaGetErrorString(rc));
}

struct Buffer {
    uint64_t payload, counter;
};

struct Peer {
    unsigned lid, qpn, rkey;
    uint64_t address;
};

static void connect_rc(ibv_qp* qp, const Peer& peer, int access) {
    ibv_qp_attr a{};
    a.qp_state = IBV_QPS_INIT;
    a.port_num = 1;
    a.pkey_index = 0;
    a.qp_access_flags = access;
    require(ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_PKEY_INDEX |
                         IBV_QP_ACCESS_FLAGS) == 0, "QP INIT failed");

    a.qp_state = IBV_QPS_RTR;
    a.path_mtu = IBV_MTU_1024;
    a.dest_qp_num = peer.qpn;
    a.rq_psn = 0;
    a.max_dest_rd_atomic = 1;
    a.min_rnr_timer = 12;
    a.ah_attr.dlid = peer.lid;
    a.ah_attr.port_num = 1;
    require(ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                         IBV_QP_DEST_QPN | IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC |
                         IBV_QP_MIN_RNR_TIMER) == 0, "QP RTR failed");

    a.qp_state = IBV_QPS_RTS;
    a.sq_psn = 0;
    a.timeout = 14;
    a.retry_cnt = 6;
    a.rnr_retry = 6;
    a.max_rd_atomic = 1;
    require(ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_TIMEOUT |
                         IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                         IBV_QP_MAX_QP_RD_ATOMIC) == 0, "QP RTS failed");
}

static void expect(const char* expected) {
    std::string word;
    require((std::cin >> word) && word == expected, "Peer stopped or sent unexpected message");
}

static void write_then_add(ibv_qp* qp, ibv_cq* cq, const Peer& dst, ibv_mr* gpu,
                           ibv_mr* result) {
    ibv_sge payload{reinterpret_cast<uintptr_t>(gpu->addr), sizeof(uint64_t), gpu->lkey};
    ibv_sge old_counter{reinterpret_cast<uintptr_t>(result->addr), sizeof(uint64_t), result->lkey};
    ibv_send_wr write{}, add{}, *bad = nullptr;
    write.opcode = IBV_WR_RDMA_WRITE;
    write.sg_list = &payload;
    write.num_sge = 1;
    write.wr.rdma.remote_addr = dst.address;
    write.wr.rdma.rkey = dst.rkey;
    write.next = &add;

    add.opcode = IBV_WR_ATOMIC_FETCH_AND_ADD;
    add.wr_id = 42;
    add.send_flags = IBV_SEND_SIGNALED;
    add.sg_list = &old_counter;
    add.num_sge = 1;
    add.wr.atomic.remote_addr = dst.address + offsetof(Buffer, counter);
    add.wr.atomic.rkey = dst.rkey;
    add.wr.atomic.compare_add = 1;
    if (ibv_post_send(qp, &write, &bad) != 0) {
        std::cerr << "Posting write/add failed\n";
        std::exit(EXIT_FAILURE);
    }

    ibv_wc wc{};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
        int n = ibv_poll_cq(cq, 1, &wc);
        require(n >= 0, "CQ poll failed");
        if (n == 1) {
            require(wc.status == IBV_WC_SUCCESS, ibv_wc_status_str(wc.status));
            require(wc.wr_id == 42 && wc.opcode == IBV_WC_FETCH_ADD, "Unexpected completion");
            return;
        }
    }
    require(false, "Timed out waiting for the atomic");
}

int main(int argc, char** argv) {
    require(argc == 2 && (std::strcmp(argv[1], "send") == 0 ||
                          std::strcmp(argv[1], "recv") == 0), "Use: rdma-demo send|recv");
    const bool sender = std::strcmp(argv[1], "send") == 0;
    int count = 0;
    ibv_device** devices = ibv_get_device_list(&count);
    require(devices != nullptr, "Cannot list RDMA devices");
    ibv_context* ctx = nullptr;
    for (int i = 0; i < count; ++i)
        if (std::strcmp(ibv_get_device_name(devices[i]), "mlx5_0") == 0)
            ctx = ibv_open_device(devices[i]);
    ibv_free_device_list(devices);
    require(ctx != nullptr, "Cannot open mlx5_0");
    ibv_port_attr port{};
    require(ibv_query_port(ctx, 1, &port) == 0 && port.state == IBV_PORT_ACTIVE &&
            port.link_layer == IBV_LINK_LAYER_INFINIBAND && port.active_mtu >= IBV_MTU_1024,
            "Need active native IB port 1 with MTU >= 1024");
    ibv_pd* pd = ibv_alloc_pd(ctx);
    ibv_cq* cq = ibv_create_cq(ctx, 8, nullptr, nullptr, 0);
    require(pd && cq, "Cannot allocate PD or CQ");
    ibv_qp_init_attr init{};
    init.qp_type = IBV_QPT_RC;
    init.send_cq = init.recv_cq = cq;
    init.cap.max_send_wr = 2;
    init.cap.max_recv_wr = init.cap.max_send_sge = init.cap.max_recv_sge = 1;
    ibv_qp* qp = ibv_create_qp(pd, &init);
    require(qp != nullptr, "Cannot create RC QP");

    cuda_check(cudaSetDevice(0));
    Buffer* gpu = nullptr;
    cuda_check(cudaMalloc(reinterpret_cast<void**>(&gpu), sizeof(Buffer)));
    unsigned sync_memops = 1;
    require(cuPointerSetAttribute(&sync_memops, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS,
                                 reinterpret_cast<CUdeviceptr>(gpu)) == CUDA_SUCCESS,
            "Cannot enable synchronous CUDA memory operations");
    Buffer host{sender ? 123u : 0u, 0};
    cuda_check(cudaMemcpy(gpu, &host, sizeof(host), cudaMemcpyHostToDevice));
    const int access = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_ATOMIC;
    ibv_mr* gpu_mr = ibv_reg_mr(pd, gpu, sizeof(Buffer), IBV_ACCESS_LOCAL_WRITE | access);
    require(gpu_mr != nullptr, "Cannot register GPU memory (requires peer-memory support)");
    uint64_t previous = UINT64_MAX;
    ibv_mr* result = ibv_reg_mr(pd, &previous, sizeof(previous), IBV_ACCESS_LOCAL_WRITE);
    require(result != nullptr, "Cannot register atomic return buffer");

    std::cout << port.lid << ' ' << qp->qp_num << ' ' << gpu_mr->rkey << ' '
              << reinterpret_cast<uintptr_t>(gpu) << std::endl;
    Peer peer{};
    require(bool(std::cin >> peer.lid >> peer.qpn >> peer.rkey >> peer.address),
            "Cannot read peer connection data");
    connect_rc(qp, peer, access);
    std::cout << "ready" << std::endl;
    expect("ready");
    if (sender) {
        write_then_add(qp, cq, peer, gpu_mr, result);
        require(previous == 0, "Atomic returned an unexpected old value");
        std::cout << "done" << std::endl;
        expect("verified");
    } else {
        expect("done");
        cuda_check(cudaMemcpy(&host, gpu, sizeof(host), cudaMemcpyDeviceToHost));
        std::cerr << "GPU payload=" << host.payload << " counter=" << host.counter << '\n';
        require(host.payload == 123 && host.counter == 1, "GPU verification failed");
        std::cout << "verified" << std::endl;
    }
    ibv_destroy_qp(qp);
    ibv_dereg_mr(result);
    ibv_dereg_mr(gpu_mr);
    cuda_check(cudaFree(gpu));
    ibv_destroy_cq(cq);
    ibv_dealloc_pd(pd);
    ibv_close_device(ctx);
}
