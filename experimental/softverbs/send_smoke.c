#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <infiniband/verbs.h>

enum {
    INIT_MASK = IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS,
    RTR_MASK = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
               IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER,
    RTS_MASK = IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC |
               IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_TIMEOUT,
    WRITE_ACCESS = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE,
    GUARD = 4,
    PAYLOAD = 32,
    STORAGE = PAYLOAD + 2 * GUARD,
    FILL = 0xa5,
    NATIVE_DEVICE_ABSENT = 77,
    NATIVE_KERNEL_UNAVAILABLE = 78,
};

#define ID(high) ((UINT64_C(high) << 32) | UINT64_C(0x51))
#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                    \
            fprintf(stderr, "send check failed at line %d (%s)\n",             \
                    __LINE__, #condition);                                     \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

struct pair {
    struct ibv_context *context;
    struct ibv_pd *pd_a, *pd_b;
    struct ibv_cq *send_a, *recv_a, *send_b, *recv_b;
    struct ibv_qp *a, *b;
    struct ibv_mr *source, *target, *write_target;
    unsigned char source_bytes[STORAGE], target_bytes[STORAGE], write_bytes[STORAGE];
};

struct cq_depths {
    int send_a, recv_a, send_b, recv_b;
};

static struct ibv_qp *create_qp(struct ibv_pd *pd, struct ibv_cq *send, struct ibv_cq *recv,
                                 unsigned int sq, unsigned int rq, int sig_all, unsigned int access)
{
    struct ibv_qp_init_attr init = {
        .send_cq = send, .recv_cq = recv, .qp_type = IBV_QPT_RC, .sq_sig_all = sig_all,
        .cap = { .max_send_wr = sq, .max_recv_wr = rq, .max_send_sge = 1, .max_recv_sge = 1 },
    };
    struct ibv_qp *qp = ibv_create_qp(pd, &init);
    CHECK(qp != NULL && init.cap.max_send_wr == sq && init.cap.max_recv_wr == rq);
    struct ibv_qp_attr attr = { .qp_state = IBV_QPS_INIT, .port_num = 1, .qp_access_flags = access };
    CHECK(ibv_modify_qp(qp, &attr, INIT_MASK) == 0);
    return qp;
}

static void register_buffers(struct pair *p, int recv_access)
{
    p->source = ibv_reg_mr(p->pd_a, p->source_bytes + GUARD, PAYLOAD, IBV_ACCESS_LOCAL_WRITE);
    p->target = ibv_reg_mr(p->pd_b, p->target_bytes + GUARD, PAYLOAD, recv_access);
    p->write_target = ibv_reg_mr(p->pd_b, p->write_bytes + GUARD, PAYLOAD, WRITE_ACCESS);
    CHECK(p->source != NULL && p->target != NULL && p->write_target != NULL);
}

static void deregister_buffers(struct pair *p)
{
    CHECK(ibv_dereg_mr(p->source) == 0 && ibv_dereg_mr(p->target) == 0 &&
          ibv_dereg_mr(p->write_target) == 0);
}

static struct ibv_context *open_softverbs(void)
{
    int count = -1;
    errno = 0;
    struct ibv_device **list = ibv_get_device_list(&count);
    if (list == NULL) {
        if (errno == ENOSYS) {
            puts("RDMA kernel support unavailable (ENOSYS)");
            exit(NATIVE_KERNEL_UNAVAILABLE);
        }
        perror("ibv_get_device_list");
        exit(EXIT_FAILURE);
    }
    CHECK(count >= 0 && list[count] == NULL);
    struct ibv_device *device = NULL;
    for (int i = 0; i < count; ++i) {
        CHECK(list[i] != NULL);
        if (strcmp(list[i]->name, "softverbs0") == 0)
            device = list[i];
    }
    if (device == NULL) {
        ibv_free_device_list(list);
        printf("softverbs0 absent (%d RDMA devices)\n", count);
        exit(NATIVE_DEVICE_ABSENT);
    }
    struct ibv_context *context = ibv_open_device(device);
    ibv_free_device_list(list);
    CHECK(context != NULL);
    return context;
}

/* A zero recv_b depth shares A's send CQ instead. */
static void open_pair_with_cqs(struct pair *p, unsigned int sq, unsigned int rq, int sig_all,
                               struct cq_depths depths, unsigned int qp_access, int recv_access)
{
    p->context = open_softverbs();
    p->pd_a = ibv_alloc_pd(p->context);
    p->pd_b = ibv_alloc_pd(p->context);
    p->send_a = ibv_create_cq(p->context, depths.send_a, NULL, NULL, 0);
    p->recv_a = ibv_create_cq(p->context, depths.recv_a, NULL, NULL, 0);
    p->send_b = ibv_create_cq(p->context, depths.send_b, NULL, NULL, 0);
    p->recv_b = depths.recv_b == 0 ? p->send_a :
                ibv_create_cq(p->context, depths.recv_b, NULL, NULL, 0);
    CHECK(p->pd_a != NULL && p->pd_b != NULL && p->pd_a != p->pd_b &&
          p->send_a != NULL && p->recv_a != NULL && p->send_b != NULL && p->recv_b != NULL);
    p->a = create_qp(p->pd_a, p->send_a, p->recv_a, sq, rq, sig_all, 0);
    p->b = create_qp(p->pd_b, p->send_b, p->recv_b, sq, rq, 0, qp_access);
    memset(p->source_bytes, FILL, STORAGE);
    memset(p->target_bytes, FILL, STORAGE);
    memset(p->write_bytes, FILL, STORAGE);
    for (size_t i = 0; i < PAYLOAD; ++i)
        p->source_bytes[GUARD + i] = (unsigned char)i;
    register_buffers(p, recv_access);
}

static void open_pair(struct pair *p, unsigned int sq, unsigned int rq, int sig_all, int shared,
                      unsigned int qp_access, int recv_access)
{
    struct cq_depths depths = { .send_a = shared ? 2 : 8, .recv_a = 8, .send_b = 8,
                                .recv_b = shared ? 0 : 8 };
    open_pair_with_cqs(p, sq, rq, sig_all, depths, qp_access, recv_access);
}

static void close_pair(struct pair *p)
{
    CHECK(ibv_destroy_qp(p->a) == 0 && ibv_destroy_qp(p->b) == 0);
    deregister_buffers(p);
    CHECK(ibv_dealloc_pd(p->pd_a) == 0 && ibv_dealloc_pd(p->pd_b) == 0);
    if (p->recv_b != p->send_a)
        CHECK(ibv_destroy_cq(p->recv_b) == 0);
    CHECK(ibv_destroy_cq(p->send_a) == 0 && ibv_destroy_cq(p->recv_a) == 0 &&
          ibv_destroy_cq(p->send_b) == 0);
    CHECK(ibv_close_device(p->context) == 0);
}

static void to_rtr(struct ibv_qp *qp, const struct ibv_qp *peer)
{
    struct ibv_qp_attr attr = {
        .qp_state = IBV_QPS_RTR, .dest_qp_num = peer->qp_num, .path_mtu = IBV_MTU_1024,
        .ah_attr = { .port_num = 1, .dlid = 1 },
    };
    CHECK(ibv_modify_qp(qp, &attr, RTR_MASK) == 0);
}

static void to_rts(struct ibv_qp *qp)
{
    struct ibv_qp_attr attr = { .qp_state = IBV_QPS_RTS };
    CHECK(ibv_modify_qp(qp, &attr, RTS_MASK) == 0);
}

static void connect_pair(struct pair *p)
{
    to_rtr(p->a, p->b);
    to_rtr(p->b, p->a);
    to_rts(p->a);
    to_rts(p->b);
}

/* Retain the three system-header dispatch sites for inspection. */
__attribute__((noinline))
static int send_via_header(struct ibv_qp *qp, struct ibv_send_wr *wr, struct ibv_send_wr **bad)
{
    return ibv_post_send(qp, wr, bad);
}

__attribute__((noinline))
static int recv_via_header(struct ibv_qp *qp, struct ibv_recv_wr *wr, struct ibv_recv_wr **bad)
{
    return ibv_post_recv(qp, wr, bad);
}

__attribute__((noinline))
static int poll_via_header(struct ibv_cq *cq, int count, struct ibv_wc *wc)
{
    return ibv_poll_cq(cq, count, wc);
}

static struct ibv_sge sge_at(const struct ibv_mr *mr, size_t offset, uint32_t length)
{
    return (struct ibv_sge){ .addr = (uintptr_t)mr->addr + offset, .length = length, .lkey = mr->lkey };
}

static struct ibv_send_wr send_wr(uint64_t id, struct ibv_sge *sge, unsigned int flags)
{
    return (struct ibv_send_wr){
        .wr_id = id, .sg_list = sge, .num_sge = 1, .opcode = IBV_WR_SEND, .send_flags = flags,
    };
}

static struct ibv_send_wr write_wr(uint64_t id, struct ibv_sge *sge, const struct ibv_mr *mr)
{
    struct ibv_send_wr wr = send_wr(id, sge, IBV_SEND_SIGNALED);
    wr.opcode = IBV_WR_RDMA_WRITE;
    wr.wr.rdma.remote_addr = (uintptr_t)mr->addr + 11;
    wr.wr.rdma.rkey = mr->rkey;
    return wr;
}

static struct ibv_recv_wr recv_wr(uint64_t id, struct ibv_sge *sge)
{
    return (struct ibv_recv_wr){ .wr_id = id, .sg_list = sge, .num_sge = 1 };
}

static void send_ok(struct ibv_qp *qp, struct ibv_send_wr *wr)
{
    struct ibv_send_wr *bad = wr;
    CHECK(send_via_header(qp, wr, &bad) == 0 && bad == NULL);
}

static void send_error(struct ibv_qp *qp, struct ibv_send_wr *wr, int error,
                       struct ibv_send_wr *rejected)
{
    struct ibv_send_wr *bad = NULL;
    CHECK(send_via_header(qp, wr, &bad) == error && bad == rejected);
}

static void recv_ok(struct ibv_qp *qp, struct ibv_recv_wr *wr)
{
    struct ibv_recv_wr *bad = wr;
    CHECK(recv_via_header(qp, wr, &bad) == 0 && bad == NULL);
}

static void recv_error(struct ibv_qp *qp, struct ibv_recv_wr *wr, int error,
                       struct ibv_recv_wr *rejected)
{
    struct ibv_recv_wr *bad = NULL;
    CHECK(recv_via_header(qp, wr, &bad) == error && bad == rejected);
}

static void expect_empty(struct ibv_cq *cq)
{
    struct ibv_wc wc;
    unsigned char expected[sizeof(wc)];
    memset(&wc, FILL, sizeof(wc));
    memset(expected, FILL, sizeof(expected));
    CHECK(poll_via_header(cq, 1, &wc) == 0 && memcmp(&wc, expected, sizeof(wc)) == 0);
}

static void all_empty(const struct pair *p)
{
    expect_empty(p->recv_a);
    expect_empty(p->send_b);
    expect_empty(p->send_a);
    expect_empty(p->recv_b);
}

static void expect_wc(struct ibv_cq *cq, const struct ibv_qp *qp, uint64_t id,
                      enum ibv_wc_status status, enum ibv_wc_opcode opcode, uint32_t length)
{
    struct ibv_wc wc;
    CHECK(poll_via_header(cq, 1, &wc) == 1);
    CHECK(wc.wr_id == id);
    CHECK(wc.qp_num == qp->qp_num && wc.status == status && wc.vendor_err == 0);
    if (status == IBV_WC_SUCCESS) {
        CHECK(wc.opcode == opcode);
        if (opcode == IBV_WC_RECV)
            CHECK(wc.byte_len == length);
    }
}

static void expect_pattern(const unsigned char *bytes, size_t offset, size_t count, unsigned int first)
{
    for (size_t i = 0; i < STORAGE; ++i) {
        size_t start = GUARD + offset;
        unsigned int expected = i >= start && i - start < count ? first + (unsigned int)(i - start) : FILL;
        CHECK(bytes[i] == expected);
    }
}

static void check_write_then_send(int sig_all)
{
    struct pair p;
    open_pair(&p, 4, 2, sig_all, 0, IBV_ACCESS_REMOTE_WRITE, IBV_ACCESS_LOCAL_WRITE);
    struct ibv_port_attr port;
    CHECK(ibv_query_port(p.context, 1, &port) == 0 && port.state == IBV_PORT_ACTIVE);
    struct ibv_sge targets[] = { sge_at(p.target, 4, 12), sge_at(p.target, 10, 10) };
    struct ibv_recv_wr receives[] = { recv_wr(ID(11), &targets[0]), recv_wr(ID(12), &targets[1]) };
    receives[0].next = &receives[1];
    recv_ok(p.b, receives);
    memset(receives, 0, sizeof(receives));
    memset(targets, 0, sizeof(targets));
    all_empty(&p);
    expect_pattern(p.target_bytes, 0, 0, 0);

    connect_pair(&p);
    struct ibv_sge write_sge = sge_at(p.source, 3, 5);
    struct ibv_send_wr write = write_wr(ID(21), &write_sge, p.write_target);
    send_ok(p.a, &write);
    expect_wc(p.send_a, p.a, ID(21), IBV_WC_SUCCESS, IBV_WC_RDMA_WRITE, 0);
    all_empty(&p);
    expect_pattern(p.write_bytes, 11, 5, 3);
    expect_pattern(p.target_bytes, 0, 0, 0);

    struct ibv_sge send_sges[] = { sge_at(p.source, 14, 6), sge_at(p.source, 20, 5) };
    struct ibv_send_wr sends[] = { send_wr(ID(22), &send_sges[0], 0),
                                  send_wr(ID(23), &send_sges[1], IBV_SEND_SIGNALED) };
    sends[0].next = &sends[1];
    send_ok(p.a, sends);
    memset(sends, 0, sizeof(sends));
    memset(send_sges, 0, sizeof(send_sges));
    expect_pattern(p.target_bytes, 0, 0, 0);
    expect_wc(p.recv_b, p.b, ID(11), IBV_WC_SUCCESS, IBV_WC_RECV, 6);
    expect_wc(p.recv_b, p.b, ID(12), IBV_WC_SUCCESS, IBV_WC_RECV, 5);
    if (sig_all)
        expect_wc(p.send_a, p.a, ID(22), IBV_WC_SUCCESS, IBV_WC_SEND, 0);
    expect_wc(p.send_a, p.a, ID(23), IBV_WC_SUCCESS, IBV_WC_SEND, 0);
    all_empty(&p);
    expect_pattern(p.target_bytes, 4, 11, 14);
    expect_pattern(p.write_bytes, 11, 5, 3);
    expect_pattern(p.source_bytes, 0, PAYLOAD, 0);
    close_pair(&p);
}

static void check_receive_admission(void)
{
    struct pair p;
    open_pair(&p, 1, 1, 0, 0, 0, IBV_ACCESS_LOCAL_WRITE);
    struct ibv_sge targets[] = { sge_at(p.target, 0, 4), sge_at(p.target, 4, 4) };
    struct ibv_recv_wr receives[] = { recv_wr(ID(31), &targets[0]), recv_wr(ID(32), &targets[1]) };
    receives[0].next = &receives[1];
    receives[1].num_sge = 2;
    recv_error(p.b, &receives[1], EINVAL, &receives[1]);
    receives[1].num_sge = 1;
    targets[1].length = 0;
    recv_error(p.b, &receives[1], EINVAL, &receives[1]);
    targets[1].length = 4;
    receives[1].sg_list = NULL;
    recv_error(p.b, &receives[1], EINVAL, &receives[1]);
    all_empty(&p);
    recv_error(p.b, receives, EINVAL, &receives[1]);
    receives[1].sg_list = &targets[1];
    recv_error(p.b, &receives[1], ENOMEM, &receives[1]);

    to_rtr(p.a, p.b);
    to_rtr(p.b, p.a);
    to_rts(p.a);
    struct ibv_sge sge = sge_at(p.source, 7, 2);
    struct ibv_send_wr first = send_wr(ID(33), &sge, IBV_SEND_SIGNALED);
    struct ibv_send_wr second = send_wr(ID(34), &sge, 0);
    second.send_flags = IBV_SEND_INLINE;
    struct ibv_send_wr *bad = NULL;
    CHECK(send_via_header(p.a, &second, &bad) == EINVAL && bad == &second);
    send_ok(p.a, &first);
    second.send_flags = 0;
    CHECK(send_via_header(p.a, &second, &bad) == ENOMEM && bad == &second);
    expect_wc(p.recv_b, p.b, ID(31), IBV_WC_SUCCESS, IBV_WC_RECV, 2);
    expect_wc(p.send_a, p.a, ID(33), IBV_WC_SUCCESS, IBV_WC_SEND, 0);

    /* Accept a receive in RTR and let it rescue a SEND posted before progress. */
    send_ok(p.a, &second);
    recv_ok(p.b, &receives[1]);
    expect_wc(p.recv_b, p.b, ID(32), IBV_WC_SUCCESS, IBV_WC_RECV, 2);
    all_empty(&p);
    CHECK(p.target_bytes[GUARD] == 7 && p.target_bytes[GUARD + 1] == 8);
    CHECK(p.target_bytes[GUARD + 4] == 7 && p.target_bytes[GUARD + 5] == 8);
    expect_pattern(p.write_bytes, 0, 0, 0);
    close_pair(&p);

    open_pair(&p, 1, 0, 0, 0, 0, IBV_ACCESS_LOCAL_WRITE);
    targets[0] = sge_at(p.target, 0, 4);
    receives[0] = recv_wr(ID(35), &targets[0]);
    recv_error(p.b, &receives[0], ENOMEM, &receives[0]);
    all_empty(&p);
    close_pair(&p);
}

enum receive_fault {
    NO_RECEIVE,
    UNREADY,
    BAD_SOURCE,
    FOREIGN_KEY,
    STALE_KEY,
    NO_LOCAL_WRITE,
    WRAPPED_RANGE,
    OUTSIDE_MR,
    SHORT_RECEIVE,
    FAULT_COUNT,
};

static void check_fault(enum receive_fault fault)
{
    struct pair p;
    open_pair(&p, 4, 4, 0, 0, 0, fault == NO_LOCAL_WRITE ? 0 : IBV_ACCESS_LOCAL_WRITE);
    struct ibv_sge a_target = sge_at(p.source, 27, 4);
    struct ibv_recv_wr a_receives[] = { recv_wr(ID(41), &a_target), recv_wr(ID(46), &a_target) };
    a_receives[0].next = &a_receives[1];
    recv_ok(p.a, a_receives);

    struct ibv_sge targets[] = { sge_at(p.target, 1, 10), sge_at(p.target, 14, 12) };
    struct ibv_recv_wr b_receives[] = { recv_wr(ID(42), &targets[0]), recv_wr(ID(43), &targets[1]),
                                      recv_wr(ID(47), &targets[1]) };
    b_receives[0].next = &b_receives[1];
    b_receives[1].next = &b_receives[2];
    struct ibv_pd *third = NULL;
    struct ibv_mr *foreign = NULL;
    if (fault == FOREIGN_KEY) {
        third = ibv_alloc_pd(p.context);
        CHECK(third != NULL);
        foreign = ibv_reg_mr(third, p.target->addr, p.target->length, IBV_ACCESS_LOCAL_WRITE);
        CHECK(foreign != NULL);
        targets[0].lkey = foreign->lkey;
    } else if (fault == WRAPPED_RANGE) {
        targets[0].addr = UINT64_MAX - 3;
    } else if (fault == OUTSIDE_MR) {
        targets[0] = sge_at(p.target, PAYLOAD - 5, 6);
    } else if (fault == SHORT_RECEIVE) {
        targets[0].length = 4;
    }
    if (fault != NO_RECEIVE)
        recv_ok(p.b, b_receives);
    all_empty(&p);
    if (fault == UNREADY) {
        to_rtr(p.a, p.b);
        to_rts(p.a);
    } else {
        connect_pair(&p);
    }

    struct ibv_sge source = sge_at(p.source, 3, 5);
    if (fault == BAD_SOURCE)
        source.lkey = 0;
    struct ibv_sge good_source = sge_at(p.source, 9, 5);
    struct ibv_send_wr sends[] = { send_wr(ID(44), &source, 0), send_wr(ID(45), &good_source, 0) };
    sends[0].next = &sends[1];
    send_ok(p.a, sends);
    if (fault == STALE_KEY) {
        uint32_t stale = p.target->lkey;
        CHECK(ibv_dereg_mr(p.target) == 0);
        p.target = ibv_reg_mr(p.pd_b, p.target_bytes + GUARD, PAYLOAD, IBV_ACCESS_LOCAL_WRITE);
        CHECK(p.target != NULL && p.target->lkey != stale);
    }

    int paired = fault >= FOREIGN_KEY;
    enum ibv_wc_status send_status = IBV_WC_REM_OP_ERR;
    switch (fault) {
    case NO_RECEIVE:
        send_status = IBV_WC_RNR_RETRY_EXC_ERR;
        break;
    case UNREADY:
        send_status = IBV_WC_RETRY_EXC_ERR;
        break;
    case BAD_SOURCE:
        send_status = IBV_WC_LOC_PROT_ERR;
        break;
    case SHORT_RECEIVE:
        send_status = IBV_WC_REM_INV_REQ_ERR;
        break;
    default:
        break;
    }
    expect_wc(p.send_a, p.a, ID(44), send_status, 0, 0);
    expect_wc(p.send_a, p.a, ID(45), IBV_WC_WR_FLUSH_ERR, 0, 0);
    expect_wc(p.recv_a, p.a, ID(41), IBV_WC_WR_FLUSH_ERR, 0, 0);
    expect_wc(p.recv_a, p.a, ID(46), IBV_WC_WR_FLUSH_ERR, 0, 0);
    if (paired) {
        enum ibv_wc_status status = fault == SHORT_RECEIVE ? IBV_WC_LOC_LEN_ERR : IBV_WC_LOC_PROT_ERR;
        expect_wc(p.recv_b, p.b, ID(42), status, 0, 0);
        expect_wc(p.recv_b, p.b, ID(43), IBV_WC_WR_FLUSH_ERR, 0, 0);
        expect_wc(p.recv_b, p.b, ID(47), IBV_WC_WR_FLUSH_ERR, 0, 0);
        recv_error(p.b, b_receives, EINVAL, &b_receives[0]);
        struct ibv_send_wr reverse = send_wr(ID(49), &targets[1], 0);
        struct ibv_send_wr *bad = NULL;
        CHECK(send_via_header(p.b, &reverse, &bad) == EINVAL && bad == &reverse);
    } else if (fault != NO_RECEIVE) {
        struct ibv_recv_wr extra = recv_wr(ID(48), &targets[1]);
        recv_ok(p.b, &extra);
        recv_error(p.b, &extra, ENOMEM, &extra);
    }
    CHECK(p.a->state == IBV_QPS_ERR);
    CHECK(p.b->state == (paired ? IBV_QPS_ERR : fault == UNREADY ? IBV_QPS_INIT : IBV_QPS_RTS));
    struct ibv_send_wr *bad = NULL;
    CHECK(send_via_header(p.a, sends, &bad) == EINVAL && bad == &sends[0]);
    recv_error(p.a, a_receives, EINVAL, &a_receives[0]);
    all_empty(&p);
    expect_pattern(p.source_bytes, 0, PAYLOAD, 0);
    expect_pattern(p.target_bytes, 0, 0, 0);
    expect_pattern(p.write_bytes, 0, 0, 0);
    if (foreign != NULL)
        CHECK(ibv_dereg_mr(foreign) == 0 && ibv_dealloc_pd(third) == 0);
    close_pair(&p);
}

static void check_shared_cq(int short_receive)
{
    struct pair p;
    open_pair(&p, 2, 1, 0, 1, IBV_ACCESS_REMOTE_WRITE, IBV_ACCESS_LOCAL_WRITE);
    connect_pair(&p);
    struct ibv_sge target = sge_at(p.target, 2, short_receive ? 3 : 12);
    struct ibv_recv_wr recv = recv_wr(ID(51), &target);
    recv_ok(p.b, &recv);
    struct ibv_sge sges[] = { sge_at(p.source, 3, 5), sge_at(p.source, 9, 5) };
    struct ibv_send_wr write = write_wr(ID(52), &sges[0], p.write_target);
    struct ibv_send_wr send = send_wr(ID(53), &sges[1], IBV_SEND_SIGNALED);
    write.next = &send;
    send_ok(p.a, &write);
    struct ibv_send_wr *bad = NULL;
    CHECK(send_via_header(p.a, &send, &bad) == ENOMEM && bad == &send);
    expect_empty(p.recv_a);
    expect_pattern(p.write_bytes, 11, 5, 3);
    expect_pattern(p.target_bytes, 0, 0, 0);
    CHECK(p.a->state == IBV_QPS_RTS && p.b->state == IBV_QPS_RTS);
    recv_error(p.b, &recv, ENOMEM, &recv);
    expect_wc(p.send_a, p.a, ID(52), IBV_WC_SUCCESS, IBV_WC_RDMA_WRITE, 0);
    expect_pattern(p.target_bytes, 0, 0, 0);
    CHECK(p.a->state == IBV_QPS_RTS && p.b->state == IBV_QPS_RTS);
    if (short_receive) {
        expect_wc(p.send_a, p.a, ID(53), IBV_WC_REM_INV_REQ_ERR, 0, 0);
        expect_wc(p.recv_b, p.b, ID(51), IBV_WC_LOC_LEN_ERR, 0, 0);
        expect_pattern(p.target_bytes, 0, 0, 0);
    } else {
        expect_wc(p.send_a, p.a, ID(53), IBV_WC_SUCCESS, IBV_WC_SEND, 0);
        expect_wc(p.recv_b, p.b, ID(51), IBV_WC_SUCCESS, IBV_WC_RECV, 5);
        expect_pattern(p.target_bytes, 2, 5, 9);
    }
    all_empty(&p);
    close_pair(&p);
}

static void check_independent_capacity(void)
{
    struct pair p;
    const struct cq_depths depths = {2, 2, 2, 2};
    open_pair_with_cqs(&p, 3, 2, 0, depths, IBV_ACCESS_REMOTE_WRITE, IBV_ACCESS_LOCAL_WRITE);
    connect_pair(&p);

    struct ibv_sge sources[5];
    struct ibv_send_wr writes[5];
    for (size_t i = 0; i < 5; ++i) {
        sources[i] = sge_at(p.source, i, 1);
        writes[i] = write_wr(ID(61) + i, &sources[i], p.write_target);
        writes[i].wr.rdma.remote_addr = (uintptr_t)p.write_target->addr + i;
    }
    send_ok(p.a, &writes[0]);
    expect_empty(p.recv_a);
    expect_pattern(p.write_bytes, 0, 1, 0);

    send_ok(p.a, &writes[1]);
    writes[2].next = &writes[3];
    writes[3].next = &writes[4];
    send_error(p.a, &writes[2], ENOMEM, &writes[4]);
    expect_wc(p.send_a, p.a, ID(61), IBV_WC_SUCCESS, IBV_WC_RDMA_WRITE, 0);
    expect_pattern(p.write_bytes, 0, 2, 0);
    send_ok(p.a, &writes[4]);
    send_error(p.a, &writes[4], ENOMEM, &writes[4]);
    for (size_t i = 1; i < 5; ++i)
        expect_wc(p.send_a, p.a, ID(61) + i, IBV_WC_SUCCESS, IBV_WC_RDMA_WRITE, 0);
    expect_pattern(p.write_bytes, 0, 5, 0);
    all_empty(&p);

    struct ibv_sge targets[] = { sge_at(p.target, 0, 1), sge_at(p.target, 1, 1),
                                 sge_at(p.target, 2, 1) };
    struct ibv_recv_wr recvs[] = { recv_wr(ID(66), &targets[0]), recv_wr(ID(67), &targets[1]),
                                  recv_wr(ID(68), &targets[2]) };
    recv_ok(p.b, &recvs[0]);
    recvs[1].next = &recvs[2];
    recv_error(p.b, &recvs[1], ENOMEM, &recvs[2]);
    struct ibv_send_wr sends[] = { send_wr(ID(69), &sources[0], 0),
                                  send_wr(ID(70), &sources[1], 0),
                                  send_wr(ID(71), &sources[2], 0) };
    send_ok(p.a, &sends[0]);
    expect_wc(p.recv_b, p.b, ID(66), IBV_WC_SUCCESS, IBV_WC_RECV, 1);
    expect_pattern(p.target_bytes, 0, 1, 0);
    recv_ok(p.b, &recvs[2]);
    recv_error(p.b, &recvs[2], ENOMEM, &recvs[2]);
    sends[1].next = &sends[2];
    send_ok(p.a, &sends[1]);
    expect_wc(p.recv_b, p.b, ID(67), IBV_WC_SUCCESS, IBV_WC_RECV, 1);
    expect_wc(p.recv_b, p.b, ID(68), IBV_WC_SUCCESS, IBV_WC_RECV, 1);
    expect_pattern(p.target_bytes, 0, 3, 0);
    all_empty(&p);

    /* Repeated batches reuse all three rings while the QPs remain live. */
    for (unsigned int round = 0; round < 9; ++round) {
        uint64_t id = ID(80) + 4 * round;
        memset(p.target_bytes, FILL, STORAGE);
        targets[0] = sge_at(p.target, 3, 2);
        targets[1] = sge_at(p.target, 5, 2);
        sources[0] = sge_at(p.source, round, 2);
        sources[1] = sge_at(p.source, round + 2, 2);
        recvs[0] = recv_wr(id, &targets[0]);
        recvs[1] = recv_wr(id + 1, &targets[1]);
        recvs[0].next = &recvs[1];
        sends[0] = send_wr(id + 2, &sources[0], IBV_SEND_SIGNALED);
        sends[1] = send_wr(id + 3, &sources[1], IBV_SEND_SIGNALED);
        sends[0].next = &sends[1];
        recv_ok(p.b, recvs);
        send_ok(p.a, sends);
        expect_wc(p.recv_b, p.b, id, IBV_WC_SUCCESS, IBV_WC_RECV, 2);
        expect_wc(p.recv_b, p.b, id + 1, IBV_WC_SUCCESS, IBV_WC_RECV, 2);
        expect_wc(p.send_a, p.a, id + 2, IBV_WC_SUCCESS, IBV_WC_SEND, 0);
        expect_wc(p.send_a, p.a, id + 3, IBV_WC_SUCCESS, IBV_WC_SEND, 0);
        expect_pattern(p.target_bytes, 3, 4, round);
        all_empty(&p);
    }
    close_pair(&p);
}

enum { SLOT_SIZE = 8, SLOT_PAD = 2, SLOT_BYTES = 3 };

static void expect_receiver_slots(const unsigned char *buffer, size_t delivered)
{
    for (size_t i = 0; i < STORAGE; ++i) {
        unsigned int expected = FILL;
        if (i >= GUARD && i < GUARD + 3 * SLOT_SIZE) {
            size_t slot = (i - GUARD) / SLOT_SIZE;
            size_t offset = (i - GUARD) % SLOT_SIZE;
            expected += (unsigned int)slot;
            if (slot < delivered && offset >= SLOT_PAD && offset < SLOT_PAD + SLOT_BYTES)
                expected = (unsigned int)(4 * slot + offset - SLOT_PAD);
        }
        CHECK(buffer[i] == expected);
    }
}

static void check_full_receiver_cq(int signal_third)
{
    struct pair p;
    const struct cq_depths depths = {2, 2, 2, 2};
    open_pair_with_cqs(&p, 3, 3, 0, depths, 0, IBV_ACCESS_LOCAL_WRITE);
    connect_pair(&p);
    struct ibv_sge sources[3], targets[3];
    struct ibv_send_wr sends[3];
    struct ibv_recv_wr recvs[3];
    for (size_t i = 0; i < 3; ++i) {
        memset(p.target_bytes + GUARD + i * SLOT_SIZE, FILL + (int)i, SLOT_SIZE);
        sources[i] = sge_at(p.source, 4 * i, SLOT_BYTES);
        targets[i] = sge_at(p.target, i * SLOT_SIZE + SLOT_PAD, SLOT_BYTES + 1);
        sends[i] = send_wr(ID(91) + i, &sources[i], i == 2 && signal_third ? IBV_SEND_SIGNALED : 0);
        recvs[i] = recv_wr(ID(92) + i, &targets[i]);
    }
    for (size_t i = 0; i < 2; ++i) {
        sends[i].next = &sends[i + 1];
        recvs[i].next = &recvs[i + 1];
    }
    recv_ok(p.b, recvs);
    send_ok(p.a, sends);
    expect_empty(p.send_a);
    expect_receiver_slots(p.target_bytes, 2);

    /* The original third receive still occupies one RQ slot. */
    struct ibv_sge spare = sge_at(p.target, 3 * SLOT_SIZE, 1);
    struct ibv_recv_wr probes[] = { recv_wr(ID(93), &spare), recv_wr(ID(94), &spare),
                                   recv_wr(ID(95), &spare) };
    probes[0].next = &probes[1];
    probes[1].next = &probes[2];
    recv_error(p.b, probes, ENOMEM, &probes[2]);
    expect_wc(p.recv_b, p.b, ID(92), IBV_WC_SUCCESS, IBV_WC_RECV, SLOT_BYTES);
    expect_receiver_slots(p.target_bytes, 2);
    expect_wc(p.recv_b, p.b, ID(92) + 1, IBV_WC_SUCCESS, IBV_WC_RECV, SLOT_BYTES);
    expect_receiver_slots(p.target_bytes, 3);
    expect_wc(p.recv_b, p.b, ID(92) + 2, IBV_WC_SUCCESS, IBV_WC_RECV, SLOT_BYTES);
    if (signal_third)
        expect_wc(p.send_a, p.a, ID(91) + 2, IBV_WC_SUCCESS, IBV_WC_SEND, 0);
    all_empty(&p);
    close_pair(&p);
}

static void check_stale_receive_while_blocked(void)
{
    struct pair p;
    const struct cq_depths depths = {2, 2, 2, 2};
    open_pair_with_cqs(&p, 3, 3, 0, depths, 0, IBV_ACCESS_LOCAL_WRITE);
    connect_pair(&p);

    unsigned char *last_buffer = p.target_bytes + GUARD + 2 * SLOT_SIZE;
    struct ibv_mr *last_mr = ibv_reg_mr(p.pd_b, last_buffer, SLOT_SIZE, IBV_ACCESS_LOCAL_WRITE);
    CHECK(last_mr != NULL);
    struct ibv_sge sources[3], targets[3];
    struct ibv_send_wr sends[3];
    struct ibv_recv_wr recvs[3];
    for (size_t i = 0; i < 3; ++i) {
        memset(p.target_bytes + GUARD + i * SLOT_SIZE, FILL + (int)i, SLOT_SIZE);
        sources[i] = sge_at(p.source, 4 * i, SLOT_BYTES);
        targets[i] = i == 2 ? sge_at(last_mr, SLOT_PAD, SLOT_BYTES + 1) :
                             sge_at(p.target, i * SLOT_SIZE + SLOT_PAD, SLOT_BYTES + 1);
        sends[i] = send_wr(ID(96) + i, &sources[i], 0);
        recvs[i] = recv_wr(ID(97) + i, &targets[i]);
    }
    for (size_t i = 0; i < 2; ++i) {
        sends[i].next = &sends[i + 1];
        recvs[i].next = &recvs[i + 1];
    }
    recv_ok(p.b, recvs);
    send_ok(p.a, sends);
    expect_empty(p.send_a);
    expect_receiver_slots(p.target_bytes, 2);
    CHECK(p.a->state == IBV_QPS_RTS && p.b->state == IBV_QPS_RTS);

    /* Invalidate the pending receive key while the backing storage stays live. */
    uint32_t old_key = last_mr->lkey;
    CHECK(ibv_dereg_mr(last_mr) == 0);
    last_mr = ibv_reg_mr(p.pd_b, last_buffer, SLOT_SIZE, IBV_ACCESS_LOCAL_WRITE);
    CHECK(last_mr != NULL && last_mr->lkey != old_key);

    expect_empty(p.recv_a);
    CHECK(p.a->state == IBV_QPS_RTS && p.b->state == IBV_QPS_RTS);
    expect_empty(p.send_a);
    expect_receiver_slots(p.target_bytes, 2);
    expect_wc(p.recv_b, p.b, ID(97), IBV_WC_SUCCESS, IBV_WC_RECV, SLOT_BYTES);
    CHECK(p.a->state == IBV_QPS_RTS && p.b->state == IBV_QPS_RTS);
    expect_receiver_slots(p.target_bytes, 2);

    expect_wc(p.send_a, p.a, ID(96) + 2, IBV_WC_REM_OP_ERR, 0, 0);
    CHECK(p.a->state == IBV_QPS_ERR && p.b->state == IBV_QPS_ERR);
    expect_wc(p.recv_b, p.b, ID(97) + 1, IBV_WC_SUCCESS, IBV_WC_RECV, SLOT_BYTES);
    expect_wc(p.recv_b, p.b, ID(97) + 2, IBV_WC_LOC_PROT_ERR, 0, 0);
    all_empty(&p);
    expect_receiver_slots(p.target_bytes, 2);
    expect_pattern(p.source_bytes, 0, PAYLOAD, 0);
    CHECK(ibv_dereg_mr(last_mr) == 0);
    close_pair(&p);
}

static void check_full_sender_cq(int sig_all)
{
    struct pair p;
    const struct cq_depths depths = {2, 2, 2, 2};
    open_pair_with_cqs(&p, 3, 1, sig_all, depths, IBV_ACCESS_REMOTE_WRITE, IBV_ACCESS_LOCAL_WRITE);
    connect_pair(&p);
    struct ibv_sge source = sge_at(p.source, 3, 5);
    struct ibv_send_wr writes[] = { write_wr(ID(101), &source, p.write_target),
                                    write_wr(ID(102), &source, p.write_target) };
    struct ibv_send_wr send = send_wr(ID(103), &source, 0);
    writes[0].next = &writes[1];
    writes[1].next = &send;
    send_ok(p.a, writes);
    expect_empty(p.recv_a);
    expect_empty(p.recv_b);
    expect_pattern(p.write_bytes, 11, 5, 3);
    expect_pattern(p.target_bytes, 0, 0, 0);
    CHECK(p.a->state == IBV_QPS_RTS && p.b->state == IBV_QPS_RTS);

    struct ibv_sge target = sge_at(p.target, 7, 10);
    struct ibv_recv_wr recv = recv_wr(ID(104), &target);
    recv_ok(p.b, &recv);
    if (sig_all) {
        expect_empty(p.recv_b);
        expect_pattern(p.target_bytes, 0, 0, 0);
        CHECK(p.a->state == IBV_QPS_RTS && p.b->state == IBV_QPS_RTS);
        recv_error(p.b, &recv, ENOMEM, &recv);
        expect_wc(p.send_a, p.a, ID(101), IBV_WC_SUCCESS, IBV_WC_RDMA_WRITE, 0);
        expect_pattern(p.target_bytes, 0, 0, 0);
    }
    /* In per-WR signaling mode both WRITE WCs are still occupying A's CQ. */
    expect_wc(p.recv_b, p.b, ID(104), IBV_WC_SUCCESS, IBV_WC_RECV, 5);
    expect_pattern(p.target_bytes, 7, 5, 3);
    if (!sig_all)
        expect_wc(p.send_a, p.a, ID(101), IBV_WC_SUCCESS, IBV_WC_RDMA_WRITE, 0);
    expect_wc(p.send_a, p.a, ID(102), IBV_WC_SUCCESS, IBV_WC_RDMA_WRITE, 0);
    if (sig_all)
        expect_wc(p.send_a, p.a, ID(103), IBV_WC_SUCCESS, IBV_WC_SEND, 0);
    CHECK(p.a->state == IBV_QPS_RTS && p.b->state == IBV_QPS_RTS);
    all_empty(&p);
    close_pair(&p);
}

static void expect_sender_flushes(const struct pair *p)
{
    expect_wc(p->send_a, p->a, ID(111), IBV_WC_SUCCESS, IBV_WC_RDMA_WRITE, 0);
    expect_wc(p->send_a, p->a, ID(112), IBV_WC_REM_INV_REQ_ERR, 0, 0);
    expect_wc(p->send_a, p->a, ID(113), IBV_WC_WR_FLUSH_ERR, 0, 0);
    expect_wc(p->send_a, p->a, ID(114), IBV_WC_WR_FLUSH_ERR, 0, 0);
    expect_empty(p->send_a);
}

static void check_independent_flushes(int drain_sq_first)
{
    struct pair p;
    const struct cq_depths depths = {2, 2, 2, 2};
    open_pair_with_cqs(&p, 4, 4, 0, depths, IBV_ACCESS_REMOTE_WRITE, IBV_ACCESS_LOCAL_WRITE);
    connect_pair(&p);
    struct ibv_sge a_target = sge_at(p.source, 20, 4);
    struct ibv_sge b_short = sge_at(p.target, 0, 2);
    struct ibv_sge b_large = sge_at(p.target, 8, 10);
    struct ibv_recv_wr a_recvs[3];
    struct ibv_recv_wr b_recvs[4];
    for (size_t i = 0; i < 3; ++i) {
        a_recvs[i] = recv_wr(ID(115) + i, &a_target);
        a_recvs[i].next = i == 2 ? NULL : &a_recvs[i + 1];
    }
    for (size_t i = 0; i < 4; ++i) {
        b_recvs[i] = recv_wr(ID(116) + i, i == 0 ? &b_short : &b_large);
        b_recvs[i].next = i == 3 ? NULL : &b_recvs[i + 1];
    }
    recv_ok(p.a, a_recvs);
    recv_ok(p.b, b_recvs);
    struct ibv_sge source = sge_at(p.source, 3, 5);
    struct ibv_send_wr sends[] = {
        write_wr(ID(111), &source, p.write_target), send_wr(ID(112), &source, 0),
        write_wr(ID(113), &source, p.write_target), send_wr(ID(114), &source, 0),
    };
    sends[2].send_flags = 0;
    sends[2].wr.rdma.remote_addr += 10;
    for (size_t i = 0; i < 3; ++i)
        sends[i].next = &sends[i + 1];
    send_ok(p.a, sends);
    expect_empty(p.send_b);
    CHECK(p.a->state == IBV_QPS_ERR && p.b->state == IBV_QPS_ERR);
    send_error(p.a, sends, EINVAL, &sends[0]);
    send_error(p.b, sends, EINVAL, &sends[0]);
    recv_error(p.a, a_recvs, EINVAL, &a_recvs[0]);
    recv_error(p.b, b_recvs, EINVAL, &b_recvs[0]);

    /* Each run drains one side of A while its other CQ still holds two WCs. */
    if (drain_sq_first)
        expect_sender_flushes(&p);
    for (size_t i = 0; i < 3; ++i)
        expect_wc(p.recv_a, p.a, ID(115) + i, IBV_WC_WR_FLUSH_ERR, 0, 0);
    expect_empty(p.recv_a);
    if (!drain_sq_first)
        expect_sender_flushes(&p);
    expect_wc(p.recv_b, p.b, ID(116), IBV_WC_LOC_LEN_ERR, 0, 0);
    for (size_t i = 1; i < 4; ++i)
        expect_wc(p.recv_b, p.b, ID(116) + i, IBV_WC_WR_FLUSH_ERR, 0, 0);
    all_empty(&p);
    expect_pattern(p.write_bytes, 11, 5, 3);
    expect_pattern(p.target_bytes, 0, 0, 0);
    expect_pattern(p.source_bytes, 0, PAYLOAD, 0);
    close_pair(&p);
}

static void check_teardown_reuse(int destroy_peer_first)
{
    struct pair p;
    const struct cq_depths depths = {2, 2, 2, 2};
    open_pair_with_cqs(&p, 3, 1, 0, depths, IBV_ACCESS_REMOTE_WRITE, IBV_ACCESS_LOCAL_WRITE);
    connect_pair(&p);
    struct ibv_sge old_target = sge_at(p.target, 1, 7);
    struct ibv_recv_wr old_recv = recv_wr(ID(121), &old_target);
    recv_ok(p.b, &old_recv);

    struct ibv_mr *stale = ibv_reg_mr(p.pd_b, p.write_target->addr, PAYLOAD, WRITE_ACCESS);
    CHECK(stale != NULL);
    struct ibv_sge source = sge_at(p.source, 3, 5);
    struct ibv_send_wr writes[] = {
        write_wr(ID(122), &source, p.write_target), write_wr(ID(123), &source, stale),
        write_wr(ID(124), &source, p.write_target),
    };
    writes[1].send_flags = 0;
    writes[2].send_flags = 0;
    writes[2].wr.rdma.remote_addr += 10;
    writes[0].next = &writes[1];
    writes[1].next = &writes[2];
    send_ok(p.a, writes);
    CHECK(ibv_dereg_mr(stale) == 0);
    expect_empty(p.recv_b);
    CHECK(p.a->state == IBV_QPS_ERR && p.b->state == IBV_QPS_RTS);
    send_error(p.a, writes, EINVAL, &writes[0]);
    recv_error(p.a, &old_recv, EINVAL, &old_recv);
    expect_wc(p.send_a, p.a, ID(122), IBV_WC_SUCCESS, IBV_WC_RDMA_WRITE, 0);
    expect_wc(p.send_a, p.a, ID(123), IBV_WC_REM_ACCESS_ERR, 0, 0);
    expect_wc(p.send_a, p.a, ID(124), IBV_WC_WR_FLUSH_ERR, 0, 0);
    all_empty(&p);
    recv_error(p.b, &old_recv, ENOMEM, &old_recv);
    expect_pattern(p.write_bytes, 11, 5, 3);
    expect_pattern(p.target_bytes, 0, 0, 0);
    expect_pattern(p.source_bytes, 0, PAYLOAD, 0);

    uint32_t old_qpns[] = {p.a->qp_num, p.b->qp_num};
    uint32_t old_keys[] = {p.source->lkey, p.source->rkey, p.target->lkey, p.target->rkey,
                           p.write_target->lkey, p.write_target->rkey};
    struct ibv_qp *first = destroy_peer_first ? p.b : p.a;
    struct ibv_qp *second = destroy_peer_first ? p.a : p.b;
    CHECK(ibv_destroy_qp(first) == 0);
    CHECK(ibv_destroy_qp(second) == 0);
    all_empty(&p);
    deregister_buffers(&p);

    memset(p.write_bytes, FILL, STORAGE);
    for (size_t i = 0; i < 5; ++i)
        p.source_bytes[GUARD + 20 + i] = (unsigned char)(200 + i);
    register_buffers(&p, IBV_ACCESS_LOCAL_WRITE);
    uint32_t new_keys[] = {p.source->lkey, p.source->rkey, p.target->lkey, p.target->rkey,
                           p.write_target->lkey, p.write_target->rkey};
    for (size_t i = 0; i < sizeof(old_keys) / sizeof(old_keys[0]); ++i) {
        CHECK(new_keys[i] != 0);
        for (size_t j = 0; j < sizeof(old_keys) / sizeof(old_keys[0]); ++j)
            CHECK(new_keys[i] != old_keys[j]);
    }
    p.a = create_qp(p.pd_a, p.send_a, p.recv_a, 3, 1, 0, 0);
    p.b = create_qp(p.pd_b, p.send_b, p.recv_b, 3, 1, 0, IBV_ACCESS_REMOTE_WRITE);
    CHECK(p.a->qp_num != p.b->qp_num);
    for (size_t i = 0; i < 2; ++i)
        CHECK(p.a->qp_num != old_qpns[i] && p.b->qp_num != old_qpns[i]);
    connect_pair(&p);
    struct ibv_sge target = sge_at(p.target, 17, 7);
    struct ibv_recv_wr recv = recv_wr(ID(125), &target);
    recv_ok(p.b, &recv);
    source = sge_at(p.source, 20, 5);
    struct ibv_send_wr send = send_wr(ID(126), &source, IBV_SEND_SIGNALED);
    send_ok(p.a, &send);
    expect_wc(p.recv_b, p.b, ID(125), IBV_WC_SUCCESS, IBV_WC_RECV, 5);
    expect_wc(p.send_a, p.a, ID(126), IBV_WC_SUCCESS, IBV_WC_SEND, 0);
    expect_pattern(p.target_bytes, 17, 5, 200);
    expect_pattern(p.write_bytes, 0, 0, 0);
    all_empty(&p);
    close_pair(&p);
}

int main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "--demo") == 0) {
        check_write_then_send(0);
        puts("softverbs0 port 1 active");
        puts("WRITE verified bytes 3-7 at B offsets 11-15 (sender completion only)");
        puts("SEND/RECV verified 6- and 5-byte messages and completion IDs");
        return EXIT_SUCCESS;
    }
    if (argc != 1) {
        fprintf(stderr, "Usage: %s [--demo]\n", argv[0]);
        return EXIT_FAILURE;
    }
    check_write_then_send(0);
    check_write_then_send(1);
    check_receive_admission();
    for (enum receive_fault fault = NO_RECEIVE; fault < FAULT_COUNT; ++fault)
        check_fault(fault);
    check_shared_cq(0);
    check_shared_cq(1);
    check_independent_capacity();
    check_full_receiver_cq(0);
    check_full_receiver_cq(1);
    check_stale_receive_while_blocked();
    check_full_sender_cq(0);
    check_full_sender_cq(1);
    check_independent_flushes(0);
    check_independent_flushes(1);
    for (int round = 0; round < 8; ++round)
        check_teardown_reuse(round % 2);
    puts("softverbs0 SEND and receive matching checks passed");
    return EXIT_SUCCESS;
}
