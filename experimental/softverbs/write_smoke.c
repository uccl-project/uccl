#include <errno.h>
#include <stdint.h>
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
    PAYLOAD_SIZE = 32,
    GUARD = 4,
    BUFFER_SIZE = PAYLOAD_SIZE + 2 * GUARD,
    FILL = 0xa5,
};

#define CHECK(condition)                                                      \
    do {                                                                      \
        if (!(condition)) {                                                   \
            fprintf(stderr, "write check failed at line %d (%s)\n",           \
                    __LINE__, #condition);                                    \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

struct endpoint {
    struct ibv_cq *send;
    struct ibv_cq *recv;
    struct ibv_pd *pd;
    struct ibv_qp *qp;
    struct ibv_mr *mr;
    unsigned char buffer[BUFFER_SIZE];
};

struct pair {
    struct ibv_context *context;
    struct endpoint a;
    struct endpoint b;
};

static struct ibv_qp *create_qp(struct endpoint *ep, uint32_t depth, int sig_all, int access)
{
    struct ibv_qp_init_attr init = {
        .qp_type = IBV_QPT_RC, .send_cq = ep->send, .recv_cq = ep->recv,
        .cap = { .max_send_wr = depth, .max_recv_wr = 1 }, .sq_sig_all = sig_all,
    };
    struct ibv_qp *qp = ibv_create_qp(ep->pd, &init);
    CHECK(qp != NULL && init.cap.max_send_wr == depth);
    struct ibv_qp_attr attr = {
        .qp_state = IBV_QPS_INIT, .port_num = 1, .qp_access_flags = access,
    };
    CHECK(ibv_modify_qp(qp, &attr, INIT_MASK) == 0);
    return qp;
}

static void open_endpoint(struct endpoint *ep, struct ibv_context *context,
                          int cq_depth, uint32_t sq_depth, int sig_all, int qp_access, int mr_access)
{
    ep->send = ibv_create_cq(context, cq_depth, NULL, NULL, 0);
    ep->recv = ibv_create_cq(context, 2, NULL, NULL, 0);
    ep->pd = ibv_alloc_pd(context);
    CHECK(ep->send != NULL && ep->recv != NULL && ep->pd != NULL);
    memset(ep->buffer, FILL, sizeof(ep->buffer));
    ep->mr = ibv_reg_mr(ep->pd, ep->buffer + GUARD, PAYLOAD_SIZE, mr_access);
    CHECK(ep->mr != NULL);
    ep->qp = create_qp(ep, sq_depth, sig_all, qp_access);
}

static void connect_qp(struct ibv_qp *qp, uint32_t dest_qpn, int ready_to_send)
{
    struct ibv_qp_attr attr = {
        .qp_state = IBV_QPS_RTR, .path_mtu = IBV_MTU_1024, .dest_qp_num = dest_qpn,
        .ah_attr = { .port_num = 1, .dlid = 1 },
    };
    CHECK(ibv_modify_qp(qp, &attr, RTR_MASK) == 0);
    if (ready_to_send) {
        attr = (struct ibv_qp_attr){ .qp_state = IBV_QPS_RTS };
        CHECK(ibv_modify_qp(qp, &attr, RTS_MASK) == 0);
    }
}

static void open_pair(struct pair *p, uint32_t sq_depth, int cq_depth, int sig_all,
                      int qp_access, int mr_access, enum ibv_qp_state b_state)
{
    int count;
    struct ibv_device **list = ibv_get_device_list(&count);
    CHECK(list != NULL && count == 1 && strcmp(list[0]->name, "softverbs0") == 0);
    p->context = ibv_open_device(list[0]);
    ibv_free_device_list(list);
    CHECK(p->context != NULL);
    open_endpoint(&p->a, p->context, cq_depth, sq_depth, sig_all, IBV_ACCESS_REMOTE_WRITE, WRITE_ACCESS);
    open_endpoint(&p->b, p->context, 4, 4, 0, qp_access, mr_access);
    for (size_t i = 0; i < PAYLOAD_SIZE; ++i)
        p->a.buffer[GUARD + i] = (unsigned char)i;
    connect_qp(p->a.qp, p->b.qp->qp_num, 1);
    if (b_state != IBV_QPS_INIT)
        connect_qp(p->b.qp, p->a.qp->qp_num, b_state == IBV_QPS_RTS);
}

static void close_endpoint(struct endpoint *ep)
{
    CHECK(ibv_destroy_qp(ep->qp) == 0);
    CHECK(ibv_dereg_mr(ep->mr) == 0);
    CHECK(ibv_dealloc_pd(ep->pd) == 0);
    CHECK(ibv_destroy_cq(ep->send) == 0);
    CHECK(ibv_destroy_cq(ep->recv) == 0);
}

static void close_pair(struct pair *p)
{
    close_endpoint(&p->a);
    close_endpoint(&p->b);
    CHECK(ibv_close_device(p->context) == 0);
}

/* Retain the system header's inline paths for inspection in the executable. */
__attribute__((noinline))
static int poll_via_header(struct ibv_cq *cq, int count, struct ibv_wc *wc)
{
    return ibv_poll_cq(cq, count, wc);
}

__attribute__((noinline))
static int post_via_header(struct ibv_qp *qp, struct ibv_send_wr *wr, struct ibv_send_wr **bad)
{
    return ibv_post_send(qp, wr, bad);
}

static struct ibv_send_wr make_write(uint64_t id, struct ibv_sge *sge,
                                     const struct ibv_mr *dst, size_t dst_offset, unsigned int flags)
{
    return (struct ibv_send_wr){
        .wr_id = id, .sg_list = sge, .num_sge = 1, .opcode = IBV_WR_RDMA_WRITE, .send_flags = flags,
        .wr.rdma = { .remote_addr = (uintptr_t)dst->addr + dst_offset, .rkey = dst->rkey },
    };
}

static struct ibv_sge source_at(const struct ibv_mr *mr, size_t offset, uint32_t length)
{
    return (struct ibv_sge){ .addr = (uintptr_t)mr->addr + offset, .length = length, .lkey = mr->lkey };
}

static void post_ok(struct ibv_qp *qp, struct ibv_send_wr *wr)
{
    struct ibv_send_wr *bad = wr;
    CHECK(post_via_header(qp, wr, &bad) == 0 && bad == NULL);
}

static void expect_post_error(struct ibv_qp *qp, struct ibv_send_wr *wr, int error,
                              struct ibv_send_wr *first_bad)
{
    struct ibv_send_wr *bad = NULL;
    CHECK(post_via_header(qp, wr, &bad) == error && bad == first_bad);
}

static void empty(struct ibv_cq *cq)
{
    struct ibv_wc wc;
    unsigned char expected[sizeof(wc)];
    memset(&wc, FILL, sizeof(wc));
    memset(expected, FILL, sizeof(expected));
    CHECK(poll_via_header(cq, 1, &wc) == 0 && memcmp(&wc, expected, sizeof(wc)) == 0);
}

static void all_empty(const struct pair *p)
{
    empty(p->a.recv);
    empty(p->b.recv);
    empty(p->a.send);
    empty(p->b.send);
}

static void check_wc(const struct ibv_wc *wc, uint64_t id, uint32_t qpn, enum ibv_wc_status status)
{
    CHECK(wc->wr_id == id && wc->qp_num == qpn && wc->status == status && wc->vendor_err == 0);
    if (status == IBV_WC_SUCCESS)
        CHECK(wc->opcode == IBV_WC_RDMA_WRITE);
}

static void poll_one(const struct endpoint *ep, uint64_t id, enum ibv_wc_status status)
{
    struct ibv_wc wc;
    CHECK(poll_via_header(ep->send, 1, &wc) == 1);
    check_wc(&wc, id, ep->qp->qp_num, status);
}

static void check_pattern(const struct endpoint *ep, size_t offset, size_t length, unsigned int first_byte)
{
    for (size_t i = 0; i < BUFFER_SIZE; ++i) {
        size_t start = GUARD + offset;
        unsigned int expected = i >= start && i - start < length ? first_byte + (unsigned int)(i - start) : FILL;
        CHECK(ep->buffer[i] == expected);
    }
}

static void check_first_write(void)
{
    struct pair p;
    open_pair(&p, 4, 4, 0, IBV_ACCESS_REMOTE_WRITE, WRITE_ACCESS, IBV_QPS_RTR);
    CHECK(ibv_dereg_mr(p.a.mr) == 0);
    p.a.mr = ibv_reg_mr(p.a.pd, p.a.buffer + GUARD, PAYLOAD_SIZE, 0);
    CHECK(p.a.mr != NULL);
    struct ibv_sge sge = source_at(p.a.mr, 3, 5);
    struct ibv_send_wr wr = make_write(101, &sge, p.b.mr, 11, IBV_SEND_SIGNALED);
    post_ok(p.a.qp, &wr);
    memset(&wr, 0, sizeof(wr));
    memset(&sge, 0, sizeof(sge));
    struct ibv_wc invalid_poll;
    CHECK(poll_via_header(p.a.send, 0, NULL) == 0);
    CHECK(poll_via_header(p.b.recv, -1, &invalid_poll) == -EINVAL);
    CHECK(poll_via_header(p.b.send, 1, NULL) == -EINVAL);
    struct ibv_cq copied_cq = *p.b.recv;
    CHECK(poll_via_header(&copied_cq, 1, &invalid_poll) == -EINVAL);
    check_pattern(&p.b, 0, 0, 0);

    empty(p.b.recv);
    check_pattern(&p.b, 11, 5, 3);
    check_pattern(&p.a, 0, PAYLOAD_SIZE, 0);
    poll_one(&p.a, 101, IBV_WC_SUCCESS);
    all_empty(&p);
    close_pair(&p);
}

static void check_signaling(int sig_all)
{
    struct pair p;
    open_pair(&p, 4, 4, sig_all, IBV_ACCESS_REMOTE_WRITE, WRITE_ACCESS, IBV_QPS_RTS);
    struct ibv_sge sges[] = { source_at(p.a.mr, 0, 3), source_at(p.a.mr, 3, 4) };
    struct ibv_send_wr wrs[] = {
        make_write(201, &sges[0], p.b.mr, 6, 0),
        make_write(202, &sges[1], p.b.mr, 9, IBV_SEND_SIGNALED),
        make_write(203, &sges[0], p.a.mr, 20, IBV_SEND_SIGNALED),
    };
    struct ibv_sge reverse_source = source_at(p.b.mr, 24, 3);
    wrs[2].sg_list = &reverse_source;
    wrs[0].next = &wrs[1];
    post_ok(p.a.qp, wrs);
    post_ok(p.b.qp, &wrs[2]);
    empty(p.a.recv);
    check_pattern(&p.b, 6, 7, 0);
    CHECK(p.a.buffer[GUARD + 19] == 19 && p.a.buffer[GUARD + 23] == 23);
    for (size_t i = 20; i < 23; ++i)
        CHECK(p.a.buffer[GUARD + i] == FILL);
    poll_one(&p.b, 203, IBV_WC_SUCCESS);
    if (sig_all)
        poll_one(&p.a, 201, IBV_WC_SUCCESS);
    poll_one(&p.a, 202, IBV_WC_SUCCESS);
    all_empty(&p);
    close_pair(&p);
}

static void check_invalid_posts(void)
{
    struct pair p;
    open_pair(&p, 3, 4, 0, IBV_ACCESS_REMOTE_WRITE, WRITE_ACCESS, IBV_QPS_RTS);
    struct ibv_sge sge = source_at(p.a.mr, 0, 1);
    struct ibv_send_wr prefix = make_write(301, &sge, p.b.mr, 6, IBV_SEND_SIGNALED);
    struct ibv_send_wr bad = make_write(302, &sge, p.b.mr, 7, IBV_SEND_SIGNALED);
    struct ibv_send_wr suffix = make_write(303, &sge, p.b.mr, 8, IBV_SEND_SIGNALED);
    bad.next = &suffix;
    bad.opcode = IBV_WR_RDMA_READ;
    expect_post_error(p.a.qp, &bad, EOPNOTSUPP, &bad);
    all_empty(&p);
    check_pattern(&p.b, 0, 0, 0);

    prefix.next = &bad;
    expect_post_error(p.a.qp, &prefix, EOPNOTSUPP, &bad);
    bad.opcode = IBV_WR_RDMA_WRITE;
    bad.send_flags = IBV_SEND_INLINE;
    expect_post_error(p.a.qp, &bad, EINVAL, &bad);
    bad.send_flags = IBV_SEND_SIGNALED;
    bad.num_sge = 2;
    expect_post_error(p.a.qp, &bad, EINVAL, &bad);
    bad.num_sge = 0;
    expect_post_error(p.a.qp, &bad, EINVAL, &bad);
    bad.num_sge = 1;
    bad.sg_list = NULL;
    expect_post_error(p.a.qp, &bad, EINVAL, &bad);
    bad.sg_list = &sge;
    sge.length = 0;
    expect_post_error(p.a.qp, &bad, EINVAL, &bad);
    sge.length = 1;
    CHECK(p.a.qp->state == IBV_QPS_RTS);
    check_pattern(&p.b, 0, 0, 0);

    poll_one(&p.a, 301, IBV_WC_SUCCESS);
    all_empty(&p);
    check_pattern(&p.b, 6, 1, 0);
    post_ok(p.a.qp, &bad);
    struct ibv_wc batch[3];
    CHECK(poll_via_header(p.a.send, 3, batch) == 2);
    check_wc(&batch[0], 302, p.a.qp->qp_num, IBV_WC_SUCCESS);
    check_wc(&batch[1], 303, p.a.qp->qp_num, IBV_WC_SUCCESS);
    CHECK(p.b.buffer[GUARD + 7] == 0 && p.b.buffer[GUARD + 8] == 0);
    all_empty(&p);
    close_pair(&p);
}

static void check_sq_capacity(void)
{
    struct pair p;
    open_pair(&p, 1, 2, 0, IBV_ACCESS_REMOTE_WRITE, WRITE_ACCESS, IBV_QPS_RTS);
    struct ibv_sge sge = source_at(p.a.mr, PAYLOAD_SIZE - 1, 1);
    struct ibv_send_wr a = make_write(401, &sge, p.b.mr, PAYLOAD_SIZE - 1, IBV_SEND_SIGNALED);
    struct ibv_send_wr b = make_write(402, &sge, p.b.mr, 0, IBV_SEND_SIGNALED);
    a.next = &b;
    expect_post_error(p.a.qp, &a, ENOMEM, &b);
    poll_one(&p.a, 401, IBV_WC_SUCCESS);
    check_pattern(&p.b, PAYLOAD_SIZE - 1, 1, PAYLOAD_SIZE - 1);
    post_ok(p.a.qp, &b);
    poll_one(&p.a, 402, IBV_WC_SUCCESS);
    CHECK(p.b.buffer[GUARD] == PAYLOAD_SIZE - 1);
    all_empty(&p);
    close_pair(&p);

    open_pair(&p, 0, 2, 0, IBV_ACCESS_REMOTE_WRITE, WRITE_ACCESS, IBV_QPS_RTS);
    sge = source_at(p.a.mr, 0, 1);
    a = make_write(403, &sge, p.b.mr, 0, 0);
    expect_post_error(p.a.qp, &a, ENOMEM, &a);
    all_empty(&p);
    check_pattern(&p.b, 0, 0, 0);
    close_pair(&p);
}

static void check_alias(void)
{
    struct pair p;
    open_pair(&p, 4, 4, 0, IBV_ACCESS_REMOTE_WRITE, WRITE_ACCESS, IBV_QPS_RTS);
    struct ibv_mr *alias = ibv_reg_mr(p.b.pd, p.a.mr->addr, PAYLOAD_SIZE, WRITE_ACCESS);
    CHECK(alias != NULL);
    struct ibv_sge sge = source_at(p.a.mr, 0, 14);
    struct ibv_send_wr wr = make_write(501, &sge, alias, 2, IBV_SEND_SIGNALED);
    post_ok(p.a.qp, &wr);
    poll_one(&p.a, 501, IBV_WC_SUCCESS);
    for (size_t i = 0; i < PAYLOAD_SIZE; ++i)
        CHECK(p.a.buffer[GUARD + i] == (i >= 2 && i < 16 ? i - 2 : i));
    for (size_t i = 0; i < GUARD; ++i)
        CHECK(p.a.buffer[i] == FILL && p.a.buffer[GUARD + PAYLOAD_SIZE + i] == FILL);
    check_pattern(&p.b, 0, 0, 0);
    CHECK(ibv_dereg_mr(alias) == 0);
    all_empty(&p);
    close_pair(&p);
}

enum protection_case {
    FOREIGN_LKEY,
    FOREIGN_RKEY,
    WRONG_KEY_KIND,
    MISSING_LKEY,
    STALE_LKEY,
    STALE_RKEY,
    LOCAL_BEFORE,
    LOCAL_OVERRUN,
    REMOTE_OVERRUN,
    LOCAL_WRAP,
    REMOTE_WRAP,
    MR_DENIED,
    QP_DENIED,
    PEER_INIT,
    PEER_REMOVED,
    PEER_REPLACED,
    PEER_NOT_RECIPROCAL,
    LOCAL_BEFORE_PEER,
    QP_BEFORE_RKEY,
    PROTECTION_CASES,
};

static void check_protection(enum protection_case which)
{
    static const enum ibv_wc_status expected[PROTECTION_CASES] = {
        [FOREIGN_LKEY] = IBV_WC_LOC_PROT_ERR,
        [FOREIGN_RKEY] = IBV_WC_REM_ACCESS_ERR,
        [WRONG_KEY_KIND] = IBV_WC_REM_ACCESS_ERR,
        [MISSING_LKEY] = IBV_WC_LOC_PROT_ERR,
        [STALE_LKEY] = IBV_WC_LOC_PROT_ERR,
        [STALE_RKEY] = IBV_WC_REM_ACCESS_ERR,
        [LOCAL_BEFORE] = IBV_WC_LOC_PROT_ERR,
        [LOCAL_OVERRUN] = IBV_WC_LOC_PROT_ERR,
        [REMOTE_OVERRUN] = IBV_WC_REM_ACCESS_ERR,
        [LOCAL_WRAP] = IBV_WC_LOC_PROT_ERR,
        [REMOTE_WRAP] = IBV_WC_REM_ACCESS_ERR,
        [MR_DENIED] = IBV_WC_REM_ACCESS_ERR,
        [QP_DENIED] = IBV_WC_REM_INV_REQ_ERR,
        [PEER_INIT] = IBV_WC_RETRY_EXC_ERR,
        [PEER_REMOVED] = IBV_WC_RETRY_EXC_ERR,
        [PEER_REPLACED] = IBV_WC_RETRY_EXC_ERR,
        [PEER_NOT_RECIPROCAL] = IBV_WC_RETRY_EXC_ERR,
        [LOCAL_BEFORE_PEER] = IBV_WC_LOC_PROT_ERR,
        [QP_BEFORE_RKEY] = IBV_WC_REM_INV_REQ_ERR,
    };
    struct pair p;
    int qp_access = which == QP_DENIED || which == QP_BEFORE_RKEY ? 0 : IBV_ACCESS_REMOTE_WRITE;
    int mr_access = which == MR_DENIED ? IBV_ACCESS_LOCAL_WRITE : WRITE_ACCESS;
    enum ibv_qp_state b_state = which == PEER_INIT || which == LOCAL_BEFORE_PEER ?
                               IBV_QPS_INIT : IBV_QPS_RTS;
    open_pair(&p, 2, 4, 0, qp_access, mr_access, b_state);

    if (which == PEER_NOT_RECIPROCAL) {
        uint32_t old_qpn = p.a.qp->qp_num;
        CHECK(ibv_destroy_qp(p.a.qp) == 0);
        p.a.qp = create_qp(&p.a, 2, 0, IBV_ACCESS_REMOTE_WRITE);
        CHECK(p.a.qp->qp_num != old_qpn);
        connect_qp(p.a.qp, p.b.qp->qp_num, 1);
    }

    struct ibv_pd *third = NULL;
    struct ibv_mr *foreign = NULL;
    if (which == FOREIGN_LKEY || which == FOREIGN_RKEY) {
        third = ibv_alloc_pd(p.context);
        CHECK(third != NULL);
        struct ibv_mr *original = which == FOREIGN_LKEY ? p.a.mr : p.b.mr;
        foreign = ibv_reg_mr(third, original->addr, original->length, WRITE_ACCESS);
        CHECK(foreign != NULL);
    }

    struct ibv_sge sge = source_at(p.a.mr, 3, 5);
    uint64_t id = 601U + (unsigned int)which;
    struct ibv_send_wr wr = make_write(id, &sge, p.b.mr, 11, 0);
    switch (which) {
    case FOREIGN_LKEY:
        sge.lkey = foreign->lkey;
        break;
    case FOREIGN_RKEY:
        wr.wr.rdma.rkey = foreign->rkey;
        break;
    case WRONG_KEY_KIND:
        wr.wr.rdma.rkey = p.b.mr->lkey;
        break;
    case MISSING_LKEY:
    case LOCAL_BEFORE_PEER:
        sge.lkey = 0;
        break;
    case QP_BEFORE_RKEY:
        wr.wr.rdma.rkey = 0;
        break;
    case LOCAL_BEFORE:
        sge.addr = (uintptr_t)p.a.mr->addr - 1;
        break;
    case LOCAL_OVERRUN:
        sge.addr = (uintptr_t)p.a.mr->addr + PAYLOAD_SIZE - 4;
        break;
    case REMOTE_OVERRUN:
        wr.wr.rdma.remote_addr = (uintptr_t)p.b.mr->addr + PAYLOAD_SIZE - 4;
        break;
    case LOCAL_WRAP:
        sge.addr = UINT64_MAX - 2;
        break;
    case REMOTE_WRAP:
        wr.wr.rdma.remote_addr = UINT64_MAX - 2;
        break;
    default:
        break;
    }
    post_ok(p.a.qp, &wr);
    if (which == STALE_LKEY || which == STALE_RKEY) {
        struct endpoint *ep = which == STALE_LKEY ? &p.a : &p.b;
        uint32_t old_lkey = ep->mr->lkey;
        uint32_t old_rkey = ep->mr->rkey;
        CHECK(ibv_dereg_mr(ep->mr) == 0);
        ep->mr = ibv_reg_mr(ep->pd, ep->buffer + GUARD, PAYLOAD_SIZE, WRITE_ACCESS);
        CHECK(ep->mr != NULL && ep->mr->lkey != old_lkey && ep->mr->rkey != old_rkey);
    }
    if (which == PEER_REMOVED || which == PEER_REPLACED) {
        uint32_t old_qpn = p.b.qp->qp_num;
        CHECK(ibv_destroy_qp(p.b.qp) == 0);
        p.b.qp = NULL;
        if (which == PEER_REPLACED) {
            p.b.qp = create_qp(&p.b, 4, 0, IBV_ACCESS_REMOTE_WRITE);
            CHECK(p.b.qp->qp_num != old_qpn);
            connect_qp(p.b.qp, p.a.qp->qp_num, 1);
        }
    }
    CHECK(p.a.qp->state == IBV_QPS_RTS);
    check_pattern(&p.b, 0, 0, 0);
    poll_one(&p.a, id, expected[which]);
    CHECK(p.a.qp->state == IBV_QPS_ERR);
    if (p.b.qp != NULL)
        CHECK(p.b.qp->state == b_state);
    expect_post_error(p.a.qp, &wr, EINVAL, &wr);
    struct ibv_recv_wr recv = { .wr_id = 699 };
    struct ibv_recv_wr *bad_recv = NULL;
    CHECK(ibv_post_recv(p.a.qp, &recv, &bad_recv) == EINVAL && bad_recv == &recv);
    CHECK(ibv_modify_qp(p.a.qp, &(struct ibv_qp_attr){ .qp_state = IBV_QPS_INIT, .port_num = 1 },
                       INIT_MASK) == EINVAL && p.a.qp->state == IBV_QPS_ERR);
    all_empty(&p);
    check_pattern(&p.a, 0, PAYLOAD_SIZE, 0);
    check_pattern(&p.b, 0, 0, 0);
    if (foreign != NULL) {
        CHECK(ibv_dereg_mr(foreign) == 0);
        CHECK(ibv_dealloc_pd(third) == 0);
    }
    if (p.b.qp == NULL)
        p.b.qp = create_qp(&p.b, 0, 0, 0);
    close_pair(&p);
}

static void check_flush(int cq_depth)
{
    struct pair p;
    open_pair(&p, 3, cq_depth, 0, IBV_ACCESS_REMOTE_WRITE, WRITE_ACCESS, IBV_QPS_RTS);
    struct ibv_sge sge = source_at(p.a.mr, 3, 5);
    struct ibv_mr *stale = ibv_reg_mr(p.b.pd, p.b.mr->addr, PAYLOAD_SIZE, WRITE_ACCESS);
    CHECK(stale != NULL);
    const uint64_t success_id = UINT64_C(0x1000002bd);
    const uint64_t error_id = UINT64_C(0x2000002bd);
    const uint64_t flush_id = UINT64_C(0x3000002bd);
    struct ibv_send_wr wrs[] = {
        make_write(success_id, &sge, p.b.mr, 11, IBV_SEND_SIGNALED),
        make_write(error_id, &sge, stale, 21, 0),
        make_write(flush_id, &sge, p.b.mr, 26, 0),
    };
    wrs[0].next = &wrs[1];
    wrs[1].next = &wrs[2];
    post_ok(p.a.qp, wrs);
    CHECK(ibv_dereg_mr(stale) == 0);
    empty(p.b.recv);
    CHECK(p.a.qp->state == IBV_QPS_ERR && p.b.qp->state == IBV_QPS_RTS);
    check_pattern(&p.b, 11, 5, 3);
    poll_one(&p.a, success_id, IBV_WC_SUCCESS);
    poll_one(&p.a, error_id, IBV_WC_REM_ACCESS_ERR);
    poll_one(&p.a, flush_id, IBV_WC_WR_FLUSH_ERR);
    all_empty(&p);
    check_pattern(&p.b, 11, 5, 3);
    close_pair(&p);
}

static void check_blocked_error(void)
{
    struct pair p;
    open_pair(&p, 4, 2, 0, IBV_ACCESS_REMOTE_WRITE, WRITE_ACCESS, IBV_QPS_RTS);
    struct ibv_sge sge = source_at(p.a.mr, 0, 3);
    struct ibv_mr *replace = ibv_reg_mr(p.b.pd, p.b.mr->addr, PAYLOAD_SIZE, WRITE_ACCESS);
    CHECK(replace != NULL);
    struct ibv_send_wr wrs[] = {
        make_write(801, &sge, p.b.mr, 0, IBV_SEND_SIGNALED),
        make_write(802, &sge, p.b.mr, 3, IBV_SEND_SIGNALED),
        make_write(803, &sge, p.b.mr, 6, 0),
        make_write(804, &sge, replace, 12, IBV_SEND_SIGNALED),
    };
    for (size_t i = 0; i < 3; ++i)
        wrs[i].next = &wrs[i + 1];
    post_ok(p.a.qp, wrs);
    empty(p.b.send);
    CHECK(p.a.qp->state == IBV_QPS_RTS);
    for (size_t i = 0; i < PAYLOAD_SIZE; ++i)
        CHECK(p.b.buffer[GUARD + i] == (i < 9 ? i % 3 : FILL));

    /* A blocked work request must recheck its registration when a CQ slot opens. */
    CHECK(ibv_dereg_mr(replace) == 0);
    empty(p.b.recv);
    CHECK(p.a.qp->state == IBV_QPS_RTS);
    poll_one(&p.a, 801, IBV_WC_SUCCESS);
    CHECK(p.a.qp->state == IBV_QPS_RTS);
    poll_one(&p.a, 802, IBV_WC_SUCCESS);
    CHECK(p.a.qp->state == IBV_QPS_ERR && p.b.qp->state == IBV_QPS_RTS);
    poll_one(&p.a, 804, IBV_WC_REM_ACCESS_ERR);
    for (size_t i = 0; i < PAYLOAD_SIZE; ++i)
        CHECK(p.b.buffer[GUARD + i] == (i < 9 ? i % 3 : FILL));
    for (size_t i = 0; i < GUARD; ++i)
        CHECK(p.b.buffer[i] == FILL && p.b.buffer[GUARD + PAYLOAD_SIZE + i] == FILL);
    all_empty(&p);
    close_pair(&p);
}

static void check_ring_reuse(void)
{
    struct pair p;
    open_pair(&p, 3, 2, 0, IBV_ACCESS_REMOTE_WRITE, WRITE_ACCESS, IBV_QPS_RTS);
    struct ibv_sge sges[5];
    struct ibv_send_wr wrs[5];
    for (size_t i = 0; i < 5; ++i) {
        sges[i] = source_at(p.a.mr, i, 1);
        wrs[i] = make_write(901 + i, &sges[i], p.b.mr, i, IBV_SEND_SIGNALED);
    }
    wrs[0].next = &wrs[1];
    wrs[1].next = &wrs[2];
    post_ok(p.a.qp, wrs);
    empty(p.b.recv);
    check_pattern(&p.b, 0, 2, 0);

    wrs[3].next = &wrs[4];
    post_ok(p.a.qp, &wrs[3]);
    expect_post_error(p.a.qp, &wrs[4], ENOMEM, &wrs[4]);
    empty(p.b.send);
    check_pattern(&p.b, 0, 2, 0);
    for (size_t i = 0; i < 5; ++i)
        poll_one(&p.a, 901 + i, IBV_WC_SUCCESS);
    check_pattern(&p.b, 0, 5, 0);
    all_empty(&p);
    close_pair(&p);
}

int main(void)
{
    check_first_write();
    check_signaling(0);
    check_signaling(1);
    check_invalid_posts();
    check_sq_capacity();
    check_alias();
    for (enum protection_case which = FOREIGN_LKEY; which < PROTECTION_CASES; ++which)
        check_protection(which);
    check_flush(4);
    check_flush(2);
    check_blocked_error();
    check_ring_reuse();
    puts("softverbs0 RDMA WRITE and completion checks passed");
    return EXIT_SUCCESS;
}
