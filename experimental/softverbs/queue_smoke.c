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
};

#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                    \
            fprintf(stderr, "queue check failed at line %d (%s)\n",             \
                    __LINE__, #condition);                                     \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

#define CHECK_CREATE_ERROR(call, error)                                        \
    do {                                                                       \
        errno = 0;                                                             \
        CHECK((call) == NULL && errno == (error));                              \
    } while (0)

static struct ibv_context *open_softverbs(void)
{
    int count = 0;
    struct ibv_device **list = ibv_get_device_list(&count);
    CHECK(list != NULL);
    struct ibv_context *context = NULL;
    for (int i = 0; i < count; ++i) {
        if (strcmp(list[i]->name, "softverbs0") == 0) {
            context = ibv_open_device(list[i]);
            break;
        }
    }
    ibv_free_device_list(list);
    CHECK(context != NULL);
    return context;
}

/* Retain a call site for inspection of the system header's inline dispatch. */
__attribute__((noinline))
static int poll_via_header(struct ibv_cq *cq, int count, struct ibv_wc *wc)
{
    return ibv_poll_cq(cq, count, wc);
}

static void check_empty(struct ibv_cq *cq)
{
    struct {
        unsigned char before[8];
        struct ibv_wc wc[8];
        unsigned char after[8];
    } guarded;
    unsigned char expected[sizeof(guarded)];
    memset(&guarded, 0xa5, sizeof(guarded));
    memset(expected, 0xa5, sizeof(expected));

    CHECK(poll_via_header(cq, 1, guarded.wc) == 0);
    CHECK(memcmp(&guarded, expected, sizeof(guarded)) == 0);
    CHECK(poll_via_header(cq, 8, guarded.wc) == 0);
    CHECK(memcmp(&guarded, expected, sizeof(guarded)) == 0);
    CHECK(poll_via_header(cq, 0, NULL) == 0);
    CHECK(poll_via_header(cq, -1, guarded.wc) == -EINVAL);
    CHECK(poll_via_header(cq, 1, NULL) == -EINVAL);
    CHECK(memcmp(&guarded, expected, sizeof(guarded)) == 0);
}

static struct ibv_qp_init_attr qp_request(struct ibv_cq *send, struct ibv_cq *recv)
{
    return (struct ibv_qp_init_attr){
        .send_cq = send,
        .recv_cq = recv,
        .qp_type = IBV_QPT_RC,
    };
}

static void reject_create(struct ibv_pd *pd, struct ibv_qp_init_attr attr, int error)
{
    unsigned char before[sizeof(attr)];
    memcpy(before, &attr, sizeof(before));
    CHECK_CREATE_ERROR(ibv_create_qp(pd, &attr), error);
    CHECK(memcmp(before, &attr, sizeof(before)) == 0);
}

static void reject_modify(struct ibv_qp *qp, struct ibv_qp_attr attr, int mask)
{
    unsigned char before[sizeof(*qp)];
    unsigned char request[sizeof(attr)];
    memcpy(before, qp, sizeof(before));
    memcpy(request, &attr, sizeof(request));
    CHECK(ibv_modify_qp(qp, &attr, mask) == EINVAL);
    CHECK(memcmp(before, qp, sizeof(before)) == 0);
    CHECK(memcmp(request, &attr, sizeof(request)) == 0);
}

static void check_rejected_masks(struct ibv_qp *qp, struct ibv_qp_attr valid, int mask)
{
    for (unsigned int bit = 1; bit <= (unsigned int)mask; bit <<= 1) {
        if ((unsigned int)mask & bit)
            reject_modify(qp, valid, (int)((unsigned int)mask & ~bit));
    }
    reject_modify(qp, valid, mask | IBV_QP_CAP);
}

static void check_posts(struct ibv_qp *qp, int send_error)
{
    unsigned char payload = 0xa5;
    struct ibv_sge sge = { .addr = (uintptr_t)&payload, .length = 1 };
    struct ibv_send_wr send_tail = { .wr_id = 2 };
    struct ibv_send_wr send = {
        .wr_id = 1, .next = &send_tail, .sg_list = &sge, .num_sge = 1,
        .opcode = send_error == EINVAL ? IBV_WR_SEND : IBV_WR_RDMA_READ,
    };
    struct ibv_recv_wr recv_tail = { .wr_id = 4 };
    struct ibv_recv_wr recv = {
        .wr_id = 3, .next = &recv_tail, .sg_list = &sge, .num_sge = 1,
    };
    if (qp->state != IBV_QPS_RESET)
        recv.num_sge = 0;
    struct ibv_send_wr *bad_send = NULL;
    struct ibv_recv_wr *bad_recv = NULL;

    CHECK(ibv_post_send(qp, &send, &bad_send) == send_error && bad_send == &send);
    CHECK(ibv_post_recv(qp, &recv, &bad_recv) == EINVAL && bad_recv == &recv);
    CHECK(ibv_post_send(qp, &send, NULL) == send_error);
    CHECK(ibv_post_recv(qp, &recv, NULL) == EINVAL);
    CHECK(payload == 0xa5 && send.next == &send_tail && recv.next == &recv_tail);
}

static void advance_init(struct ibv_qp *qp, unsigned int access)
{
    struct ibv_qp_attr attr = { .qp_state = IBV_QPS_INIT, .port_num = 1, .qp_access_flags = access };
    check_rejected_masks(qp, attr, INIT_MASK);

    struct ibv_qp_attr bad = attr;
    bad.qp_state = IBV_QPS_RTS;
    reject_modify(qp, bad, RTS_MASK);
    bad = attr;
    bad.port_num = 0;
    reject_modify(qp, bad, INIT_MASK);
    bad = attr;
    bad.pkey_index = 1;
    reject_modify(qp, bad, INIT_MASK);
    bad = attr;
    bad.qp_access_flags = IBV_ACCESS_REMOTE_READ;
    reject_modify(qp, bad, INIT_MASK);

    CHECK(ibv_modify_qp(qp, &attr, INIT_MASK) == 0 && qp->state == IBV_QPS_INIT);
}

static struct ibv_qp_attr rtr_attr(uint32_t peer, uint32_t psn)
{
    return (struct ibv_qp_attr){
        .qp_state = IBV_QPS_RTR, .path_mtu = IBV_MTU_1024, .dest_qp_num = peer, .rq_psn = psn,
        .ah_attr = { .dlid = 1, .port_num = 1 }, .min_rnr_timer = 12,
    };
}

static void advance_rtr(struct ibv_qp *qp, uint32_t peer, uint32_t psn)
{
    struct ibv_qp_attr attr = rtr_attr(peer, psn);
    check_rejected_masks(qp, attr, RTR_MASK);

    struct ibv_qp_attr bad = attr;
    bad.dest_qp_num = qp->qp_num;
    reject_modify(qp, bad, RTR_MASK);
    bad.dest_qp_num = 0;
    reject_modify(qp, bad, RTR_MASK);
    bad = attr;
    bad.path_mtu = (enum ibv_mtu)0;
    reject_modify(qp, bad, RTR_MASK);
    bad = attr;
    bad.ah_attr.port_num = 2;
    reject_modify(qp, bad, RTR_MASK);
    bad = attr;
    bad.max_dest_rd_atomic = 1;
    reject_modify(qp, bad, RTR_MASK);
    bad = attr;
    bad.rq_psn = 1U << 24;
    reject_modify(qp, bad, RTR_MASK);
    bad = attr;
    bad.min_rnr_timer = 32;
    reject_modify(qp, bad, RTR_MASK);

    CHECK(ibv_modify_qp(qp, &attr, RTR_MASK) == 0 && qp->state == IBV_QPS_RTR);
}

static void advance_rts(struct ibv_qp *qp, uint32_t psn)
{
    struct ibv_qp_attr attr = {
        .qp_state = IBV_QPS_RTS, .sq_psn = psn, .retry_cnt = 5, .rnr_retry = 7, .timeout = 14,
    };
    check_rejected_masks(qp, attr, RTS_MASK);

    struct ibv_qp_attr bad = attr;
    bad.sq_psn = 1U << 24;
    reject_modify(qp, bad, RTS_MASK);
    bad = attr;
    bad.max_rd_atomic = 1;
    reject_modify(qp, bad, RTS_MASK);
    bad = attr;
    bad.retry_cnt = 8;
    reject_modify(qp, bad, RTS_MASK);
    bad = attr;
    bad.rnr_retry = 8;
    reject_modify(qp, bad, RTS_MASK);
    bad = attr;
    bad.timeout = 32;
    reject_modify(qp, bad, RTS_MASK);

    CHECK(ibv_modify_qp(qp, &attr, RTS_MASK) == 0 && qp->state == IBV_QPS_RTS);
    attr.qp_state = IBV_QPS_RESET;
    reject_modify(qp, attr, IBV_QP_STATE);
}

static void check_foreign_and_shared(void)
{
    struct ibv_context *local = open_softverbs();
    struct ibv_context *other = open_softverbs();
    struct ibv_cq *cq = ibv_create_cq(local, 1, NULL, NULL, 0);
    struct ibv_cq *foreign = ibv_create_cq(other, 2, NULL, NULL, 0);
    CHECK(cq != NULL && foreign != NULL);
    errno = 0;
    CHECK(ibv_close_device(other) == -1 && errno == EBUSY);
    check_empty(foreign);

    struct ibv_pd *pd = ibv_alloc_pd(local);
    struct ibv_pd *foreign_pd = ibv_alloc_pd(other);
    CHECK(pd != NULL && foreign_pd != NULL);
    reject_create(pd, qp_request(foreign, cq), EINVAL);
    reject_create(pd, qp_request(cq, foreign), EINVAL);
    reject_create(foreign_pd, qp_request(cq, cq), EINVAL);
    struct ibv_cq copied_cq = *cq;
    reject_create(pd, qp_request(&copied_cq, cq), EINVAL);

    struct ibv_qp_init_attr attr = qp_request(cq, cq);
    struct ibv_qp *qp = ibv_create_qp(pd, &attr);
    struct ibv_qp_init_attr foreign_attr = qp_request(foreign, foreign);
    struct ibv_qp *peer = ibv_create_qp(foreign_pd, &foreign_attr);
    CHECK(qp != NULL && peer != NULL && qp->qp_num != peer->qp_num);
    reject_create(foreign_pd, foreign_attr, ENOMEM);
    advance_init(qp, 0);
    uint32_t old_qpn = peer->qp_num;
    reject_modify(qp, rtr_attr(old_qpn, 7), RTR_MASK);
    CHECK(ibv_destroy_qp(peer) == 0);
    CHECK(ibv_dealloc_pd(foreign_pd) == 0);
    CHECK(ibv_destroy_cq(foreign) == 0);
    CHECK(ibv_close_device(other) == 0);

    peer = ibv_create_qp(pd, &attr);
    CHECK(peer != NULL && peer->qp_num != old_qpn && peer->qp_num != qp->qp_num);
    reject_modify(qp, rtr_attr(old_qpn, 7), RTR_MASK);
    struct ibv_qp_attr global = rtr_attr(peer->qp_num, 7);
    global.ah_attr.is_global = 1;
    reject_modify(qp, global, RTR_MASK);
    CHECK(ibv_query_gid(local, 1, 0, &global.ah_attr.grh.dgid) == 0);
    global.ah_attr.grh.flow_label = 0x100000;
    reject_modify(qp, global, RTR_MASK);
    global.ah_attr.grh.flow_label = 0xfffff;
    global.ah_attr.grh.sgid_index = 1;
    reject_modify(qp, global, RTR_MASK);
    global.ah_attr.grh.sgid_index = 0;
    CHECK(ibv_modify_qp(qp, &global, RTR_MASK) == 0 && qp->state == IBV_QPS_RTR);
    CHECK(ibv_destroy_qp(qp) == 0);
    CHECK(ibv_destroy_cq(cq) == EBUSY);
    CHECK(ibv_dealloc_pd(pd) == EBUSY);
    check_empty(cq);
    CHECK(ibv_destroy_qp(peer) == 0);
    CHECK(ibv_dealloc_pd(pd) == 0);
    CHECK(ibv_destroy_cq(cq) == 0);
    CHECK(ibv_close_device(local) == 0);
}

int main(void)
{
    struct ibv_context *context = open_softverbs();
    struct ibv_device_attr device;
    CHECK(ibv_query_device(context, &device) == 0);
    CHECK(device.max_cq == 4 && device.max_cqe == 128 && device.max_qp == 2);
    CHECK(device.max_qp_wr == 64 && device.max_sge == 1);
    struct ibv_comp_channel channel = { .context = context };
    CHECK_CREATE_ERROR(ibv_create_cq(context, 0, NULL, NULL, 0), EINVAL);
    CHECK_CREATE_ERROR(ibv_create_cq(context, -1, NULL, NULL, 0), EINVAL);
    CHECK_CREATE_ERROR(ibv_create_cq(context, device.max_cqe + 1, NULL, NULL, 0), EINVAL);
    CHECK_CREATE_ERROR(ibv_create_cq(context, 2, NULL, NULL, -1), EINVAL);
    CHECK_CREATE_ERROR(ibv_create_cq(context, 2, NULL, NULL, 1), EINVAL);
    CHECK_CREATE_ERROR(ibv_create_cq(context, 2, NULL, &channel, 0), EOPNOTSUPP);

    int depths[] = {1, 2, 17, device.max_cqe};
    struct ibv_cq *cqs[4];
    for (size_t i = 0; i < 4; ++i) {
        cqs[i] = ibv_create_cq(context, depths[i], &depths[i], NULL, 0);
        CHECK(cqs[i] != NULL && cqs[i]->context == context && cqs[i]->cq_context == &depths[i]);
        CHECK(cqs[i]->channel == NULL && cqs[i]->handle != 0);
        CHECK(cqs[i]->cqe == (i == 0 ? 2 : depths[i]));
        check_empty(cqs[i]);
    }
    struct ibv_context *spare = open_softverbs();
    CHECK_CREATE_ERROR(ibv_create_cq(spare, 2, NULL, NULL, 0), ENOMEM);
    CHECK(ibv_close_device(spare) == 0);

    struct ibv_pd *pd_a = ibv_alloc_pd(context);
    struct ibv_pd *pd_b = ibv_alloc_pd(context);
    CHECK(pd_a != NULL && pd_b != NULL && pd_a != pd_b);
    struct ibv_qp_init_attr a_attr = qp_request(cqs[0], cqs[1]);
    struct ibv_qp_init_attr b_attr = qp_request(cqs[2], cqs[3]);
    struct ibv_qp_init_attr bad = a_attr;
    bad.recv_cq = NULL;
    reject_create(pd_a, bad, EINVAL);
    bad = a_attr;
    bad.qp_type = IBV_QPT_UD;
    reject_create(pd_a, bad, EOPNOTSUPP);
    struct ibv_srq srq = {0};
    bad = a_attr;
    bad.srq = &srq;
    reject_create(pd_a, bad, EOPNOTSUPP);
    bad = a_attr;
    bad.cap.max_inline_data = 1;
    reject_create(pd_a, bad, EOPNOTSUPP);
    bad = a_attr;
    bad.cap.max_send_wr = 65;
    reject_create(pd_a, bad, EINVAL);
    bad = a_attr;
    bad.cap.max_recv_wr = 65;
    reject_create(pd_a, bad, EINVAL);
    bad = a_attr;
    bad.cap.max_send_sge = 2;
    reject_create(pd_a, bad, EINVAL);
    bad = a_attr;
    bad.cap.max_recv_sge = 2;
    reject_create(pd_a, bad, EINVAL);

    a_attr.qp_context = &a_attr;
    a_attr.cap = (struct ibv_qp_cap){ .max_send_wr = 64, .max_recv_wr = 3, .max_send_sge = 1 };
    b_attr.qp_context = &b_attr;
    b_attr.cap = (struct ibv_qp_cap){ .max_send_wr = 5, .max_recv_wr = 64, .max_recv_sge = 1 };
    b_attr.sq_sig_all = 1;
    struct ibv_qp *a = ibv_create_qp(pd_a, &a_attr);
    struct ibv_qp *b = ibv_create_qp(pd_b, &b_attr);
    CHECK(a != NULL && b != NULL && a != b);
    CHECK(a->qp_num != 0 && b->qp_num != 0 && a->qp_num != b->qp_num);
    CHECK(a->handle != 0 && b->handle != 0 && a->handle != b->handle);
    CHECK(a->context == context && b->context == context && a->pd == pd_a && b->pd == pd_b);
    CHECK(a->qp_context == &a_attr && b->qp_context == &b_attr);
    CHECK(a->qp_type == IBV_QPT_RC && b->qp_type == IBV_QPT_RC && a->srq == NULL && b->srq == NULL);
    CHECK(a->state == IBV_QPS_RESET && b->state == IBV_QPS_RESET);
    CHECK(a->send_cq == cqs[0] && a->recv_cq == cqs[1] && b->send_cq == cqs[2] && b->recv_cq == cqs[3]);
    CHECK(a_attr.cap.max_send_wr == 64 && a_attr.cap.max_recv_wr == 3 && a_attr.sq_sig_all == 0);
    CHECK(b_attr.cap.max_send_wr == 5 && b_attr.cap.max_recv_wr == 64 && b_attr.sq_sig_all == 1);
    CHECK(a_attr.cap.max_send_sge == 1 && a_attr.cap.max_recv_sge == 1 && a_attr.cap.max_inline_data == 0);
    CHECK(b_attr.cap.max_send_sge == 1 && b_attr.cap.max_recv_sge == 1 && b_attr.cap.max_inline_data == 0);
    reject_create(pd_a, a_attr, ENOMEM);

    check_posts(a, EINVAL);
    advance_init(a, IBV_ACCESS_REMOTE_WRITE);
    advance_init(b, 0);
    check_posts(a, EINVAL);
    advance_rtr(a, b->qp_num, 41);
    advance_rtr(b, a->qp_num, 57);
    check_posts(a, EINVAL);
    advance_rts(a, 57);
    advance_rts(b, 41);
    check_posts(a, EOPNOTSUPP);
    check_posts(b, EOPNOTSUPP);

    errno = 0;
    CHECK(ibv_close_device(context) == -1 && errno == EBUSY);
    CHECK(ibv_dealloc_pd(pd_a) == EBUSY && ibv_dealloc_pd(pd_b) == EBUSY);
    for (size_t i = 0; i < 4; ++i) {
        CHECK(ibv_destroy_cq(cqs[i]) == EBUSY);
        check_empty(cqs[i]);
    }
    CHECK(ibv_destroy_qp(a) == 0 && ibv_destroy_qp(b) == 0);
    CHECK(ibv_dealloc_pd(pd_a) == 0 && ibv_dealloc_pd(pd_b) == 0);
    errno = 0;
    CHECK(ibv_close_device(context) == -1 && errno == EBUSY);
    for (size_t i = 0; i < 4; ++i)
        CHECK(ibv_destroy_cq(cqs[i]) == 0);
    CHECK(ibv_close_device(context) == 0);

    check_foreign_and_shared();
    puts("softverbs0 completion queue and RC setup checks passed");
    return EXIT_SUCCESS;
}
