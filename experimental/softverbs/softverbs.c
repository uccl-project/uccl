#include <errno.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include <infiniband/verbs.h>

/* Define the exported symbols that the system header's macros call. */
#undef ibv_query_port
#undef ibv_reg_mr

enum {
    SOFTVERBS_PORT = 1,
    LEGACY_PORT_ATTR_SIZE = 48,
    MAX_PDS = 3,
    MAX_MRS = 16,
    MAX_CQS = 4,
    MAX_CQES = 128,
    MIN_CQES = 2,
    MAX_QPS = 2,
    MAX_QP_WRS = 64,
    MAX_SGES = 1,
    MAX_PSN = (1U << 24) - 1,
    MAX_QPN = (1U << 24) - 2,
    MAX_REGION_SIZE = 1U << 30,
};

enum {
    INIT_MASK = IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS,
    RTR_MASK = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
               IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER,
    RTS_MASK = IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC |
               IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_TIMEOUT,
};

/* IBVERBS_1.1 takes the prefix ending with flags. */
_Static_assert(offsetof(struct ibv_port_attr, flags) == LEGACY_PORT_ATTR_SIZE - 1,
               "Unexpected legacy port attributes layout");
_Static_assert(offsetof(struct ibv_port_attr, port_cap_flags2) == LEGACY_PORT_ATTR_SIZE,
               "Unexpected extended port attributes layout");

static struct ibv_device softverbs_device = {
    .node_type = IBV_NODE_CA,
    .transport_type = IBV_TRANSPORT_IB,
    .name = "softverbs0",
};

static const union ibv_gid softverbs_gid = {
    .raw = {0xfe, 0x80, [15] = 1},
};

struct softverbs_mr {
    struct ibv_mr verbs;
    unsigned int access;
};

struct softverbs_cq {
    struct ibv_cq verbs;
    size_t head;
    size_t count;
    struct ibv_wc entries[];
};

struct softverbs_send {
    uint64_t wr_id;
    struct ibv_sge source;
    enum ibv_wr_opcode opcode;
    uint64_t remote_addr;
    uint32_t rkey;
    unsigned int send_flags;
};

struct softverbs_recv {
    uint64_t wr_id;
    struct ibv_sge target;
};

struct softverbs_qp {
    struct ibv_qp verbs;
    struct ibv_qp_attr attr;
    int sq_sig_all;
    size_t sq_head;
    size_t sq_count;
    size_t rq_head;
    size_t rq_count;
    struct softverbs_recv *rq;
    struct softverbs_send sq[];
};

/* These registries and identifier counters are shared across device contexts. */
static pthread_mutex_t resource_mutex = PTHREAD_MUTEX_INITIALIZER;
static struct ibv_pd *pd_slots[MAX_PDS];
static struct softverbs_mr *mr_slots[MAX_MRS];
static struct ibv_cq *cq_slots[MAX_CQS];
static struct ibv_qp *qp_slots[MAX_QPS];
static uint32_t last_key;
/* QPN 0 and 1 are reserved for management. */
static uint32_t last_qpn = 1;

/* Limits for the planned CPU loopback subset. */
static const struct ibv_device_attr device_attributes = {
    .max_mr_size = MAX_REGION_SIZE,
    .page_size_cap = 4096,
    .max_qp = MAX_QPS,
    .max_qp_wr = MAX_QP_WRS,
    .max_sge = MAX_SGES,
    .max_cq = MAX_CQS,
    .max_cqe = MAX_CQES,
    .max_mr = MAX_MRS,
    .max_pd = MAX_PDS,
    .atomic_cap = IBV_ATOMIC_NONE,
    .max_pkeys = 1,
    .phys_port_cnt = 1,
};

static const struct ibv_port_attr port_attributes = {
    .state = IBV_PORT_ACTIVE,
    .max_mtu = IBV_MTU_4096,
    .active_mtu = IBV_MTU_4096,
    .gid_tbl_len = 1,
    .max_msg_sz = MAX_REGION_SIZE,
    .pkey_tbl_len = 1,
    .lid = 1,
    .link_layer = IBV_LINK_LAYER_INFINIBAND,
};

static int is_softverbs_context(const struct ibv_context *context)
{
    return context != NULL && context->device == &softverbs_device;
}

/* The caller holds resource_mutex. A null PD selects a vacant slot. */
static struct ibv_pd **find_pd_slot(const struct ibv_pd *pd)
{
    for (size_t i = 0; i < MAX_PDS; ++i) {
        if (pd_slots[i] == pd)
            return &pd_slots[i];
    }
    return NULL;
}

/* The caller holds resource_mutex. Match both the owner and the full key. */
static struct softverbs_mr **find_mr_slot(const struct ibv_pd *pd, uint32_t key, int remote)
{
    for (size_t i = 0; i < MAX_MRS; ++i) {
        struct softverbs_mr *mr = mr_slots[i];
        if (mr != NULL && mr->verbs.pd == pd &&
            key == (remote ? mr->verbs.rkey : mr->verbs.lkey))
            return &mr_slots[i];
    }
    return NULL;
}

/* The caller holds resource_mutex. A null handle selects a vacant slot. */
static struct ibv_cq **find_cq_slot(const struct ibv_cq *cq)
{
    for (size_t i = 0; i < MAX_CQS; ++i) {
        if (cq_slots[i] == cq)
            return &cq_slots[i];
    }
    return NULL;
}

static struct ibv_qp **find_qp_slot(const struct ibv_qp *qp)
{
    for (size_t i = 0; i < MAX_QPS; ++i) {
        if (qp_slots[i] == qp)
            return &qp_slots[i];
    }
    return NULL;
}

/* Look up a destination in the live registry each time it is needed. */
static struct softverbs_qp *find_peer(const struct ibv_qp *qp, uint32_t qpn)
{
    for (size_t i = 0; i < MAX_QPS; ++i) {
        struct ibv_qp *peer = qp_slots[i];
        if (peer != NULL && peer != qp && peer->context == qp->context && peer->qp_num == qpn)
            return (struct softverbs_qp *)peer;
    }
    return NULL;
}

static int init_event_sync(pthread_mutex_t *mutex, pthread_cond_t *cond)
{
    int err = pthread_mutex_init(mutex, NULL);
    if (err != 0)
        return err;

    err = pthread_cond_init(cond, NULL);
    if (err != 0)
        pthread_mutex_destroy(mutex);
    return err;
}

static int destroy_event_sync(pthread_mutex_t *mutex, pthread_cond_t *cond)
{
    int err = pthread_mutex_destroy(mutex);
    if (err != 0)
        return err;

    /* No completion or async-event API uses this condition variable. */
    pthread_cond_destroy(cond);
    return 0;
}

static int mr_contains(const struct ibv_mr *mr, uint64_t address, uint32_t length)
{
    uint64_t base = (uintptr_t)mr->addr;
    if (address < base)
        return 0;

    uint64_t offset = address - base;
    return offset <= mr->length && length <= mr->length - offset;
}

static int valid_local_sge(const struct ibv_pd *pd, const struct ibv_sge *sge,
                           unsigned int access)
{
    struct softverbs_mr **local = find_mr_slot(pd, sge->lkey, 0);
    return local != NULL && ((*local)->access & access) == access &&
           mr_contains(&(*local)->verbs, sge->addr, sge->length);
}

static enum ibv_wc_status check_write(const struct softverbs_qp *peer,
                                     const struct softverbs_send *wr)
{
    if (!(peer->attr.qp_access_flags & IBV_ACCESS_REMOTE_WRITE))
        return IBV_WC_REM_INV_REQ_ERR;

    struct softverbs_mr **remote = find_mr_slot(peer->verbs.pd, wr->rkey, 1);
    if (remote == NULL || !((*remote)->access & IBV_ACCESS_REMOTE_WRITE) ||
        !mr_contains(&(*remote)->verbs, wr->remote_addr, wr->source.length))
        return IBV_WC_REM_ACCESS_ERR;
    return IBV_WC_SUCCESS;
}

struct send_outcome {
    enum ibv_wc_status send_status;
    enum ibv_wc_status recv_status;
    struct softverbs_qp *receiver;
    uint64_t destination;
};

/* A receiver is present only when the outcome consumes its RQ head. */
static struct send_outcome inspect_send(struct softverbs_qp *qp,
                                         const struct softverbs_send *wr)
{
    if (qp->attr.qp_state == IBV_QPS_ERR)
        return (struct send_outcome){ .send_status = IBV_WC_WR_FLUSH_ERR };
    if (!valid_local_sge(qp->verbs.pd, &wr->source, 0))
        return (struct send_outcome){ .send_status = IBV_WC_LOC_PROT_ERR };

    struct softverbs_qp *peer = find_peer(&qp->verbs, qp->attr.dest_qp_num);
    if (peer == NULL || (peer->attr.qp_state != IBV_QPS_RTR && peer->attr.qp_state != IBV_QPS_RTS) ||
        peer->attr.dest_qp_num != qp->verbs.qp_num)
        return (struct send_outcome){ .send_status = IBV_WC_RETRY_EXC_ERR };
    if (wr->opcode == IBV_WR_RDMA_WRITE)
        return (struct send_outcome){ .send_status = check_write(peer, wr),
                                       .destination = wr->remote_addr };
    if (peer->rq_count == 0)
        return (struct send_outcome){ .send_status = IBV_WC_RNR_RETRY_EXC_ERR };

    const struct ibv_sge *target = &peer->rq[peer->rq_head].target;
    struct send_outcome result = {
        .send_status = IBV_WC_SUCCESS, .recv_status = IBV_WC_SUCCESS,
        .receiver = peer, .destination = target->addr,
    };
    if (!valid_local_sge(peer->verbs.pd, target, IBV_ACCESS_LOCAL_WRITE)) {
        result.send_status = IBV_WC_REM_OP_ERR;
        result.recv_status = IBV_WC_LOC_PROT_ERR;
    } else if (wr->source.length > target->length) {
        result.send_status = IBV_WC_REM_INV_REQ_ERR;
        result.recv_status = IBV_WC_LOC_LEN_ERR;
    }
    return result;
}

static void copy_host_bytes(void *dst, const void *src, size_t length)
{
    memmove(dst, src, length);
}

static size_t cq_space(const struct softverbs_cq *cq)
{
    return (size_t)cq->verbs.cqe - cq->count;
}

static void push_completion(struct softverbs_cq *cq, struct ibv_wc wc)
{
    size_t tail = (cq->head + cq->count) % (size_t)cq->verbs.cqe;
    cq->entries[tail] = wc;
    ++cq->count;
}

static void enter_error(struct softverbs_qp *qp)
{
    qp->attr.qp_state = IBV_QPS_ERR;
    qp->verbs.state = IBV_QPS_ERR;
}

static void retire_receive(struct softverbs_qp *qp, enum ibv_wc_status status, uint32_t length)
{
    struct ibv_wc wc = {
        .wr_id = qp->rq[qp->rq_head].wr_id, .status = status, .qp_num = qp->verbs.qp_num,
    };
    if (status == IBV_WC_SUCCESS) {
        wc.opcode = IBV_WC_RECV;
        wc.byte_len = length;
    }
    push_completion((struct softverbs_cq *)qp->verbs.recv_cq, wc);
    qp->rq_head = (qp->rq_head + 1) % qp->attr.cap.max_recv_wr;
    --qp->rq_count;
}

/* The caller holds resource_mutex across inspection, capacity checks and retirement. */
static int progress_sq(struct softverbs_qp *qp)
{
    if (qp->sq_count == 0)
        return 0;

    const struct softverbs_send *wr = &qp->sq[qp->sq_head];
    struct send_outcome result = inspect_send(qp, wr);
    size_t send_slots = result.send_status != IBV_WC_SUCCESS || qp->sq_sig_all ||
                        (wr->send_flags & IBV_SEND_SIGNALED);
    struct softverbs_cq *send_cq = (struct softverbs_cq *)qp->verbs.send_cq;
    struct softverbs_cq *recv_cq = result.receiver != NULL ?
                                   (struct softverbs_cq *)result.receiver->verbs.recv_cq : NULL;
    if (cq_space(send_cq) < send_slots + (recv_cq == send_cq) ||
        (recv_cq != NULL && recv_cq != send_cq && cq_space(recv_cq) == 0))
        return 0;

    if (result.send_status == IBV_WC_SUCCESS) {
        copy_host_bytes((void *)(uintptr_t)result.destination,
                        (const void *)(uintptr_t)wr->source.addr, wr->source.length);
    } else {
        enter_error(qp);
        if (result.receiver != NULL)
            enter_error(result.receiver);
    }

    if (send_slots) {
        struct ibv_wc wc = {
            .wr_id = wr->wr_id, .status = result.send_status, .qp_num = qp->verbs.qp_num,
        };
        if (result.send_status == IBV_WC_SUCCESS)
            wc.opcode = wr->opcode == IBV_WR_RDMA_WRITE ? IBV_WC_RDMA_WRITE : IBV_WC_SEND;
        push_completion(send_cq, wc);
    }
    if (result.receiver != NULL)
        retire_receive(result.receiver, result.recv_status, wr->source.length);
    qp->sq_head = (qp->sq_head + 1) % qp->attr.cap.max_send_wr;
    --qp->sq_count;
    return 1;
}

static int flush_rq(struct softverbs_qp *qp)
{
    if (qp->attr.qp_state != IBV_QPS_ERR || qp->rq_count == 0 ||
        cq_space((const struct softverbs_cq *)qp->verbs.recv_cq) == 0)
        return 0;

    retire_receive(qp, IBV_WC_WR_FLUSH_ERR, 0);
    return 1;
}

static void progress_context(struct ibv_context *context)
{
    /* Every productive pass removes at least one WR from a bounded queue. */
    int retired;
    do {
        retired = 0;
        for (size_t i = 0; i < MAX_QPS; ++i) {
            struct ibv_qp *verbs = qp_slots[i];
            if (verbs != NULL && verbs->context == context) {
                struct softverbs_qp *qp = (struct softverbs_qp *)verbs;
                retired |= progress_sq(qp);
                retired |= flush_rq(qp);
            }
        }
    } while (retired);
}

static int softverbs_poll_cq(struct ibv_cq *cq, int num_entries, struct ibv_wc *wc)
{
    if (cq == NULL || num_entries < 0 || (num_entries > 0 && wc == NULL))
        return -EINVAL;

    pthread_mutex_lock(&resource_mutex);
    int ret = -EINVAL;
    if (find_cq_slot(cq) != NULL) {
        ret = 0;
        if (num_entries > 0) {
            struct softverbs_cq *entry = (struct softverbs_cq *)cq;
            progress_context(cq->context);
            while (ret < num_entries && entry->count != 0) {
                wc[ret++] = entry->entries[entry->head];
                entry->head = (entry->head + 1) % (size_t)cq->cqe;
                --entry->count;
            }
        }
    }
    pthread_mutex_unlock(&resource_mutex);
    return ret;
}

static int valid_sge_shape(int count, const struct ibv_sge *sg)
{
    return count == 1 && sg != NULL && sg->length != 0;
}

static int enqueue_send(struct softverbs_qp *qp, const struct ibv_send_wr *wr)
{
    if (wr->opcode != IBV_WR_RDMA_WRITE && wr->opcode != IBV_WR_SEND)
        return EOPNOTSUPP;
    if (!valid_sge_shape(wr->num_sge, wr->sg_list) ||
        (wr->send_flags & ~IBV_SEND_SIGNALED) != 0)
        return EINVAL;

    size_t capacity = qp->attr.cap.max_send_wr;
    if (qp->sq_count == capacity)
        return ENOMEM;

    size_t tail = (qp->sq_head + qp->sq_count) % capacity;
    struct softverbs_send entry = {
        .wr_id = wr->wr_id,
        .source = wr->sg_list[0],
        .opcode = wr->opcode,
        .send_flags = wr->send_flags,
    };
    if (wr->opcode == IBV_WR_RDMA_WRITE) {
        entry.remote_addr = wr->wr.rdma.remote_addr;
        entry.rkey = wr->wr.rdma.rkey;
    }
    qp->sq[tail] = entry;
    ++qp->sq_count;
    return 0;
}

static int softverbs_post_send(struct ibv_qp *qp, struct ibv_send_wr *wr,
                                struct ibv_send_wr **bad_wr)
{
    int err = EINVAL;
    pthread_mutex_lock(&resource_mutex);
    if (qp != NULL && wr != NULL && find_qp_slot(qp) != NULL && qp->state == IBV_QPS_RTS) {
        do {
            err = enqueue_send((struct softverbs_qp *)qp, wr);
            if (err != 0)
                break;
            wr = wr->next;
        } while (wr != NULL);
    }
    pthread_mutex_unlock(&resource_mutex);
    if (bad_wr != NULL)
        *bad_wr = wr;
    return err;
}

static int enqueue_recv(struct softverbs_qp *qp, const struct ibv_recv_wr *wr)
{
    if (!valid_sge_shape(wr->num_sge, wr->sg_list))
        return EINVAL;

    size_t capacity = qp->attr.cap.max_recv_wr;
    if (qp->rq_count == capacity)
        return ENOMEM;

    size_t tail = (qp->rq_head + qp->rq_count) % capacity;
    qp->rq[tail] = (struct softverbs_recv){ .wr_id = wr->wr_id, .target = wr->sg_list[0] };
    ++qp->rq_count;
    return 0;
}

static int softverbs_post_recv(struct ibv_qp *qp, struct ibv_recv_wr *wr,
                                struct ibv_recv_wr **bad_wr)
{
    int err = EINVAL;
    pthread_mutex_lock(&resource_mutex);
    if (qp != NULL && wr != NULL && find_qp_slot(qp) != NULL &&
        (qp->state == IBV_QPS_INIT || qp->state == IBV_QPS_RTR || qp->state == IBV_QPS_RTS)) {
        do {
            err = enqueue_recv((struct softverbs_qp *)qp, wr);
            if (err != 0)
                break;
            wr = wr->next;
        } while (wr != NULL);
    }
    pthread_mutex_unlock(&resource_mutex);
    if (bad_wr != NULL)
        *bad_wr = wr;
    return err;
}

struct ibv_device **ibv_get_device_list(int *num_devices)
{
    struct ibv_device **list = malloc(2 * sizeof(*list));
    if (num_devices != NULL)
        *num_devices = list != NULL ? 1 : 0;
    if (list == NULL)
        return NULL;

    list[0] = &softverbs_device;
    list[1] = NULL;
    return list;
}

void ibv_free_device_list(struct ibv_device **list)
{
    free(list);
}

struct ibv_context *ibv_open_device(struct ibv_device *device)
{
    if (device != &softverbs_device) {
        errno = ENODEV;
        return NULL;
    }

    struct ibv_context *context = calloc(1, sizeof(*context));
    if (context == NULL)
        return NULL;

    int err = pthread_mutex_init(&context->mutex, NULL);
    if (err != 0) {
        free(context);
        errno = err;
        return NULL;
    }

    context->device = device;
    context->cmd_fd = -1;
    context->async_fd = -1;
    context->num_comp_vectors = 1;
    context->ops.poll_cq = softverbs_poll_cq;
    context->ops.post_send = softverbs_post_send;
    context->ops.post_recv = softverbs_post_recv;
    return context;
}

int ibv_close_device(struct ibv_context *context)
{
    if (!is_softverbs_context(context)) {
        errno = EINVAL;
        return -1;
    }

    pthread_mutex_lock(&resource_mutex);
    for (size_t i = 0; i < MAX_PDS; ++i) {
        if (pd_slots[i] != NULL && pd_slots[i]->context == context) {
            pthread_mutex_unlock(&resource_mutex);
            errno = EBUSY;
            return -1;
        }
    }

    for (size_t i = 0; i < MAX_CQS; ++i) {
        if (cq_slots[i] != NULL && cq_slots[i]->context == context) {
            pthread_mutex_unlock(&resource_mutex);
            errno = EBUSY;
            return -1;
        }
    }

    int err = pthread_mutex_destroy(&context->mutex);
    if (err == 0)
        free(context);
    pthread_mutex_unlock(&resource_mutex);
    if (err != 0) {
        errno = err;
        return -1;
    }

    return 0;
}

int ibv_query_device(struct ibv_context *context, struct ibv_device_attr *attr)
{
    if (!is_softverbs_context(context) || attr == NULL)
        return EINVAL;

    *attr = device_attributes;
    attr->node_guid = softverbs_gid.global.interface_id;
    attr->sys_image_guid = attr->node_guid;
    return 0;
}

int ibv_query_port(struct ibv_context *context, uint8_t port_num,
                   struct _compat_ibv_port_attr *attr)
{
    if (!is_softverbs_context(context) || port_num != SOFTVERBS_PORT || attr == NULL)
        return EINVAL;

    memcpy(attr, &port_attributes, LEGACY_PORT_ATTR_SIZE);
    return 0;
}

int ibv_query_gid(struct ibv_context *context, uint8_t port_num, int index,
                  union ibv_gid *gid)
{
    if (!is_softverbs_context(context) || port_num != SOFTVERBS_PORT ||
        index != 0 || gid == NULL) {
        errno = EINVAL;
        return -1;
    }

    *gid = softverbs_gid;
    return 0;
}

struct ibv_pd *ibv_alloc_pd(struct ibv_context *context)
{
    if (!is_softverbs_context(context)) {
        errno = EINVAL;
        return NULL;
    }

    pthread_mutex_lock(&resource_mutex);
    struct ibv_pd **slot = find_pd_slot(NULL);
    struct ibv_pd *pd = NULL;
    if (slot != NULL) {
        pd = malloc(sizeof(*pd));
        if (pd != NULL) {
            *pd = (struct ibv_pd){
                .context = context,
                .handle = (uint32_t)(slot - pd_slots + 1),
            };
            *slot = pd;
        }
    }
    pthread_mutex_unlock(&resource_mutex);
    if (pd == NULL)
        errno = ENOMEM;
    return pd;
}

int ibv_dealloc_pd(struct ibv_pd *pd)
{
    if (pd == NULL)
        return EINVAL;

    pthread_mutex_lock(&resource_mutex);
    struct ibv_pd **slot = find_pd_slot(pd);
    if (slot == NULL) {
        pthread_mutex_unlock(&resource_mutex);
        return EINVAL;
    }

    for (size_t i = 0; i < MAX_MRS; ++i) {
        if (mr_slots[i] != NULL && mr_slots[i]->verbs.pd == pd) {
            pthread_mutex_unlock(&resource_mutex);
            return EBUSY;
        }
    }

    for (size_t i = 0; i < MAX_QPS; ++i) {
        if (qp_slots[i] != NULL && qp_slots[i]->pd == pd) {
            pthread_mutex_unlock(&resource_mutex);
            return EBUSY;
        }
    }

    *slot = NULL;
    free(pd);
    pthread_mutex_unlock(&resource_mutex);
    return 0;
}

/* The caller holds resource_mutex and has validated the registration. */
static struct ibv_mr *add_mr(struct ibv_pd *pd, void *addr, size_t length,
                             unsigned int access)
{
    for (size_t i = 0; i < MAX_MRS; ++i) {
        if (mr_slots[i] != NULL)
            continue;

        struct softverbs_mr *mr = malloc(sizeof(*mr));
        if (mr == NULL)
            return NULL;

        /* Publish the entry and issue keys only after allocation succeeds. */
        last_key += 2;
        *mr = (struct softverbs_mr){
            .verbs = {
                .context = pd->context,
                .pd = pd,
                .addr = addr,
                .length = length,
                .handle = last_key - 1,
                .lkey = last_key - 1,
                .rkey = last_key,
            },
            .access = access,
        };
        mr_slots[i] = mr;
        return &mr->verbs;
    }
    return NULL;
}

static struct ibv_mr *register_mr(struct ibv_pd *pd, void *addr, size_t length,
                                  uint64_t iova, unsigned int access)
{
    const unsigned int permissions = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
    uintptr_t base = (uintptr_t)addr;
    if (pd == NULL || addr == NULL || length == 0 ||
        length > MAX_REGION_SIZE || length > UINTPTR_MAX - base) {
        errno = EINVAL;
        return NULL;
    }
    if (iova != base || (access & ~(permissions | IBV_ACCESS_RELAXED_ORDERING)) != 0) {
        errno = EOPNOTSUPP;
        return NULL;
    }
    if ((access & IBV_ACCESS_REMOTE_WRITE) && !(access & IBV_ACCESS_LOCAL_WRITE)) {
        errno = EINVAL;
        return NULL;
    }

    pthread_mutex_lock(&resource_mutex);
    struct ibv_mr *mr = NULL;
    int err = ENOMEM;
    if (find_pd_slot(pd) == NULL)
        err = EINVAL;
    else if (last_key <= UINT32_MAX - 2)
        mr = add_mr(pd, addr, length, access & permissions);
    pthread_mutex_unlock(&resource_mutex);
    if (mr == NULL)
        errno = err;
    return mr;
}

struct ibv_mr *ibv_reg_mr(struct ibv_pd *pd, void *addr, size_t length, int access)
{
    return register_mr(pd, addr, length, (uintptr_t)addr, (unsigned int)access);
}

struct ibv_mr *ibv_reg_mr_iova2(struct ibv_pd *pd, void *addr, size_t length,
                                uint64_t iova, unsigned int access)
{
    return register_mr(pd, addr, length, iova, access);
}

int ibv_dereg_mr(struct ibv_mr *mr)
{
    if (mr == NULL)
        return EINVAL;

    pthread_mutex_lock(&resource_mutex);
    struct softverbs_mr **slot = find_mr_slot(mr->pd, mr->lkey, 0);
    if (slot == NULL || &(*slot)->verbs != mr) {
        pthread_mutex_unlock(&resource_mutex);
        return EINVAL;
    }

    struct softverbs_mr *entry = *slot;
    *slot = NULL;
    free(entry);
    pthread_mutex_unlock(&resource_mutex);
    return 0;
}

struct ibv_cq *ibv_create_cq(struct ibv_context *context, int cqe, void *cq_context,
                             struct ibv_comp_channel *channel, int comp_vector)
{
    if (!is_softverbs_context(context) || cqe <= 0 || cqe > MAX_CQES ||
        comp_vector < 0 || comp_vector >= context->num_comp_vectors) {
        errno = EINVAL;
        return NULL;
    }
    if (channel != NULL) {
        errno = EOPNOTSUPP;
        return NULL;
    }
    if (cqe < MIN_CQES)
        cqe = MIN_CQES;

    pthread_mutex_lock(&resource_mutex);
    struct ibv_cq **slot = find_cq_slot(NULL);
    int err = ENOMEM;
    struct ibv_cq *cq = NULL;
    if (slot != NULL) {
        struct softverbs_cq *entry = calloc(1, sizeof(*entry) + (size_t)cqe * sizeof(entry->entries[0]));
        if (entry != NULL) {
            err = init_event_sync(&entry->verbs.mutex, &entry->verbs.cond);
            if (err == 0) {
                cq = &entry->verbs;
                cq->context = context;
                cq->cq_context = cq_context;
                cq->handle = (uint32_t)(slot - cq_slots + 1);
                cq->cqe = cqe;
                *slot = cq;
            } else {
                free(entry);
            }
        }
    }
    pthread_mutex_unlock(&resource_mutex);
    if (cq == NULL)
        errno = err;
    return cq;
}

int ibv_destroy_cq(struct ibv_cq *cq)
{
    if (cq == NULL)
        return EINVAL;

    pthread_mutex_lock(&resource_mutex);
    struct ibv_cq **slot = find_cq_slot(cq);
    if (slot == NULL) {
        pthread_mutex_unlock(&resource_mutex);
        return EINVAL;
    }
    for (size_t i = 0; i < MAX_QPS; ++i) {
        const struct ibv_qp *qp = qp_slots[i];
        if (qp != NULL && (qp->send_cq == cq || qp->recv_cq == cq)) {
            pthread_mutex_unlock(&resource_mutex);
            return EBUSY;
        }
    }

    int err = destroy_event_sync(&cq->mutex, &cq->cond);
    if (err == 0) {
        *slot = NULL;
        free((struct softverbs_cq *)cq);
    }
    pthread_mutex_unlock(&resource_mutex);
    return err;
}

/* The caller holds resource_mutex and has validated the requested resources. */
static int init_qp(struct ibv_qp **slot, struct ibv_pd *pd, struct ibv_qp_init_attr *attr)
{
    size_t capacity = attr->cap.max_send_wr;
    struct softverbs_qp *entry = calloc(1, sizeof(*entry) + capacity * sizeof(entry->sq[0]));
    if (entry == NULL)
        return ENOMEM;
    if (attr->cap.max_recv_wr != 0) {
        entry->rq = calloc(attr->cap.max_recv_wr, sizeof(entry->rq[0]));
        if (entry->rq == NULL) {
            free(entry);
            return ENOMEM;
        }
    }

    struct ibv_qp *qp = &entry->verbs;
    int err = init_event_sync(&qp->mutex, &qp->cond);
    if (err != 0) {
        free(entry->rq);
        free(entry);
        return err;
    }

    qp->context = pd->context;
    qp->qp_context = attr->qp_context;
    qp->pd = pd;
    qp->send_cq = attr->send_cq;
    qp->recv_cq = attr->recv_cq;
    qp->qp_num = ++last_qpn;
    qp->handle = qp->qp_num;
    qp->state = IBV_QPS_RESET;
    qp->qp_type = IBV_QPT_RC;

    entry->attr.qp_state = IBV_QPS_RESET;
    entry->attr.cap = attr->cap;
    entry->attr.cap.max_send_sge = MAX_SGES;
    entry->attr.cap.max_recv_sge = MAX_SGES;
    entry->sq_sig_all = attr->sq_sig_all != 0;
    attr->cap = entry->attr.cap;
    *slot = qp;
    return 0;
}

struct ibv_qp *ibv_create_qp(struct ibv_pd *pd, struct ibv_qp_init_attr *attr)
{
    if (pd == NULL || attr == NULL || attr->send_cq == NULL || attr->recv_cq == NULL) {
        errno = EINVAL;
        return NULL;
    }
    if (attr->qp_type != IBV_QPT_RC || attr->srq != NULL || attr->cap.max_inline_data != 0) {
        errno = EOPNOTSUPP;
        return NULL;
    }
    if (attr->cap.max_send_wr > MAX_QP_WRS || attr->cap.max_recv_wr > MAX_QP_WRS ||
        attr->cap.max_send_sge > MAX_SGES || attr->cap.max_recv_sge > MAX_SGES) {
        errno = EINVAL;
        return NULL;
    }

    pthread_mutex_lock(&resource_mutex);
    struct ibv_qp *qp = NULL;
    int err = EINVAL;
    if (find_pd_slot(pd) != NULL && find_cq_slot(attr->send_cq) != NULL &&
        find_cq_slot(attr->recv_cq) != NULL && attr->send_cq->context == pd->context &&
        attr->recv_cq->context == pd->context) {
        struct ibv_qp **slot = find_qp_slot(NULL);
        err = ENOMEM;
        if (slot != NULL && last_qpn < MAX_QPN) {
            err = init_qp(slot, pd, attr);
            if (err == 0)
                qp = *slot;
        }
    }
    pthread_mutex_unlock(&resource_mutex);
    if (qp == NULL)
        errno = err;
    return qp;
}

static int valid_address_vector(const struct ibv_ah_attr *av, uint8_t port)
{
    if (av->port_num != port || av->dlid != port_attributes.lid || av->sl > 15 ||
        av->src_path_bits != 0 || av->is_global > 1)
        return 0;
    return !av->is_global || (av->grh.sgid_index == 0 && av->grh.flow_label <= 0xfffff &&
           memcmp(av->grh.dgid.raw, softverbs_gid.raw, sizeof(softverbs_gid.raw)) == 0);
}

/* Stage only attributes covered by this transition's mask. */
static int modify_rc_qp(struct softverbs_qp *qp, const struct ibv_qp_attr *attr, int mask)
{
    struct ibv_qp_attr next = qp->attr;
    switch (qp->attr.qp_state) {
    case IBV_QPS_RESET:
        if (attr->qp_state != IBV_QPS_INIT || mask != INIT_MASK ||
            attr->port_num != SOFTVERBS_PORT || attr->pkey_index != 0 ||
            (attr->qp_access_flags & ~IBV_ACCESS_REMOTE_WRITE) != 0)
            return EINVAL;
        next.port_num = attr->port_num;
        next.pkey_index = attr->pkey_index;
        next.qp_access_flags = attr->qp_access_flags;
        break;
    case IBV_QPS_INIT:
        if (attr->qp_state != IBV_QPS_RTR || mask != RTR_MASK ||
            attr->path_mtu < IBV_MTU_256 || attr->path_mtu > port_attributes.active_mtu ||
            attr->rq_psn > MAX_PSN || attr->max_dest_rd_atomic != 0 ||
            attr->min_rnr_timer > 31 || !valid_address_vector(&attr->ah_attr, next.port_num) ||
            find_peer(&qp->verbs, attr->dest_qp_num) == NULL)
            return EINVAL;
        next.ah_attr = attr->ah_attr;
        next.path_mtu = attr->path_mtu;
        next.dest_qp_num = attr->dest_qp_num;
        next.rq_psn = attr->rq_psn;
        next.max_dest_rd_atomic = attr->max_dest_rd_atomic;
        next.min_rnr_timer = attr->min_rnr_timer;
        break;
    case IBV_QPS_RTR:
        if (attr->qp_state != IBV_QPS_RTS || mask != RTS_MASK || attr->sq_psn > MAX_PSN ||
            attr->max_rd_atomic != 0 || attr->retry_cnt > 7 || attr->rnr_retry > 7 ||
            attr->timeout > 31)
            return EINVAL;
        next.sq_psn = attr->sq_psn;
        next.max_rd_atomic = attr->max_rd_atomic;
        next.retry_cnt = attr->retry_cnt;
        next.rnr_retry = attr->rnr_retry;
        next.timeout = attr->timeout;
        break;
    default:
        return EINVAL;
    }

    next.qp_state = attr->qp_state;
    qp->attr = next;
    qp->verbs.state = next.qp_state;
    return 0;
}

int ibv_modify_qp(struct ibv_qp *qp, struct ibv_qp_attr *attr, int attr_mask)
{
    if (qp == NULL || attr == NULL || !(attr_mask & IBV_QP_STATE))
        return EINVAL;

    pthread_mutex_lock(&resource_mutex);
    int err = EINVAL;
    if (find_qp_slot(qp) != NULL)
        err = modify_rc_qp((struct softverbs_qp *)qp, attr, attr_mask);
    pthread_mutex_unlock(&resource_mutex);
    return err;
}

int ibv_destroy_qp(struct ibv_qp *qp)
{
    if (qp == NULL)
        return EINVAL;

    pthread_mutex_lock(&resource_mutex);
    struct ibv_qp **slot = find_qp_slot(qp);
    if (slot == NULL) {
        pthread_mutex_unlock(&resource_mutex);
        return EINVAL;
    }

    int err = destroy_event_sync(&qp->mutex, &qp->cond);
    if (err == 0) {
        struct softverbs_qp *entry = (struct softverbs_qp *)qp;
        *slot = NULL;
        free(entry->rq);
        free(entry);
    }
    pthread_mutex_unlock(&resource_mutex);
    return err;
}
