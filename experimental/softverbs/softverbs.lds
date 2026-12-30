IBVERBS_1.1 {
    global:
        ibv_get_device_list;
        ibv_free_device_list;
        ibv_open_device;
        ibv_close_device;
        ibv_query_device;
        ibv_query_port;
        ibv_query_gid;
        ibv_alloc_pd;
        ibv_dealloc_pd;
        ibv_reg_mr;
        ibv_dereg_mr;
        ibv_create_cq;
        ibv_destroy_cq;
        ibv_create_qp;
        ibv_modify_qp;
        ibv_destroy_qp;
    local:
        *;
};

IBVERBS_1.8 {
    global:
        ibv_reg_mr_iova2;
} IBVERBS_1.1;
