# Experimental setup

# model
head_num = 8

depth = 1
feature_d = 2048
# feature_d = 1024
dim_head = 512
# ff_neck
mlp_dim = 2048

label_emb_drop = False

glo_channel_concat = False

linear = False
# nonlinear = False
out2_neck = False
expand = 0.5

no_cls_grad = False
# no_direct_grad=False
no_feature_grad = False

linear_name = "linear" if linear else "nonlinear"
