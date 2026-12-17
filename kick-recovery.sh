export log_directory="/data_all/aufar/diswm/DisWM/logdir"
export dataset_directory="/data_all/aufar/diswm/DisWM/datadir/Cheetah_Run"
export WANDB_MODE=disabled

#betavae
# For training WM with default beta_vae_beta + distillation
python dreamer.py --device 'cuda:0' --task dmc2gym_walker_walk \
    --logdir $log_directory \
    --pretrain_checkpoint_path ./checkpoints/dmc2gym_cheetah_run \
    --seed 0 --configs defaults dmc2gym \
    --traverse True --beta_vae True  --warmup False --tcvae False --encoder_kind 'beta-vae'\
    --method_name 'diswm' --cross_domain False \
    --distillation True --color_distractor True\
    --logdirname 'default-with-distillation'

# For training WM with default beta_vae_beta + NO distillation
python dreamer.py --device 'cuda:0' --task dmc2gym_walker_walk \
    --logdir $log_directory \
    --pretrain_checkpoint_path ./checkpoints/dmc2gym_cheetah_run \
    --seed 0 --configs defaults dmc2gym \
    --traverse True --beta_vae True  --warmup False --tcvae False --encoder_kind 'beta-vae'\
    --method_name 'diswm' --cross_domain False \
    --distillation False --color_distractor True\
    --logdirname 'default'

# literally only reconstruction loss considered
python dreamer.py --device 'cuda:0' --task dmc2gym_walker_walk \
    --logdir $log_directory \
    --seed 0 --configs defaults dmc2gym\
    --traverse True --beta_vae True  --warmup False  --tcvae False --encoder_kind 'beta-vae'\
    --method_name 'diswm' --cross_domain False \
    --distillation False --color_distractor True\
    --beta_vae_beta 0 --beta_vae_reconweight 1\
    --logdirname 'recon-only'

#tcvae
# default
python dreamer.py --device 'cuda:0' --task dmc2gym_walker_walk \
    --logdir $log_directory \
    --seed 0 --configs defaults dmc2gym\
    --traverse True --beta_vae True  --warmup False  --tcvae True --encoder_kind 'beta-vae'\
    --method_name 'diswm' --cross_domain False \
    --distillation False --color_distractor True\
    --logdirname 'tcvae-tc_recon'

# just 1 beta, no alpha and gamma
python dreamer.py --device 'cuda:0' --task dmc2gym_walker_walk \
    --logdir $log_directory \
    --seed 0 --configs defaults dmc2gym\
    --traverse True --beta_vae True  --warmup False  --tcvae True --encoder_kind 'beta-vae'\
    --method_name 'diswm' --cross_domain False \
    --distillation False --color_distractor True\
    --beta_vae_beta 1 --beta_vae_alpha 0 --beta_vae_gamma 0 --beta_vae_reconweight 1\
    --logdirname 'tcvae-tc_recon'

# just 1 beta and no reconstruction loss considered
python dreamer.py --device 'cuda:0' --task dmc2gym_walker_walk \
    --logdir $log_directory \
    --seed 0 --configs defaults dmc2gym\
    --traverse True --beta_vae True  --warmup False  --tcvae True --encoder_kind 'beta-vae'\
    --method_name 'diswm' --cross_domain False \
    --distillation False --color_distractor True\
    --beta_vae_beta 1 --beta_vae_alpha 0 --beta_vae_gamma 0 --beta_vae_reconweight 0\
    --logdirname 'tcvae-tc'


#pmax
#pmax with recon loss
# python dreamer.py --device 'cuda:0' --task dmc2gym_walker_walk \
#     --logdir $log_directory \
#     --seed 0 --configs defaults dmc2gym\
#     --traverse True --beta_vae False  --warmup False  --tcvae False --encoder_kind 'pmax'\
#     --method_name 'diswm' --cross_domain False \
#     --distillation False --color_distractor True\
#     --beta_vae_beta 0 --beta_vae_reconweight 1\
#     --logdirname 'pmax_recon'

#notyet!
