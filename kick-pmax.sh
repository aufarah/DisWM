export log_directory="/data_all/aufar/diswm/DisWM/logdir"
export dataset_directory="/data_all/aufar/diswm/DisWM/datadir/Cheetah_Run"
export WANDB_MODE=disabled

# literally only reconstruction loss considered
python dreamer.py --device 'cuda:0' --task dmc2gym_walker_walk \
    --logdir $log_directory \
    --seed 0 --configs defaults dmc2gym\
    --traverse True --beta_vae False  --warmup False  --tcvae False --encoder_kind 'pmax'\
    --method_name 'diswm' --cross_domain False \
    --distillation False --color_distractor True\
    --beta_vae_beta 0 --beta_vae_reconweight 1