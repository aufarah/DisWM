export log_directory="/data_all/aufar/diswm/DisWM/logdir"
export dataset_directory="/data_all/aufar/diswm/DisWM/datadir/Cheetah_Run"
export WANDB_MODE=disabled

# For training Video Pred
python dreamer.py --configs defaults dmc2gym \
    --device 'cuda:0' --task dmc2gym_cheetah_run \
    --logdir $log_directory \
    --seed 0 --beta_vae_pretrain True --beta_vae True \
    --pretrain_datasets_path $dataset_directory

# For training WM with default beta_vae_beta
python dreamer.py --device 'cuda:0' --task dmc2gym_walker_walk \
    --logdir $log_directory \
    --pretrain_checkpoint_path ./checkpoints/dmc2gym_cheetah_run \
    --seed 0 --configs defaults dmc2gym --traverse True --beta_vae True  --tcvae False\
    --method_name 'diswm' --cross_domain False \
    --distillation True --color_distractor True


# For training WM beta_vae_beta = 1, i.e. regular VAE
python dreamer.py --device 'cuda:0' --task dmc2gym_walker_walk \
    --logdir $log_directory \
    --pretrain_checkpoint_path ./checkpoints/dmc2gym_cheetah_run \
    --seed 0 --configs defaults dmc2gym --traverse True --beta_vae True --beta_vae_beta 1 \
    --method_name 'diswm' --cross_domain False \
    --distillation True --color_distractor True

# For training WM beta_vae_beta = 1, i.e. regular VAE + KL annealing
python dreamer.py --device 'cuda:0' --task dmc2gym_walker_walk \
    --logdir $log_directory \
    --pretrain_checkpoint_path ./checkpoints/dmc2gym_cheetah_run \
    --seed 0 --configs defaults dmc2gym --traverse True --beta_vae True --beta_vae_beta 1 --warmup True \
    --method_name 'diswm' --cross_domain False \
    --distillation True --color_distractor True


# TCVAE BLOCK
# Change the alpha-beta-gamma in configs.yaml!

# Default - Without Distillation nor Annealing
python dreamer.py --device 'cuda:0' --task dmc2gym_walker_walk \
    --logdir $log_directory \
    --seed 0 --configs defaults dmc2gym --traverse True --beta_vae True  --warmup False \
    --method_name 'diswm' --cross_domain False \
    --distillation False --color_distractor True

# For training WM beta_vae_beta = 1, i.e. regular VAE + KL annealing
python dreamer.py --device 'cuda:0' --task dmc2gym_walker_walk \
    --logdir $log_directory \
    --pretrain_checkpoint_path ./checkpoints/dmc2gym_cheetah_run \
    --seed 0 --configs defaults dmc2gym --traverse True --beta_vae True  --warmup True \
    --method_name 'diswm' --cross_domain False \
    --distillation False --color_distractor True