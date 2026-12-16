export log_directory="/data_all/aufar/diswm/DisWM/logdir"
export dataset_directory="/data_all/aufar/diswm/DisWM/datadir/Cheetah_Run"
export WANDB_MODE=disabled

# bigger beta, default alpha and gamma
python dreamer.py --device 'cuda:0' --task dmc2gym_walker_walk \
    --logdir $log_directory \
    --seed 0 --configs defaults dmc2gym --traverse True --beta_vae True  --warmup False --tcvae True \
    --method_name 'diswm' --cross_domain False \
    --distillation False --color_distractor True\
    --beta_vae_beta 2

# just 1 beta, no alpha and gamma
python dreamer.py --device 'cuda:0' --task dmc2gym_walker_walk \
    --logdir $log_directory \
    --seed 0 --configs defaults dmc2gym --traverse True --beta_vae True  --warmup False  --tcvae True\
    --method_name 'diswm' --cross_domain False \
    --distillation False --color_distractor True\
    --beta_vae_beta 1 --beta_vae_alpha 0 --beta_vae_gamma 0 --beta_vae_reconweight 1

# just 1 beta and no reconstruction loss considered
python dreamer.py --device 'cuda:0' --task dmc2gym_walker_walk \
    --logdir $log_directory \
    --seed 0 --configs defaults dmc2gym --traverse True --beta_vae True  --warmup False  --tcvae True\
    --method_name 'diswm' --cross_domain False \
    --distillation False --color_distractor True\
    --beta_vae_beta 1 --beta_vae_alpha 0 --beta_vae_gamma 0 --beta_vae_reconweight 0

# literally only reconstruction loss considered
python dreamer.py --device 'cuda:0' --task dmc2gym_walker_walk \
    --logdir $log_directory \
    --seed 0 --configs defaults dmc2gym --traverse True --beta_vae True  --warmup False  --tcvae False\
    --method_name 'diswm' --cross_domain False \
    --distillation False --color_distractor True\
    --beta_vae_beta 0 --beta_vae_reconweight 1

# only recon but longer imaginary horizon (50)
python dreamer.py --device 'cuda:0' --task dmc2gym_walker_walk \
    --logdir $log_directory \
    --seed 0 --configs defaults dmc2gym --traverse True --beta_vae True  --warmup False  --tcvae False\
    --imag_horizon 50 --method_name 'diswm' --cross_domain False \
    --distillation False --color_distractor True\
    --beta_vae_beta 0 --beta_vae_reconweight 1