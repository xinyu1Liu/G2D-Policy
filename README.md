# G2D-Policy: From Grasps to Dexterity

**Ying Yuan\*, Xinyu Liu\*, Sriram Krishna, David Held** · CoRL 2026

[[Paper]](https://arxiv.org/abs/2606.30749) [[Website]](https://yingyuan0414.github.io/grasp2dexterity/) [[DexCraft]](https://github.com/YingYuan0414/DexCraft) [[Data]](https://huggingface.co/datasets/YingYuan0414/DexCraft)

This repository contains the policy code for
**From Grasps to Dexterity: Large-Scale Grasp Pretraining for Dexterous Manipulation**.
The high-level policy predicts 16 goal hand keypoints; the low-level diffusion policy turns those
goals into action chunks. We pretrain the low-level policy on floating Shadow hand trajectories,
then fine-tune it on six DexCraft tasks with an xArm6 and LEAP hand.

The paper's simulation pipeline spans two repositories:

| Repository | What it provides |
|------------|------------------|
| [DexCraft](https://github.com/YingYuan0414/DexCraft) | The six simulation tasks, robot and object assets, teleoperation and MimicGen scripts, and the generator for G2D-Pretrain trajectories. |
| This repository | The high-level and low-level policies, the Shadow-to-LEAP action adaptor, training and evaluation scripts, and experiment configs. |

## Installation

Install [DexCraft](https://github.com/YingYuan0414/DexCraft#installation) first, then install this
package in the same pixi environment:

```sh
git clone https://github.com/YingYuan0414/DexCraft.git
cd DexCraft
pixi install
pixi run install-pytorch3d
pixi run install-robomimic
pixi shell
pip install -e /path/to/G2D-Policy
cd /path/to/G2D-Policy
```

## Data

Follow the [DexCraft README](https://github.com/YingYuan0414/DexCraft) to
[download and render task demonstrations](https://github.com/YingYuan0414/DexCraft#generating-demos-with-mimicgen)
and [generate G2D-Pretrain trajectories](https://github.com/YingYuan0414/DexCraft#dexonomy-trajectories-for-pre-training).
This repository expects the resulting files at these paths, relative to its root:

| Input | Expected path in this repository |
|-------|----------------------------------|
| Rendered task demonstrations | `data/dexcraft/<config-name>/demo_obs.hdf5` |
| G2D-Pretrain trajectories | `data/g2d_pretrain/<grasp_type>/demo_<i>/{actions,state,pointcloud,hand_pcd,goal_gripper_pcd}.npy` |


## Pretraining

Pretrain the low-level policy with `torchrun`. For four GPUs on one machine:

```sh
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nnodes=1 --nproc-per-node=4 \
    scripts/pretrain_low_level.py task.dataset.dataset_path=data/g2d_pretrain \
    hydra.run.dir=data/outputs/g2d_pretrain \
    dataloader.num_workers=4 val_dataloader.num_workers=4
```

For `method=g2d_policy`, place the pretrained checkpoint at its default path:

```sh
mkdir -p ckpts
cp data/outputs/g2d_pretrain/checkpoints/latest.ckpt ckpts/g2d_pretrain_low_level.ckpt
```

To use another location, pass `training.pretrained_ckpt=<path>` when fine-tuning.

## Finetuning on DexCraft

`task.dataset.n_demo` selects the first 20, 50, or 100 task demonstrations for the low-level policy.

The paper's simulation results use one **high-level subgoal policy** per task for every method and demo
budget. These checkpoints are on the [DexCraft dataset page](https://huggingface.co/datasets/YingYuan0414/DexCraft)
under `checkpoints/high_level/<task>.pt`. To reproduce the paper, download them and skip high-level training:

```sh
huggingface-cli download YingYuan0414/DexCraft --repo-type dataset --local-dir data/dexcraft_hf \
    --include "checkpoints/high_level/*"
```

To train your own high-level subgoal policy instead:

```sh
python scripts/train_high_level.py task=spraybottle task.dataset.n_demo=20 \
    hydra.run.dir=data/outputs/high_level/spraybottle_n20
```

This writes `data/outputs/high_level/spraybottle_n20/high_level.pt`.

Train the **low-level policy** with one of the two hierarchical methods:

```sh
# G2D-Policy: fine-tune the G2D-Pretrain checkpoint with the Shadow-to-LEAP adaptor.
python scripts/train_low_level.py task=spraybottle method=g2d_policy task.dataset.n_demo=20 \
    hydra.run.dir=data/outputs/g2d_policy/spraybottle_n20

# HP-Scratch: train the same hierarchy without grasp pretraining.
python scripts/train_low_level.py task=spraybottle method=hp_scratch task.dataset.n_demo=20 \
    hydra.run.dir=data/outputs/hp_scratch/spraybottle_n20
```

Each low-level run writes `<run-dir>/checkpoints/latest.ckpt`. Without an explicit `hydra.run.dir`,
runs write to `data/outputs/<date>/<time>_<name>_<task>/`.

## Evaluation

Supply the matching task and method, along with both policy checkpoints. To reproduce the paper, use the
released high-level checkpoint of the task:

```sh
python scripts/eval.py task=spraybottle method=g2d_policy \
    eval.ckpt=data/outputs/g2d_policy/spraybottle_n20/checkpoints/latest.ckpt \
    eval.high_level_ckpt=data/dexcraft_hf/checkpoints/high_level/SprayBottle-v1.pt
```

A high-level policy you trained yourself goes in the same place, e.g.
`eval.high_level_ckpt=data/outputs/high_level/spraybottle_n20/high_level.pt`.

Evaluation runs 500 episodes by default (`task.env_runner.n_episodes`) and writes the success rate
to `eval_results.txt` in the run directory. Add `task.env_runner.save_video=true` to record videos.

## Repository structure

```text
g2d_policy/
  config/       task, method, pretraining, and training configs
  dataset/      DexCraft demonstrations and G2D-Pretrain trajectories
  env/          DexCraft environment and action-chunk wrapper
  env_runner/   closed-loop simulation evaluation
  model/        point-cloud encoders, diffusion model, and shared modules
  policy/       high-level subgoal predictor and low-level controller
  workspace.py  low-level training, checkpointing, and evaluation
scripts/        pretrain, train high/low level, and evaluate
```

## Acknowledgments

This code builds on [3D Diffusion Policy](https://github.com/YanjieZe/3D-Diffusion-Policy),
[Diffusion Policy](https://github.com/real-stanford/diffusion_policy),
[3D Diffuser Actor](https://github.com/nickgkan/3d_diffuser_actor),
[ArticuBot](https://github.com/yufeiwang63/ArticuBot),
[Pointnet_Pointnet2_pytorch](https://github.com/yanx27/Pointnet_Pointnet2_pytorch), and
[diffusers](https://github.com/huggingface/diffusers). We thank their authors for releasing their
code.

## Citation

```bibtex
@inproceedings{yuan2026grasps,
  title={From Grasps to Dexterity: Large-Scale Grasp Pretraining for Dexterous Manipulation},
  author={Ying Yuan and Xinyu Liu and Sriram Krishna and David Held},
  booktitle={Conference on Robot Learning (CoRL)},
  year={2026}
}
```
