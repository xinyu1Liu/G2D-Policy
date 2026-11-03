"""Evaluate the hierarchical policy in simulation (500 episodes by default); see README "Evaluation"."""
import pathlib

import hydra

from g2d_policy.workspace import LowLevelWorkspace


@hydra.main(version_base=None,
            config_path=str(pathlib.Path(__file__).parent.parent.joinpath('g2d_policy', 'config')),
            config_name='low_level')
def main(cfg):
    LowLevelWorkspace(cfg).eval()


if __name__ == "__main__":
    main()
