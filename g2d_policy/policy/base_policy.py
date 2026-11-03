from typing import Dict
import torch
from g2d_policy.model.common.module_attr_mixin import ModuleAttrMixin
from g2d_policy.model.common.normalizer import LinearNormalizer

class BasePolicy(ModuleAttrMixin):
    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """obs_dict: {key: (B, To, ...)} -> {'action': (B, Ta, Da), ...}"""
        raise NotImplementedError()

    def reset(self):
        pass

    def set_normalizer(self, normalizer: LinearNormalizer):
        raise NotImplementedError()
