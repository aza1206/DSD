from functools import partial

import torch

from ..gradient.gra import GRA
from ..utils import *


# =====================================================================
#  Feature Frequency Filtering — shared mixin (identical across *_fff files)
# =====================================================================

class _FFFMixin:
    """
    Mixin that attaches Frequency Filtering hooks to supported ViT-family models.

    Supported models & their block structures:
      - vit_base_patch16_224            : model.blocks[i]                  CLS=1,  N=197
      - deit_base_distilled_patch16_224 : model.blocks[i]                  CLS+D=2, N=198
      - cait_s24_224                    : model.blocks[i]                  no CLS, N=196
      - pit_ti_224                      : model.transformers[s].blocks[b]  CLS=1,  N=1+HW
    """

    def register_fff_hooks(self, model, model_name,
                           fff_layers, fff_keep_ratio, fff_strength):
        self._fff_keep_ratio = fff_keep_ratio
        self._fff_strength = fff_strength
        self._freq_mask_cache = {}

        if model_name == 'vit_base_patch16_224':
            self._register_vit(model, fff_layers, num_special=1)
        elif model_name == 'deit_base_distilled_patch16_224':
            self._register_vit(model, fff_layers, num_special=2)
        elif model_name == 'cait_s24_224':
            self._register_cait_patch(model, fff_layers)
        elif model_name == 'pit_ti_224':
            self._register_pit(model, fff_layers)

    def _register_vit(self, model, layers, num_special):
        num_blocks = len(model.blocks)
        for i in layers:
            if i < num_blocks:
                model.blocks[i].register_forward_hook(
                    partial(_FFFMixin._hook_with_special,
                            num_special=num_special, fff_obj=self)
                )

    def _register_cait_patch(self, model, layers):
        num_blocks = len(model.blocks)
        for i in layers:
            if i < num_blocks:
                model.blocks[i].register_forward_hook(
                    partial(_FFFMixin._hook_no_special, fff_obj=self)
                )

    def _register_pit(self, model, layers):
        num_stages = len(model.transformers)
        for (s, b) in layers:
            if s < num_stages and b < len(model.transformers[s].blocks):
                model.transformers[s].blocks[b].register_forward_hook(
                    partial(_FFFMixin._hook_with_special,
                            num_special=1, fff_obj=self)
                )

    @staticmethod
    def _hook_with_special(module, input, output, num_special, fff_obj):
        B, N, D = output.shape
        num_patches = N - num_special
        H = W = int(num_patches ** 0.5)
        if H * W != num_patches:
            return output

        special = output[:, :num_special, :]
        patches = output[:, num_special:, :]
        filtered = _FFFMixin._apply_fft_filter(patches, B, H, W, D, fff_obj)
        patch_out = (1.0 - fff_obj._fff_strength) * patches + fff_obj._fff_strength * filtered
        return torch.cat([special, patch_out], dim=1)

    @staticmethod
    def _hook_no_special(module, input, output, fff_obj):
        B, N, D = output.shape
        H = W = int(N ** 0.5)
        if H * W != N:
            return output
        filtered = _FFFMixin._apply_fft_filter(output, B, H, W, D, fff_obj)
        return (1.0 - fff_obj._fff_strength) * output + fff_obj._fff_strength * filtered

    @staticmethod
    def _apply_fft_filter(patch_tokens, B, H, W, D, fff_obj):
        spatial = patch_tokens.reshape(B, H, W, D).permute(0, 3, 1, 2)
        freq = torch.fft.fft2(spatial, norm='ortho')
        mask = fff_obj._get_freq_mask(H, W, fff_obj._fff_keep_ratio, freq.device)
        spatial_filtered = torch.fft.ifft2(freq * mask, norm='ortho').real
        return spatial_filtered.permute(0, 2, 3, 1).reshape(B, H * W, D)

    def _get_freq_mask(self, H, W, keep_ratio, device):
        key = (H, W, str(device))
        if key in self._freq_mask_cache:
            return self._freq_mask_cache[key]

        freq_y = torch.arange(H, dtype=torch.float32, device=device)
        freq_x = torch.arange(W, dtype=torch.float32, device=device)
        freq_y = torch.min(freq_y, H - freq_y)
        freq_x = torch.min(freq_x, W - freq_x)

        fy, fx = torch.meshgrid(freq_y, freq_x, indexing='ij')
        dist = (fy ** 2 + fx ** 2).sqrt()
        max_dist = ((H / 2) ** 2 + (W / 2) ** 2) ** 0.5
        sigma = keep_ratio * max_dist
        mask = torch.exp(-dist ** 2 / (2 * sigma ** 2 + 1e-8))
        mask = mask.unsqueeze(0).unsqueeze(0)

        self._freq_mask_cache[key] = mask
        return mask


# =====================================================================
#  GRA + FFF
# =====================================================================

class GRA_FFF(GRA, _FFFMixin):
    """
    GRA (Gradient Relevance Attack) with Feature Frequency Filtering (FFF).

    'Boosting Adversarial Transferability via Gradient Relevance Attack (ICCV 2023)'
    + Feature Frequency Filtering for transferability.

    GRA의 cosine-similarity 기반 gradient 재가중과 FFF를 결합합니다.

    ┌─────────────────────────────────────────────────────────────┐
    │  grad (cur)       ←  FFF-filtered forward (clean delta)     │
    │  samgrad (avg)    ←  FFF-filtered forward (noisy samples)   │
    │  current_grad     =  s * grad + (1-s) * samgrad             │
    │  M (decay ind.)   ←  sign consistency of momentum           │
    │  delta update     ←  M * alpha                              │
    └─────────────────────────────────────────────────────────────┘

    FFF는 모든 forward pass (grad, samgrad 모두)에 hook으로 자동 적용됩니다.

    Supported models:
      - vit_base_patch16_224            fff_layers: list[int]
      - deit_base_distilled_patch16_224 fff_layers: list[int]
      - cait_s24_224                    fff_layers: list[int]  (patch block indices)
      - pit_ti_224                      fff_layers: list[(stage, block)]

    Official GRA arguments:
        epsilon=16/255, alpha=1.6/255, beta=3.5, num_neighbor=5, epoch=10, decay=1.

    Example:
        python main.py --attack gra_fff --model vit_base_patch16_224
    """

    _DEFAULT_FFF_LAYERS = {
        'vit_base_patch16_224':              [6, 7, 8, 9, 10, 11],
        'deit_base_distilled_patch16_224':   [6, 7, 8, 9, 10, 11],
        'cait_s24_224':                      [18, 19, 20, 21, 22, 23],
        'pit_ti_224':                        [(1, 3), (1, 4), (1, 5)],
    }

    def __init__(
        self,
        model_name,
        epsilon=16 / 255,
        alpha=1.6 / 255,
        beta=3.5,
        num_neighbor=5,
        epoch=10,
        decay=1.0,
        targeted=False,
        random_start=False,
        norm='linfty',
        loss='crossentropy',
        device=None,
        attack='GRA-FFF',
        # ===== FFF options =====
        fff_layers=None,
        fff_keep_ratio=0.5,
        fff_strength=0.4,
        **kwargs
    ):
        super().__init__(
            model_name, epsilon, alpha, beta, num_neighbor, epoch, decay,
            targeted, random_start, norm, loss, device, attack
        )

        self.model_name = model_name
        self.model = self.model[1]

        fff_layers = fff_layers if fff_layers is not None \
            else self._DEFAULT_FFF_LAYERS.get(model_name, [6, 7, 8, 9, 10, 11])

        self.register_fff_hooks(
            self.model, model_name, fff_layers, fff_keep_ratio, fff_strength
        )

        self.model = wrap_model(self.model.eval().cuda())

    def get_average_gradient(self, data, delta, label, momentum, **kwargs):
        """
        Neighborhood 샘플들의 평균 gradient 계산.
        FFF hook이 각 forward에 자동 적용되므로
        samgrad도 저주파 필터된 feature 기반으로 계산됩니다.
        """
        grad = 0
        for _ in range(self.num_neighbor):
            noise = torch.zeros_like(delta).uniform_(-self.radius, self.radius).to(self.device)
            logits = self.get_logits(
                self.transform(data + delta + noise, momentum=momentum)
            )
            loss = self.get_loss(logits, label)
            grad += self.get_grad(loss, delta)

        return grad / self.num_neighbor

    def forward(self, data, label, **kwargs):
        if self.targeted:
            assert len(label) == 2
            label = label[1]

        data = data.clone().detach().to(self.device)
        label = label.clone().detach().to(self.device)

        delta = self.init_delta(data)

        eta = 0.94
        M = torch.full_like(delta, 1 / eta)
        momentum = 0

        for _ in range(self.epoch):
            # Current gradient (FFF-filtered features)
            logits = self.get_logits(self.transform(data + delta, momentum=momentum))
            loss = self.get_loss(logits, label)
            grad = self.get_grad(loss, delta)

            # Average gradient over neighborhood (FFF-filtered features)
            samgrad = self.get_average_gradient(data, delta, label, momentum)

            # Cosine-similarity reweighting
            s = self.get_cosine_similarity(grad, samgrad)
            current_grad = s * grad + (1 - s) * samgrad

            last_momentum = momentum
            momentum = self.get_momentum(current_grad, momentum)

            # Decay indicator update
            M = self.get_decay_indicator(M, delta, momentum, last_momentum, eta)

            delta = self.update_delta(delta, data, momentum, M * self.alpha)

        return delta.detach()