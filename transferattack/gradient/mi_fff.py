from functools import partial

import torch

from ..gradient.mifgsm import MIFGSM
from ..utils import *


# =====================================================================
#  Feature Frequency Filtering — shared mixin
# =====================================================================

class _FFFMixin:
    """
    Mixin that attaches Frequency Filtering hooks to supported ViT-family models.

    Supported models & their block structures:
      - vit_base_patch16_224       : model.blocks[i]           CLS=1, N=197
      - deit_base_distilled_patch16_224 : model.blocks[i]     CLS+DISTILL=2, N=198
      - cait_s24_224               : model.blocks[i]           no CLS, N=196
                                     model.blocks_token_only[i] CLS=1, N=197
      - pit_ti_224                 : model.transformers[s].blocks[b]  CLS=1, N=1+HW
                                     Stage 0: 27×27, Stage 1: 14×14, Stage 2: 7×7
    """

    # --- public entry point -----------------------------------------------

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
            # fff_layers: patch-block indices (list of int)
            # fff_ca_layers: class-attn block indices (list of int, optional)
            patch_layers = fff_layers if not isinstance(fff_layers[0], tuple) else \
                           [l for (t, l) in fff_layers if t == 'patch']
            self._register_cait_patch(model, patch_layers)

        elif model_name == 'pit_ti_224':
            # fff_layers: list of (stage_idx, block_idx) tuples
            self._register_pit(model, fff_layers)

    # --- per-architecture registration -----------------------------------

    def _register_vit(self, model, layers, num_special):
        """ViT / DeiT: model.blocks[i],  output (B, N, D), first num_special = special tokens."""
        num_blocks = len(model.blocks)
        for i in layers:
            if i < num_blocks:
                model.blocks[i].register_forward_hook(
                    partial(_FFFMixin._hook_with_special,
                            num_special=num_special,
                            fff_obj=self)
                )

    def _register_cait_patch(self, model, layers):
        """CaiT patch blocks: output (B, 196, D), NO special token."""
        num_blocks = len(model.blocks)
        for i in layers:
            if i < num_blocks:
                model.blocks[i].register_forward_hook(
                    partial(_FFFMixin._hook_no_special, fff_obj=self)
                )

    def _register_pit(self, model, layers):
        """PiT: layers = list of (stage_idx, block_idx) tuples."""
        num_stages = len(model.transformers)
        for (s, b) in layers:
            if s < num_stages and b < len(model.transformers[s].blocks):
                model.transformers[s].blocks[b].register_forward_hook(
                    partial(_FFFMixin._hook_with_special,
                            num_special=1,
                            fff_obj=self)
                )

    # --- hooks -----------------------------------------------------------

    @staticmethod
    def _hook_with_special(module, input, output, num_special, fff_obj):
        """
        FFF hook for models that have special token(s) at the front.
        output: (B, N, D)  — first num_special positions are special tokens.
        """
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
        """
        FFF hook for models with NO special token (CaiT patch blocks).
        output: (B, N, D) — all tokens are patch tokens.
        """
        B, N, D = output.shape
        H = W = int(N ** 0.5)
        if H * W != N:
            return output

        filtered = _FFFMixin._apply_fft_filter(output, B, H, W, D, fff_obj)
        return (1.0 - fff_obj._fff_strength) * output + fff_obj._fff_strength * filtered

    # --- core FFT logic --------------------------------------------------

    @staticmethod
    def _apply_fft_filter(patch_tokens, B, H, W, D, fff_obj):
        """2D FFT → Gaussian low-pass mask → IFFT on patch token spatial grid."""
        spatial = patch_tokens.reshape(B, H, W, D).permute(0, 3, 1, 2)  # (B,D,H,W)
        freq = torch.fft.fft2(spatial, norm='ortho')
        mask = fff_obj._get_freq_mask(H, W, fff_obj._fff_keep_ratio, freq.device)
        spatial_filtered = torch.fft.ifft2(freq * mask, norm='ortho').real
        return spatial_filtered.permute(0, 2, 3, 1).reshape(B, H * W, D)

    def _get_freq_mask(self, H, W, keep_ratio, device):
        """Gaussian low-pass mask (DC at corner). Cached per (H, W, device)."""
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
        mask = mask.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)

        self._freq_mask_cache[key] = mask
        return mask


# =====================================================================
#  MI-FGSM + FFF
# =====================================================================

class MI_FFF(MIFGSM, _FFFMixin):
    """
    MI-FGSM with Feature Frequency Filtering (FFF).

    'Boosting Adversarial Attacks with Momentum (CVPR 2018)'
    + Feature Frequency Filtering for transferability.

    FFF는 중간 feature map의 저주파 성분(모델 간 공유)만 남겨
    adversarial 최적화 방향을 transferable한 방향으로 유도합니다.

    Supported models:
      - vit_base_patch16_224            fff_layers: list[int]
      - deit_base_distilled_patch16_224 fff_layers: list[int]
      - cait_s24_224                    fff_layers: list[int]  (patch block indices)
      - pit_ti_224                      fff_layers: list[(stage, block)]

    Official MI-FGSM arguments:
        epsilon=16/255, alpha=1.6/255, epoch=10, decay=1.

    Example:
        python main.py --attack mi_fff --model vit_base_patch16_224
    """

    # Default fff_layers per model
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
        epoch=10,
        decay=1.0,
        targeted=False,
        random_start=False,
        norm='linfty',
        loss='crossentropy',
        device=None,
        attack='MI-FFF',
        # ===== FFF options =====
        fff_layers=None,
        fff_keep_ratio=0.5,
        fff_strength=0.4,
        **kwargs
    ):
        super().__init__(
            model_name, epsilon, alpha, epoch, decay,
            targeted, random_start, norm, loss, device, attack
        )

        self.model_name = model_name
        self.model = self.model[1]

        fff_layers = fff_layers if fff_layers is not None \
            else self._DEFAULT_FFF_LAYERS.get(model_name, [6, 7, 8, 9, 10, 11])

        # Register FFF hooks via mixin
        self.register_fff_hooks(
            self.model, model_name, fff_layers, fff_keep_ratio, fff_strength
        )

        self.model = wrap_model(self.model.eval().cuda())

    def forward(self, data, label, **kwargs):
        if self.targeted:
            assert len(label) == 2
            label = label[1]

        data = data.clone().detach().to(self.device)
        label = label.clone().detach().to(self.device)

        delta = self.init_delta(data)
        momentum = 0

        for _ in range(self.epoch):
            logits = self.get_logits(self.transform(data + delta, momentum=momentum))
            loss = self.get_loss(logits, label)
            grad = self.get_grad(loss, delta)
            momentum = self.get_momentum(grad, momentum)
            delta = self.update_delta(delta, data, momentum, self.alpha)

        return delta.detach()