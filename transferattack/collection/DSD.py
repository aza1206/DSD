"""
DSD — Dual Stochastic Diversification for Transferable Adversarial Attacks on ViTs.

We frame transfer-attack failure modes as two orthogonal axes of stochasticity:

  Axis-1  (perturbation-space smoothing)
    The crafted δ contains surrogate-specific high-frequency noise that
    fails to transfer.  We reduce this with three mechanisms:
      * FFF — Feature Frequency Filtering
              low-pass FFT on per-block patch features (forward hooks)
      * GFF — Gradient Frequency Filtering
              low-pass FFT on the input-space gradient
      * PGN — Penalizing Gradient Norm  (Ge et al., NeurIPS 2023)
              neighborhood gradient averaging for flat local maxima

  Axis-2  (model-space diversification)
    Even a perfectly smooth δ can overfit to a single surrogate's
    idiosyncratic heads / MLP channels.  We attack this with three
    light-weight ops resampled INDEPENDENTLY per PGN forward:
      attn_op ∈ {none, sparse, shuffle}
        sparse  : Bernoulli mask on attn_drop output  (default 40 % drop)
        shuffle : random permutation of a head subset (default 45 %)
      mlp_op  ∈ {none, feat_drop}
        feat_drop: Bernoulli mask on mlp output       (default 30 % drop)

Because PGN already runs 2 * num_neighbor forwards per outer iteration,
per-forward resampling turns its existing Monte-Carlo estimator into a
joint expectation
        E_{M ~ P_DSD , ξ ~ N}[∇L( x + ξ ; M ∘ f_θ )]
at zero extra compute — ~200 distinct surrogate configurations per attack.

'none' op probability is kept high (0.4 attn / 0.6 mlp) so the CE training
signal is preserved (see paper §4 ablation).

Surrogates supported: ViT-B, DeiT-B, PiT-T/B, CaiT-S.

----------------------------------------------------------------------------
This file consolidates code from two prior open-source projects:
  * TransferAttack — https://github.com/Trustworthy-AI-Group/TransferAttack
                     (MI-FGSM base class, hook plumbing, attack API)
  * FPR (NeurIPS 2024) — https://github.com/RYC-98/FPR
                         (FFF / GFF mechanisms, model-specific hook layouts)
The DSD ops (Axis-2) and the per-PGN-forward resampling coupling are the
contribution of this work.
"""

import random
from functools import partial

import torch

from ..gradient.mifgsm import MIFGSM
from ..utils import wrap_model


class DSD(MIFGSM):
    # =================================================================
    #  Construction
    # =================================================================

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
        attack='DSD',

        # ---- Axis-1 : FFF (feature-frequency low-pass) ----
        fff_layers=None,                # which transformer blocks to hook
        fff_keep_ratio=0.5,
        fff_strength=0.4,

        # ---- Axis-1 : GFF (gradient-frequency low-pass) ----
        gff_keep_ratio=0.5,
        gff_strength=0.3,

        # ---- Axis-1 : PGN (neighborhood gradient averaging) ----
        num_neighbor=20,
        beta=3.0,
        gamma=0.5,

        # ---- Axis-2 : per-forward model-side diversification ----
        # 'none' weights are deliberately high so CE signal is preserved.
        p_attn_none=0.4,
        p_attn_sparse=0.3,
        p_attn_shuffle=0.3,
        p_mlp_none=0.6,
        p_mlp_featdrop=0.4,
        sparse_p=0.4,
        shuffle_ratio=0.45,
        feat_drop_p=0.3,
        dsd_layers=None,                # which blocks receive Axis-2 ops

        **kwargs,
    ):
        super().__init__(
            model_name, epsilon, alpha, epoch, decay,
            targeted, random_start, norm, loss, device, attack,
        )

        self.model_name = model_name
        self.model = self.model[1]                # unwrap Normalize wrapper

        # ---- Axis-1 hyperparameters ----
        self.fff_keep_ratio = float(fff_keep_ratio)
        self.fff_strength   = float(fff_strength)
        self.gff_keep_ratio = float(gff_keep_ratio)
        self.gff_strength   = float(gff_strength)
        self.num_neighbor   = int(num_neighbor)
        self.zeta           = float(beta) * epsilon
        self.gamma          = float(gamma)

        self._fff_mask_cache = {}
        self._gff_mask_cache = {}

        self.fff_layers = fff_layers
        self._set_layer_defaults()

        self._register_axis1_hooks()

        # ---- Axis-2 hyperparameters ----
        ap = [p_attn_none, p_attn_sparse, p_attn_shuffle]
        ap = [x / sum(ap) for x in ap]
        mp = [p_mlp_none, p_mlp_featdrop]
        mp = [x / sum(mp) for x in mp]
        self._attn_op_probs = ap
        self._mlp_op_probs  = mp

        self.sparse_p      = float(sparse_p)
        self.shuffle_ratio = float(shuffle_ratio)
        self.feat_drop_p   = float(feat_drop_p)

        all_blocks = self._enumerate_blocks()
        n = len(all_blocks)
        self.dsd_layers = (list(range(n)) if dsd_layers is None
                           else list(dsd_layers))
        self._dsd_attn_ops = ['none'] * n
        self._dsd_mlp_ops  = ['none'] * n

        self._register_axis2_hooks(all_blocks)

        # Wrap with Normalize (ImageNet stats) for inference compatibility.
        self.model = wrap_model(self.model.eval().cuda())

    def _set_layer_defaults(self):
        if 'cait' in self.model_name:
            if self.fff_layers is None:
                self.fff_layers = [18, 19, 20, 21, 22, 23]
        else:
            # ViT-B / DeiT-B / PiT — last 6 of 12 blocks
            if self.fff_layers is None:
                self.fff_layers = [6, 7, 8, 9, 10, 11]

    def _enumerate_blocks(self):
        """Flat list of transformer blocks across architectures.
        ViT/DeiT/CaiT expose .blocks; PiT exposes .transformers[*].blocks."""
        if hasattr(self.model, 'blocks'):
            return list(self.model.blocks)
        if hasattr(self.model, 'transformers'):
            blocks = []
            for stage in self.model.transformers:
                if hasattr(stage, 'blocks'):
                    blocks.extend(stage.blocks)
            return blocks
        return []

    # =================================================================
    #  Forward — PGN neighborhood loop. FFF hooks are active inside every
    #  call; Axis-2 ops are refreshed before every get_logits().
    # =================================================================

    def forward(self, data, label, **kwargs):
        if self.targeted:
            assert len(label) == 2
            label = label[1]

        data  = data.clone().detach().to(self.device)
        label = label.clone().detach().to(self.device)
        delta = self.init_delta(data)

        momentum = 0
        for _ in range(self.epoch):
            avg_grad = self._neighbor_grad(data, delta, label)
            avg_grad = self._apply_gff(avg_grad)
            momentum = self.get_momentum(avg_grad, momentum)
            delta    = self.update_delta(delta, data, momentum, self.alpha)

        return delta.detach()

    def _neighbor_grad(self, data, delta, label):
        """
        PGN neighborhood gradient. For each of `num_neighbor` draws:
          1. x_near = x_adv + uniform-ξ within ζ-ball
          2. forward (FFF + Axis-2 hooks active) -> g1
          3. lookahead step toward ascent -> x_next
          4. forward (FFF + Axis-2 hooks active) -> g2
          5. accumulate (1-γ) g1 + γ g2
        """
        accumulated = 0
        for _ in range(self.num_neighbor):
            noise  = torch.zeros_like(delta).uniform_(-self.zeta, self.zeta)
            x_near = self.transform(data + delta + noise)

            logits = self.get_logits(x_near)
            loss   = self.get_loss(logits, label)
            g1     = self.get_grad(loss, delta)

            x_next = self.transform(
                x_near + self.alpha * (
                    -g1 / (torch.abs(g1).mean(dim=(1, 2, 3), keepdim=True) + 1e-8)
                )
            )

            logits2 = self.get_logits(x_next)
            loss2   = self.get_loss(logits2, label)
            g2      = self.get_grad(loss2, delta)

            accumulated = accumulated + (1 - self.gamma) * g1 + self.gamma * g2

        return accumulated / self.num_neighbor

    # =================================================================
    #  Axis-1 / GFF — FFT low-pass on the averaged input gradient
    # =================================================================

    def _apply_gff(self, grad):
        B, C, H, W = grad.shape
        freq     = torch.fft.fft2(grad, norm='ortho')
        mask     = self._get_freq_mask(H, W, self.gff_keep_ratio,
                                       freq.device, self._gff_mask_cache)
        filtered = torch.fft.ifft2(freq * mask, norm='ortho').real
        return (1.0 - self.gff_strength) * grad + self.gff_strength * filtered

    @staticmethod
    def _get_freq_mask(H, W, keep_ratio, device, cache):
        key = (H, W, float(keep_ratio))
        if key in cache and cache[key].device == device:
            return cache[key]
        fy = torch.arange(H, dtype=torch.float32, device=device)
        fx = torch.arange(W, dtype=torch.float32, device=device)
        fy = torch.min(fy, H - fy)
        fx = torch.min(fx, W - fx)
        fy, fx = torch.meshgrid(fy, fx, indexing='ij')
        dist     = (fy ** 2 + fx ** 2).sqrt()
        max_dist = ((H / 2) ** 2 + (W / 2) ** 2) ** 0.5
        sigma    = keep_ratio * max_dist
        mask     = torch.exp(-dist ** 2 / (2 * sigma ** 2 + 1e-8))
        mask     = mask.unsqueeze(0).unsqueeze(0)
        cache[key] = mask
        return mask

    # =================================================================
    #  Axis-1 / FFF hook registration
    # =================================================================

    def _register_axis1_hooks(self):
        is_pit = 'pit' in self.model_name
        if is_pit:
            blocks = self._enumerate_blocks()
        else:
            blocks = list(getattr(self.model, 'blocks', []))

        for i in self.fff_layers:
            if i < len(blocks):
                blocks[i].register_forward_hook(
                    partial(self._fff_hook,
                            keep_ratio=self.fff_keep_ratio,
                            strength=self.fff_strength,
                            attack_instance=self,
                            is_pit=is_pit))

    @staticmethod
    def _fff_hook(module, inp, output, keep_ratio, strength,
                  attack_instance, is_pit=False):
        # PiT — 4D feature map [B, C, H, W]
        if is_pit and output.dim() == 4:
            B, C, H, W = output.shape
            freq     = torch.fft.fft2(output, norm='ortho')
            mask     = attack_instance._get_freq_mask(
                H, W, keep_ratio, freq.device, attack_instance._fff_mask_cache)
            filtered = torch.fft.ifft2(freq * mask, norm='ortho').real
            return (1.0 - strength) * output + strength * filtered

        # ViT / DeiT / CaiT — 3D [B, N, D] with leading CLS token
        if output.dim() != 3:
            return output

        B, N, D     = output.shape
        num_patches = N - 1
        H = W = int(num_patches ** 0.5)
        if H * W != num_patches:
            return output

        cls     = output[:, 0:1, :]
        patches = output[:, 1:,  :]

        spatial  = patches.reshape(B, H, W, D).permute(0, 3, 1, 2)
        freq     = torch.fft.fft2(spatial, norm='ortho')
        mask     = attack_instance._get_freq_mask(
            H, W, keep_ratio, freq.device, attack_instance._fff_mask_cache)
        filtered = torch.fft.ifft2(freq * mask, norm='ortho').real
        p_out    = filtered.permute(0, 2, 3, 1).reshape(B, num_patches, D)
        p_out    = (1.0 - strength) * patches + strength * p_out

        return torch.cat([cls, p_out], dim=1)

    # =================================================================
    #  Axis-2 / DSD ops — per-block, per-forward stochastic model variant
    # =================================================================

    _ATTN_OPS = ('none', 'sparse', 'shuffle')
    _MLP_OPS  = ('none', 'feat_drop')

    def _register_axis2_hooks(self, all_blocks):
        for l, blk in enumerate(all_blocks):
            if l not in self.dsd_layers:
                continue
            if hasattr(blk, 'attn') and hasattr(blk.attn, 'attn_drop'):
                blk.attn.attn_drop.register_forward_hook(self._mk_attn_hook(l))
            if hasattr(blk, 'mlp'):
                blk.mlp.register_forward_hook(self._mk_mlp_hook(l))

    def _mk_attn_hook(self, l):
        def _h(module, inp, out):
            op = self._dsd_attn_ops[l]
            if op == 'sparse':
                mask = (torch.rand_like(out) > self.sparse_p).float()
                return out * mask
            if op == 'shuffle':
                if out.dim() != 4:
                    return out
                _, H, _, _ = out.shape
                n = max(1, int(H * self.shuffle_ratio))
                if n < 2:
                    return out
                idx           = torch.randperm(H, device=out.device)[:n]
                sorted_idx, _ = idx.sort()
                new_out       = out.clone()
                new_out[:, idx] = out[:, sorted_idx]
                return new_out
            return out
        return _h

    def _mk_mlp_hook(self, l):
        def _h(module, inp, out):
            if self._dsd_mlp_ops[l] == 'feat_drop':
                mask = (torch.rand_like(out) > self.feat_drop_p).float()
                return out * mask
            return out
        return _h

    def _refresh_ops(self):
        for l in self.dsd_layers:
            self._dsd_attn_ops[l] = random.choices(
                self._ATTN_OPS, weights=self._attn_op_probs, k=1)[0]
            self._dsd_mlp_ops[l]  = random.choices(
                self._MLP_OPS,  weights=self._mlp_op_probs,  k=1)[0]

    def get_logits(self, x, **kwargs):
        # Refresh op draws before every forward — this is the key coupling
        # with PGN's existing Monte-Carlo loop.
        self._refresh_ops()
        return self.model(x)
