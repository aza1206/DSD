import torch
import numpy as np

from ..gradient.mifgsm import MIFGSM
from ..utils import *


class GFF_Attack(MIFGSM):
    """
    Gradient Frequency Filtering (GFF) Attack

    A purely gradient-based, model-agnostic adversarial attack that enhances
    transferability by suppressing high-frequency components in the gradient
    signal. No forward hooks or model-internal access required.

    Motivation:
        High-frequency gradient components tend to be surrogate-specific,
        causing adversarial perturbations to overfit to the surrogate model.
        By applying a Gaussian low-pass filter in the frequency domain of
        the gradient, we retain only the low-frequency (transferable) update
        directions, improving black-box transfer success.

    Pipeline (each iteration):
        1. Forward pass: logits = model(x + delta)
        2. Compute loss
        3. Compute gradient: grad ∈ R^(B, C, H, W)
        4. GFF: grad → FFT2 → Gaussian low-pass → IFFT2 → blend with original
        5. Momentum accumulation
        6. Update delta

    Arguments:
        model_name (str): surrogate model name
        epsilon (float): perturbation budget (default: 16/255)
        alpha (float): step size (default: 1.6/255)
        epoch (int): number of attack iterations (default: 10)
        decay (float): momentum decay factor (default: 1.0)
        gff_keep_ratio (float): controls Gaussian low-pass cutoff.
            Higher = more frequencies kept. (default: 0.5)
        gff_strength (float): blending weight between original and filtered
            gradient. 0 = no filtering, 1 = fully filtered. (default: 0.3)

    Example:
        python main.py --attack gff --model vit_base_patch16_224
        python main.py --attack gff --model resnet50
        python main.py --attack gff --model pit_ti_224
    """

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
        attack='GFF_Attack',
        # ===== GFF options =====
        gff_keep_ratio=0.5,
        gff_strength=0.3,
        **kwargs
    ):
        super().__init__(
            model_name, epsilon, alpha, epoch, decay,
            targeted, random_start, norm, loss, device, attack
        )

        self.gff_keep_ratio = float(gff_keep_ratio)
        self.gff_strength = float(gff_strength)

        # Frequency mask cache: (H, W) -> mask tensor
        self._gff_mask_cache = {}

    # =================================================================
    #  FORWARD — pure gradient loop, no hooks
    # =================================================================

    def forward(self, data, label, **kwargs):
        """
        Attack procedure.

        Arguments:
            data: (B, C, H, W) input images
            label: (B,) ground-truth labels (untargeted) or target labels
        """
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

            # GFF: suppress high-frequency gradient components
            grad = self._apply_gff(grad)

            momentum = self.get_momentum(grad, momentum)
            delta = self.update_delta(delta, data, momentum, self.alpha)

        return delta.detach()

    # =================================================================
    #  GFF: Gradient Frequency Filtering
    # =================================================================

    def _apply_gff(self, grad):
        """
        Apply Gaussian low-pass filtering to gradient in frequency domain.

        grad: (B, C, H, W) tensor
        Returns: filtered gradient of same shape
        """
        B, C, H, W = grad.shape

        # To frequency domain (per-channel 2D FFT)
        freq = torch.fft.fft2(grad, norm='ortho')

        # Gaussian low-pass mask
        mask = self._get_mask(H, W, grad.device)

        # Filter: keep low frequencies
        freq_filtered = freq * mask

        # Back to spatial domain
        grad_filtered = torch.fft.ifft2(freq_filtered, norm='ortho').real

        # Blend original and filtered
        return (1.0 - self.gff_strength) * grad + self.gff_strength * grad_filtered

    def _get_mask(self, H, W, device):
        """
        Get or create cached Gaussian low-pass mask for given spatial size.

        The mask is defined in FFT-shifted coordinates where frequency (0,0)
        is at the corner. torch.fft.fft2 places DC at index 0, so we compute
        the distance of each frequency bin from DC accordingly.

        Returns: (1, 1, H, W) mask tensor
        """
        key = (H, W)
        if key in self._gff_mask_cache and self._gff_mask_cache[key].device == device:
            return self._gff_mask_cache[key]

        # Frequency bin distances from DC (index 0)
        freq_y = torch.arange(H, dtype=torch.float32, device=device)
        freq_x = torch.arange(W, dtype=torch.float32, device=device)
        freq_y = torch.min(freq_y, H - freq_y)  # wrap-around distance
        freq_x = torch.min(freq_x, W - freq_x)

        fy, fx = torch.meshgrid(freq_y, freq_x, indexing='ij')
        dist = (fy ** 2 + fx ** 2).sqrt()

        # Gaussian envelope
        max_dist = ((H / 2) ** 2 + (W / 2) ** 2) ** 0.5
        sigma = self.gff_keep_ratio * max_dist
        mask = torch.exp(-dist ** 2 / (2 * sigma ** 2 + 1e-8))

        # (1, 1, H, W) for broadcasting over (B, C, H, W)
        mask = mask.unsqueeze(0).unsqueeze(0)

        self._gff_mask_cache[key] = mask
        return mask