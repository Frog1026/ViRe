import warnings
from typing import Optional, Union, Literal

import numpy as np
import open_clip
import scipy as sp
import scipy.spatial.distance
import torch
import torch.nn.functional as F
import torchvision
import torchvision.models as models
import torchvision.transforms as T
from skimage.color import rgb2gray
from skimage.metrics import structural_similarity as ssim
from torchvision import transforms
from torchvision.models import AlexNet_Weights, Inception_V3_Weights
from torchvision.models import efficientnet_b1, EfficientNet_B1_Weights
from torchvision.models.feature_extraction import create_feature_extractor


@torch.inference_mode()
def calculate_pixcorr(original_batch: torch.Tensor,
                      recon_batch: torch.Tensor,
                      eps: float = 1e-8,
                      reduction: str = 'mean') -> torch.Tensor:
    """
    Calculate pixel-wise correlation coefficient (PixCorr) between two batches of images.

    This function computes the Pearson correlation coefficient at pixel level between
    original and reconstructed images, with support for batch processing and multiple
    reduction strategies.

    Args:
        original_batch (torch.Tensor): Batch of original images with shape (B, C, H, W)
        recon_batch (torch.Tensor): Batch of reconstructed images with shape (B, C, H, W)
        eps (float, optional): Small value for numerical stability to prevent division by zero.
                              Defaults to 1e-8.
        reduction (str, optional): Reduction method applied to the output.
                                  Options: 'mean', 'sum', 'none'. Defaults to 'mean'.

    Returns:
        torch.Tensor: Pixel correlation values. Shape depends on reduction:
                     - 'mean': scalar tensor
                     - 'sum': scalar tensor
                     - 'none': tensor of shape (B,)

    Raises:
        ValueError: If input batch shapes don't match or invalid reduction method is provided.

    Example:
        >>> original = torch.randn(4, 3, 256, 256)
        >>> reconstructed = torch.randn(4, 3, 256, 256)
        >>> pixcorr = calculate_pixcorr(original, reconstructed)
        >>> print(f'Pixel correlation: {pixcorr.item():.4f}')
    """
    preprocess = transforms.Compose([
        transforms.Resize(425, interpolation=transforms.InterpolationMode.BILINEAR),
    ])
    original_batch = preprocess(original_batch)
    recon_batch = preprocess(recon_batch)

    # Validate input shapes
    if original_batch.shape != recon_batch.shape:
        raise ValueError(
            f"Input batch shapes must match. Got {original_batch.shape} vs {recon_batch.shape}"
        )

    batch_size, channels, height, width = original_batch.shape

    # Flatten images to (B, C, H*W)
    original_flat = original_batch.view(batch_size, channels, -1)  # (B, C, H*W)
    recon_flat = recon_batch.view(batch_size, channels, -1)  # (B, C, H*W)

    # Compute means along spatial dimension (B, C, 1)
    mean_original = original_flat.mean(dim=2, keepdim=True)
    mean_recon = recon_flat.mean(dim=2, keepdim=True)

    # Center the data
    centered_original = original_flat - mean_original
    centered_recon = recon_flat - mean_recon

    # Compute covariance and variances (B, C)
    covariance = (centered_original * centered_recon).sum(dim=2)
    variance_original = (centered_original ** 2).sum(dim=2)
    variance_recon = (centered_recon ** 2).sum(dim=2)

    # Calculate per-channel Pearson correlation coefficient (B, C)
    correlation_per_channel = covariance / (
            torch.sqrt(variance_original * variance_recon) + eps
    )

    # Average across channels (B,)
    correlation_per_image = correlation_per_channel.mean(dim=1)

    # Apply reduction
    if reduction == 'mean':
        return correlation_per_image.mean()
    elif reduction == 'sum':
        return correlation_per_image.sum()
    elif reduction == 'none':
        return correlation_per_image
    else:
        raise ValueError(
            f"Unsupported reduction method: '{reduction}'. "
            f"Expected one of: 'mean', 'sum', 'none'"
        )

@torch.inference_mode()
def calculate_ssim(
        original_batch: torch.Tensor,
        recon_batch: torch.Tensor,
        data_range: float = 1.0,
        resize_size: int = 425,
        reduction: Literal['mean', 'sum', 'none'] = 'mean',
        use_tqdm: bool = False,
        channel_axis: Optional[int] = -1
) -> Union[torch.Tensor, float]:
    """
    Calculate Structural Similarity Index (SSIM) between original and reconstructed image batches.

    Computes the SSIM metric for image quality assessment, which measures the perceived quality
    by comparing structural information between original and reconstructed images. Supports
    batch processing and multiple reduction strategies.

    Args:
        original_batch (torch.Tensor): Batch of original images with shape (B, C, H, W).
                                       Expected value range [0, 1] or [0, data_range].
        recon_batch (torch.Tensor): Batch of reconstructed images with shape (B, C, H, W).
                                    Same value range as original_batch.
        data_range (float, optional): The data range of the input images (max - min value).
                                      For float images in [0,1], use 1.0. For uint8 in [0,255], use 255.0.
                                      Defaults to 1.0.
        resize_size (int, optional): Target size for resizing images. Defaults to 425.
        reduction (str, optional): Reduction method for batch scores. Options: 'mean', 'sum', 'none'.
                                   Defaults to 'mean'.
        use_tqdm (bool, optional): Whether to display progress bar for batch processing.
                                   Defaults to False.
        channel_axis (int, optional): Axis containing channel information. Set to None for grayscale.
                                      Defaults to -1 for RGB images.

    Returns:
        Union[torch.Tensor, float]: SSIM scores. Shape depends on reduction:
                                   - 'mean': scalar tensor
                                   - 'sum': scalar tensor
                                   - 'none': tensor of shape (B,)

    Raises:
        ValueError: If input batch shapes don't match or invalid parameters are provided.
        RuntimeError: If SSIM computation fails.

    Example:
        >>> original = torch.rand(4, 3, 256, 256)  # Batch of 4 RGB images
        >>> reconstructed = torch.rand(4, 3, 256, 256)
        >>> ssim_score = calculate_ssim(original, reconstructed)
        >>> print(f'SSIM: {ssim_score:.4f}')

        >>> # Get per-image SSIM scores
        >>> ssim_scores = calculate_ssim(original, reconstructed, reduction='none')
        >>> print(f'Per-image SSIM: {ssim_scores}')
    """
    if original_batch.dim() != 4:
        raise ValueError(f"Expected 4D input (B, C, H, W), got {original_batch.dim()}D")

    if data_range <= 0:
        raise ValueError(f"data_range must be positive, got {data_range}")

    # Preprocessing pipeline
    preprocess = transforms.Compose([
        transforms.Resize(resize_size, interpolation=transforms.InterpolationMode.BILINEAR),
    ])

    try:
        original_batch = preprocess(original_batch).float()
        recon_batch = preprocess(recon_batch).float()
    except Exception as e:
        raise RuntimeError(f"Image preprocessing failed: {e}")

    # Convert to NumPy and adjust dimensions (B, H, W, C)
    orig_np = original_batch.permute(0, 2, 3, 1).cpu().numpy()
    recon_np = recon_batch.permute(0, 2, 3, 1).cpu().numpy()

    # Convert to grayscale (B, H, W)
    try:
        orig_gray = rgb2gray(orig_np)
        recon_gray = rgb2gray(recon_np)
    except Exception as e:
        raise RuntimeError(f"Grayscale conversion failed: {e}")

    # Initialize progress bar if requested
    iterator = range(orig_gray.shape[0])
    if use_tqdm:
        try:
            from tqdm import tqdm
            iterator = tqdm(iterator, desc="Calculating SSIM")
        except ImportError:
            warnings.warn("tqdm not available, continuing without progress bar")
            use_tqdm = False

    # Calculate SSIM for each image pair
    ssim_scores = []
    for i in iterator:
        try:
            score = ssim(
                orig_gray[i],
                recon_gray[i],
                data_range=data_range,
                gaussian_weights=True,
                sigma=1.5,
                use_sample_covariance=False,
                channel_axis=None  # Grayscale images have no channel dimension
            )
            ssim_scores.append(score)
        except Exception as e:
            warnings.warn(f"SSIM computation failed for image {i}: {e}")
            ssim_scores.append(0.0)  # Fallback value

    # Convert to tensor
    ssim_tensor = torch.tensor(ssim_scores, dtype=torch.float32, device=original_batch.device)

    # Apply reduction
    if reduction == 'mean':
        return ssim_tensor.mean()
    elif reduction == 'sum':
        return ssim_tensor.sum()
    elif reduction == 'none':
        return ssim_tensor
    else:
        raise ValueError(
            f"Unsupported reduction method: '{reduction}'. "
            f"Expected one of: 'mean', 'sum', 'none'"
        )

@torch.inference_mode()
def compute_alexnet_metrics(original_batch: torch.Tensor,
                            recon_batch: torch.Tensor):
    """
    Compute AlexNet-based perceptual metrics for image reconstruction quality.

    This function calculates two metrics based on AlexNet features from layers 4 and 11,
    representing the 2-way percent correct score for each layer.

    Args:
        original_batch (torch.Tensor): Original image batch of shape (B, 3, H, W)
        recon_batch (torch.Tensor): Reconstructed image batch of shape (B, 3, H, W)

    Returns:
        tuple[float, float]: Two metrics from AlexNet layers 4 and 11 respectively
    """
    device = original_batch.device
    batch_size = original_batch.shape[0]

    # Initialize model and preprocessing (executed only once)
    if not hasattr(compute_alexnet_metrics, "model_initialized"):
        # Load AlexNet model with pretrained weights
        alex_weights = AlexNet_Weights.IMAGENET1K_V1
        compute_alexnet_metrics.model = create_feature_extractor(
            models.alexnet(weights=alex_weights),
            return_nodes=['features.4', 'features.11']
        ).to(device).eval().requires_grad_(False)

        # Create preprocessing pipeline for AlexNet
        compute_alexnet_metrics.preprocess = T.Compose([
            T.Resize(256, interpolation=T.InterpolationMode.BILINEAR),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])

        compute_alexnet_metrics.model_initialized = True

    # Apply preprocessing
    orig_preprocessed = compute_alexnet_metrics.preprocess(original_batch)
    recon_preprocessed = compute_alexnet_metrics.preprocess(recon_batch)

    # Extract features
    with torch.no_grad():
        orig_features = compute_alexnet_metrics.model(orig_preprocessed)
        recon_features = compute_alexnet_metrics.model(recon_preprocessed)

    # Calculate metrics for both layers
    results = {}
    for layer_name in ['features.4', 'features.11']:
        # Flatten features for correlation computation
        orig_flat = orig_features[layer_name].flatten(start_dim=1).cpu().numpy()
        recon_flat = recon_features[layer_name].flatten(start_dim=1).cpu().numpy()

        # Compute correlation matrix
        correlation_matrix = np.corrcoef(np.vstack([orig_flat, recon_flat]))

        # Extract submatrix between original and reconstructed features
        correlation_submatrix = correlation_matrix[:batch_size, batch_size:]

        # Get diagonal elements (correct matches)
        congruent_values = np.diag(correlation_submatrix)

        # Calculate success matrix and count
        success_matrix = correlation_submatrix < congruent_values
        success_count = np.sum(success_matrix, axis=0)

        # Compute average accuracy (2-way percent correct)
        results[layer_name] = np.mean(success_count) / (batch_size - 1)

    return results['features.4'], results['features.11']

@torch.inference_mode()
def compute_inceptionv3_metric(original_batch: torch.Tensor,
                               recon_batch: torch.Tensor) -> float:
    """
    Compute InceptionV3-based perceptual metric for image reconstruction quality.

    This function calculates the 2-way percent correct score based on InceptionV3
    features from the average pooling layer.

    Args:
        original_batch (torch.Tensor): Original image batch of shape (B, 3, H, W)
        recon_batch (torch.Tensor): Reconstructed image batch of shape (B, 3, H, W)

    Returns:
        float: InceptionV3 2-way percent correct metric value
    """
    device = original_batch.device
    batch_size = original_batch.shape[0]

    # Initialize model and preprocessing (executed only once)
    if not hasattr(compute_inceptionv3_metric, "model_initialized"):
        # Load InceptionV3 model with pretrained weights
        inception_weights = Inception_V3_Weights.DEFAULT
        compute_inceptionv3_metric.model = create_feature_extractor(
            models.inception_v3(weights=inception_weights),
            return_nodes=['avgpool']
        ).to(device).eval().requires_grad_(False)

        # Create preprocessing pipeline for InceptionV3
        compute_inceptionv3_metric.preprocess = T.Compose([
            T.Resize(342, interpolation=T.InterpolationMode.BILINEAR),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])

        compute_inceptionv3_metric.model_initialized = True

    # Apply preprocessing
    orig_preprocessed = compute_inceptionv3_metric.preprocess(original_batch)
    recon_preprocessed = compute_inceptionv3_metric.preprocess(recon_batch)

    # Extract features
    with torch.no_grad():
        orig_features = compute_inceptionv3_metric.model(orig_preprocessed)
        recon_features = compute_inceptionv3_metric.model(recon_preprocessed)

    # Flatten features for correlation computation
    orig_flat = orig_features['avgpool'].flatten(start_dim=1).cpu().numpy()
    recon_flat = recon_features['avgpool'].flatten(start_dim=1).cpu().numpy()

    # Compute correlation matrix
    correlation_matrix = np.corrcoef(np.vstack([orig_flat, recon_flat]))

    # Extract submatrix between original and reconstructed features
    correlation_submatrix = correlation_matrix[:batch_size, batch_size:]

    # Get diagonal elements (correct matches)
    congruent_values = np.diag(correlation_submatrix)

    # Calculate success matrix and count
    success_matrix = correlation_submatrix < congruent_values
    success_count = np.sum(success_matrix, axis=0)

    # Compute average accuracy (2-way percent correct)
    return np.mean(success_count) / (batch_size - 1)

@torch.inference_mode()
def compute_clip_metric(original_batch: torch.Tensor,
                        recon_batch: torch.Tensor) -> float:
    """
    Compute CLIP-based perceptual metric for image reconstruction quality.

    This function calculates the 2-way percent correct score based on OpenCLIP
    ViT-L/14 model features.

    Args:
        original_batch (torch.Tensor): Original image batch of shape (B, 3, H, W)
        recon_batch (torch.Tensor): Reconstructed image batch of shape (B, 3, H, W)

    Returns:
        float: CLIP 2-way percent correct metric value
    """
    # Apply CLIP-specific preprocessing
    preprocess = T.Compose([
        T.Resize(224, interpolation=T.InterpolationMode.BILINEAR),
        T.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                    std=[0.26862954, 0.26130258, 0.27577711]),
    ])
    original_batch = preprocess(original_batch)
    recon_batch = preprocess(recon_batch)

    device = original_batch.device
    batch_size = original_batch.shape[0]

    # Initialize model and preprocessing (executed only once)
    if not hasattr(compute_clip_metric, "model_initialized"):
        # Load OpenCLIP ViT-L/14 model
        model_name = "ViT-L-14"

        # Load model, preprocessing, and tokenizer
        compute_clip_metric.model, _, compute_clip_metric.preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained='../../vision_backbone/ViT-L-14/open_clip_pytorch_model.bin',
            device=device
        )

        # Set to evaluation mode
        compute_clip_metric.model.eval().requires_grad_(False)

        compute_clip_metric.model_initialized = True

    # Extract image features using CLIP encoder
    with torch.no_grad():
        orig_features = compute_clip_metric.model.encode_image(original_batch)
        recon_features = compute_clip_metric.model.encode_image(recon_batch)

    # Convert features to numpy arrays
    orig_np = orig_features.cpu().numpy()
    recon_np = recon_features.cpu().numpy()

    # Compute correlation matrix
    correlation_matrix = np.corrcoef(np.vstack([orig_np, recon_np]))

    # Extract submatrix between original and reconstructed features
    correlation_submatrix = correlation_matrix[:batch_size, batch_size:]

    # Get diagonal elements (correct matches)
    congruent_values = np.diag(correlation_submatrix)

    # Calculate success matrix and count
    success_matrix = correlation_submatrix < congruent_values
    success_count = np.sum(success_matrix, axis=0)

    # Compute average accuracy (2-way percent correct)
    return np.mean(success_count) / (batch_size - 1)

@torch.inference_mode()
def compute_effnet_metric(original_batch: torch.Tensor,
                          recon_batch: torch.Tensor) -> float:
    """
    Compute EfficientNet-based perceptual metric for image reconstruction quality.

    This function calculates the average correlation distance based on EfficientNet-B1
    features extracted from the avgpool layer.

    Args:
        original_batch (torch.Tensor): Original image batch of shape (B, 3, H, W)
        recon_batch (torch.Tensor): Reconstructed image batch of shape (B, 3, H, W)

    Returns:
        float: Average correlation distance metric value (lower is better)
    """

    # Apply EfficientNet-specific preprocessing
    preprocess = transforms.Compose([
        transforms.Resize(255, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    original_batch = preprocess(original_batch)
    recon_batch = preprocess(recon_batch)

    device = original_batch.device
    batch_size = original_batch.shape[0]

    # Initialize model and preprocessing (executed only once)
    if not hasattr(compute_effnet_metric, "model_initialized"):
        # Load EfficientNet-B1 model with pre-trained weights
        weights = EfficientNet_B1_Weights.DEFAULT

        # Create feature extractor for avgpool layer
        compute_effnet_metric.model = create_feature_extractor(
            efficientnet_b1(weights=weights),
            return_nodes=['avgpool']
        ).to(device)

        # Set to evaluation mode
        compute_effnet_metric.model.eval().requires_grad_(False)

        compute_effnet_metric.model_initialized = True

    # Extract image features using EfficientNet encoder
    with torch.no_grad():
        orig_features = compute_effnet_metric.model(original_batch)['avgpool']
        recon_features = compute_effnet_metric.model(recon_batch)['avgpool']

    # Reshape features and convert to numpy
    orig_np = orig_features.reshape(batch_size, -1).cpu().numpy()
    recon_np = recon_features.reshape(batch_size, -1).cpu().numpy()

    # Compute correlation distance for each pair
    correlation_distances = np.array([
        sp.spatial.distance.correlation(orig_np[i], recon_np[i])
        for i in range(batch_size)
    ])

    # Return average correlation distance
    return correlation_distances.mean()

@torch.inference_mode()
def compute_swav_metric(original_batch: torch.Tensor,
                        recon_batch: torch.Tensor) -> float:
    """
    Compute SWAV-based perceptual metric for image reconstruction quality.

    This function calculates the average correlation distance based on SWAV ResNet50
    features extracted from the avgpool layer.

    Args:
        original_batch (torch.Tensor): Original image batch of shape (B, 3, H, W)
        recon_batch (torch.Tensor): Reconstructed image batch of shape (B, 3, H, W)

    Returns:
        float: Average correlation distance metric value (lower is better)
    """

    # Apply SWAV-specific preprocessing
    preprocess = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    original_batch = preprocess(original_batch)
    recon_batch = preprocess(recon_batch)

    device = original_batch.device
    batch_size = original_batch.shape[0]

    # Initialize model and preprocessing (executed only once)
    if not hasattr(compute_swav_metric, "model_initialized"):
        # Load SWAV ResNet50 model from torch.hub
        swav_model = torch.hub.load('facebookresearch/swav:main', 'resnet50')

        # Create feature extractor for avgpool layer
        compute_swav_metric.model = create_feature_extractor(
            swav_model,
            return_nodes=['avgpool']
        ).to(device)

        # Set to evaluation mode
        compute_swav_metric.model.eval().requires_grad_(False)

        compute_swav_metric.model_initialized = True

    # Extract image features using SWAV encoder
    with torch.no_grad():
        orig_features = compute_swav_metric.model(original_batch)['avgpool']
        recon_features = compute_swav_metric.model(recon_batch)['avgpool']

    # Reshape features and convert to numpy
    orig_np = orig_features.reshape(batch_size, -1).cpu().numpy()
    recon_np = recon_features.reshape(batch_size, -1).cpu().numpy()

    # Compute correlation distance for each pair
    correlation_distances = np.array([
        scipy.spatial.distance.correlation(orig_np[i], recon_np[i])
        for i in range(batch_size)
    ])

    # Return average correlation distance
    return correlation_distances.mean()


import torch
import torch.nn.functional as F
import torchvision
@torch.inference_mode()
def create_interleaved_comparison_grid(original_imgs: torch.Tensor,
                                       reconstructed_imgs: torch.Tensor,
                                       nrow: int = None,
                                       padding: int = 2,
                                       normalize: bool = True) -> torch.Tensor:
    """
    Create a grid comparing original and multiple reconstructed images.

    Args:
        original_imgs (torch.Tensor): [B, C, H, W]
        reconstructed_imgs (torch.Tensor): [B, R, C, H_recon, W_recon]
        nrow (int): Number of images per row. Default = R+1 (original + reconstructions)
        padding (int): Padding between images
        normalize (bool): Normalize image values

    Returns:
        torch.Tensor: Grid tensor containing comparison images
    """
    B, C, H, W = original_imgs.shape
    if reconstructed_imgs.dim() == 4:
        # 如果传入的是 [B, C, H, W]，自动扩展成 [B, 1, C, H, W]
        reconstructed_imgs = reconstructed_imgs.unsqueeze(1)

    if reconstructed_imgs.shape[0] != B:
        raise ValueError(f"Batch size mismatch: original {B}, reconstructed {reconstructed_imgs.shape[0]}")

    R = reconstructed_imgs.shape[1]

    # Resize重建图到原图大小
    recon_resized = []
    for b in range(B):
        recons = reconstructed_imgs[b]  # [R, C, H_recon, W_recon]
        if recons.shape[-2:] != (H, W):
            recons = F.interpolate(recons, size=(H, W), mode='bilinear', align_corners=False)
        recon_resized.append(recons)
    recon_resized = torch.stack(recon_resized)  # [B, R, C, H, W]

    # 拼接成 interleaved: 每个原图 + R 张重建
    interleaved_list = []
    for b in range(B):
        interleaved_list.append(original_imgs[b])
        for r in range(R):
            interleaved_list.append(recon_resized[b, r])

    interleaved_tensor = torch.stack(interleaved_list)  # [B*(R+1), C, H, W]

    # 默认每行显示 (R+1) 张
    if nrow is None:
        nrow = R + 1

    grid = torchvision.utils.make_grid(
        interleaved_tensor,
        nrow=nrow,
        padding=padding,
        normalize=normalize
    )
    return grid

