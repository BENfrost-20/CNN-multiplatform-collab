cache = A.Compose(
    [
        # Resize to fixed dimensions (ensures consistent batch sizes)
        A.Resize(height=img_size, width=img_size, interpolation=cv2.INTER_LINEAR),
        # ========== GEOMETRIC TRANSFORMATIONS ==========
        # Random flips (tissue orientation invariance)
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        # Rotations (up to 45 degrees)
        A.Rotate(limit=45, p=0.5),
        # Random scaling/zoom
        A.RandomScale(scale_limit=0.15, p=0.4),
        # Elastic deformations
        A.ElasticTransform(alpha=30, sigma=5, p=0.2),
        # ========== COLOR/INTENSITY TRANSFORMATIONS ==========
        # Random brightness and contrast
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        # Random gamma
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),
        # CLAHE
        A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.3),
        # ========== NOISE AUGMENTATIONS ==========
        # Gaussian noise
        A.GaussNoise(p=0.3),
        # ISO noise
        A.ISONoise(p=0.1),
        # Multiplicative noise
        A.MultiplicativeNoise(multiplier=[0.9, 1.1], p=0.2),
        # ========== COLOR SPACE TRANSFORMATIONS ==========
        # Random hue-saturation
        A.HueSaturationValue(
            hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.2
        ),
        # RGB shift
        A.RGBShift(r_shift_limit=20, g_shift_limit=20, b_shift_limit=20, p=0.15),
        # ========== TISSUE-SPECIFIC AUGMENTATIONS ==========
        # Coarse dropout (simulate tissue holes)
        A.CoarseDropout(p=0.2),
        # Channel dropout
        A.ChannelDropout(channel_drop_range=(1, 1), p=0.1),
        # ========================================
        # CRITICAL: Final Resize to guarantee 384x384 output
        # (RandomScale and Rotate change dimensions, so enforce it here)
        A.Resize(height=img_size, width=img_size, interpolation=cv2.INTER_LINEAR),
        # Normalize and convert to tensor
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ]
)
