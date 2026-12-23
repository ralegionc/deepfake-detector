## In-distribution (random split, test n=2240)

| backend | AUROC | accuracy | ECE uncal | ECE cal | Brier | calibrator | cov@0.90 | real | fake | set size | abstain |
|---|---|---|---|---|---|---|---|---|---|---|---|
| forensic | 0.958 | 0.904 | 0.038 | 0.018 | 0.070 | AutoCalibrator(choice='isotonic', held-out ECE: identity=0.0326  isotonic=0.0293  platt=0.0344  temperature=0.0377) | 0.926 | 0.934 | 0.918 | 1.039 | 0.039 |
| clip | 0.987 | 0.944 | 0.039 | 0.014 | 0.041 | AutoCalibrator(choice='temperature', held-out ECE: identity=0.0339  isotonic=0.0160  platt=0.0164  temperature=0.0146) | 0.900 | 0.901 | 0.898 | 0.927 | 0.000 |

## Leave-one-generator-out (pooled + per fold)

| backend | pooled AUROC | mean AUROC | pooled ECE uncal | pooled ECE cal | mean cov@0.90 | min cov@0.90 | mean set size |
|---|---|---|---|---|---|---|---|
| forensic | 0.926 | 0.925 | 0.080 | 0.012 | 0.902 | 0.869 | 1.103 |
| clip | 0.957 | 0.964 | 0.121 | 0.029 | 0.900 | 0.751 | 1.016 |

| held-out generator | forensic AUROC | forensic ECE | forensic cov@0.90 | forensic set size | clip AUROC | clip ECE | clip cov@0.90 | clip set size | size-only AUROC |
|---|---|---|---|---|---|---|---|---|---|
| ADM | 0.956 | 0.042 | 0.951 | 1.122 | 0.937 | 0.054 | 0.858 | 1.014 | 1.000 |
| BigGAN | 0.904 | 0.049 | 0.877 | 1.156 | 1.000 | 0.113 | 0.974 | 1.059 | 1.000 |
| Midjourney | 0.918 | 0.034 | 0.896 | 1.098 | 0.969 | 0.037 | 0.909 | 0.995 | 1.000 |
| VQDM | 0.924 | 0.039 | 0.914 | 1.109 | 0.986 | 0.091 | 0.960 | 1.036 | 1.000 |
| glide | 0.937 | 0.043 | 0.899 | 1.041 | 0.995 | 0.053 | 0.956 | 1.036 | 1.000 |
| stable_diffusion_v_1_5 | 0.917 | 0.023 | 0.912 | 1.150 | 0.923 | 0.087 | 0.891 | 1.123 | 1.000 |
| wukong | 0.916 | 0.014 | 0.869 | 1.043 | 0.938 | 0.075 | 0.751 | 0.851 | 1.000 |

## Robustness (model fitted on clean images; alpha=0.10)

| backend | condition | AUROC | ECE | cov (clean cal) | real | fake | set size | cov (recal) | set size (recal) | ECE (recal) |
|---|---|---|---|---|---|---|---|---|---|---|
| forensic | clean | 0.958 | 0.018 | 0.926 | 0.934 | 0.918 | 1.039 | - | - | - |
| forensic | jpeg_q90 | 0.929 | 0.104 | 0.876 | 0.814 | 0.944 | 1.049 | 0.898 | 1.085 | 0.033 |
| forensic | jpeg_q75 | 0.937 | 0.130 | 0.864 | 0.775 | 0.961 | 1.045 | 0.896 | 1.054 | 0.025 |
| forensic | jpeg_q50 | 0.952 | 0.164 | 0.846 | 0.727 | 0.977 | 1.037 | 0.899 | 1.017 | 0.014 |
| forensic | downscale_0.5 | 0.785 | 0.145 | 0.726 | 0.884 | 0.555 | 1.075 | 0.900 | 1.450 | 0.031 |
| forensic | screenshot | 0.796 | 0.239 | 0.713 | 0.542 | 0.899 | 1.084 | 0.918 | 1.501 | 0.030 |
| clip | clean | 0.987 | 0.014 | 0.900 | 0.901 | 0.898 | 0.927 | - | - | - |
| clip | jpeg_q90 | 0.970 | 0.112 | 0.791 | 0.655 | 0.939 | 0.862 | 0.908 | 1.000 | 0.029 |
| clip | jpeg_q75 | 0.976 | 0.035 | 0.862 | 0.818 | 0.910 | 0.909 | 0.892 | 0.945 | 0.016 |
| clip | jpeg_q50 | 0.972 | 0.024 | 0.853 | 0.854 | 0.852 | 0.903 | 0.914 | 0.999 | 0.027 |
| clip | downscale_0.5 | 0.942 | 0.036 | 0.808 | 0.816 | 0.799 | 0.882 | 0.882 | 1.009 | 0.019 |
| clip | screenshot | 0.902 | 0.111 | 0.714 | 0.616 | 0.820 | 0.846 | 0.888 | 1.162 | 0.036 |

Size-only baseline (width, height): random-split AUROC 1.000, leave-one-generator-out mean AUROC 1.000

## Resolution control (normalized_256: all images resized to 256 short side, centre-cropped 256x256, JPEG q95)

| backend | iid AUROC | iid ECE cal | iid cov@0.90 | iid set size | LOGO pooled AUROC | LOGO mean AUROC | LOGO pooled ECE cal | LOGO mean cov@0.90 | LOGO min cov@0.90 |
|---|---|---|---|---|---|---|---|---|---|
| forensic | 0.828 | 0.029 | 0.906 | 1.388 | 0.673 | 0.718 | 0.112 | 0.960 | 0.946 |
| clip | 0.960 | 0.025 | 0.901 | 1.000 | 0.868 | 0.877 | 0.031 | 0.895 | 0.784 |

| held-out generator | forensic AUROC | forensic cov@0.90 | clip AUROC | clip cov@0.90 |
|---|---|---|---|---|
| ADM | 0.625 | 0.951 | 0.745 | 0.784 |
| BigGAN | 0.995 | 0.953 | 0.988 | 0.958 |
| Midjourney | 0.657 | 0.963 | 0.933 | 0.951 |
| VQDM | 0.752 | 0.989 | 0.857 | 0.845 |
| glide | 0.914 | 0.946 | 0.973 | 0.963 |
| stable_diffusion_v_1_5 | 0.506 | 0.961 | 0.789 | 0.892 |
| wukong | 0.577 | 0.955 | 0.852 | 0.871 |
