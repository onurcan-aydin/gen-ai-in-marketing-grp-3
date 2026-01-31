# Image Quality vs Engagement: Mapping Insights

## What This Analysis Does

This analysis links image quality attributes to social media engagement metrics 
to identify which visual characteristics are associated with higher likes, comments, 
shares, and reposts. By examining correlations between technical image properties 
and engagement outcomes, we can understand which aspects of image quality matter 
most for audience interaction.

## Data Used

- **Number of images analyzed**: 30
- **Engagement outcomes analyzed**: eng_like_rate, eng_comment_rate, eng_total_rate
- **Engagement normalization**: All engagement metrics are normalized by follower count 
  (e.g., `eng_like_rate = likes / followers`) to account for account size differences

## How to Interpret Correlation Signs

**Positive correlation** means that higher values of the image metric tend to 
associate with higher engagement. For example, a positive correlation between 
`nima_mean_score` and `eng_like_rate` suggests that more aesthetically appealing 
images tend to receive more likes per follower.


**Negative correlation** means that higher values of the image metric tend to 
associate with lower engagement. Note that some quality metrics (like BRISQUE and PIQE) 
use lower scores to indicate better quality, so a negative correlation with these 
metrics actually means better quality is associated with higher engagement.


## Headline Findings

### Like Rate

**Top positive relationships:**

1. **piqe_score** (Technical distortions): r = 0.370 (not significant after correction)
2. **nima_prob_rating_4** (Aesthetic appeal): r = 0.356 (not significant after correction)
3. **nima_prob_rating_7** (Aesthetic appeal): r = 0.320 (not significant after correction)
4. **nima_skewness** (Aesthetic appeal): r = 0.247 (not significant after correction)
5. **image_no_tag** (Other): r = 0.227 (not significant after correction)

**Top negative relationships:**

1. **opencv_saturation_std** (Sharpness / Color / Texture): r = -0.713 (not significant after correction)
2. **opencv_contrast_rms** (Sharpness / Color / Texture): r = -0.618 (not significant after correction)
3. **opencv_brightness_std_luma** (Sharpness / Color / Texture): r = -0.618 (not significant after correction)
4. **opencv_brightness_mean_luma** (Sharpness / Color / Texture): r = -0.581 (not significant after correction)
5. **opencv_contrast_michelson** (Sharpness / Color / Texture): r = -0.484 (not significant after correction)


### Comment Rate

**Top positive relationships:**

1. **image_no_tag** (Other): r = 0.390 (not significant after correction)
2. **nima_prob_rating_9** (Aesthetic appeal): r = 0.352 (not significant after correction)
3. **opencv_texture_glcm_energy** (Sharpness / Color / Texture): r = 0.320 (not significant after correction)
4. **nima_prob_rating_7** (Aesthetic appeal): r = 0.313 (not significant after correction)
5. **piqe_score** (Technical distortions): r = 0.301 (not significant after correction)

**Top negative relationships:**

1. **opencv_contrast_michelson** (Sharpness / Color / Texture): r = -0.543 (not significant after correction)
2. **opencv_brightness_mean_luma** (Sharpness / Color / Texture): r = -0.478 (not significant after correction)
3. **piqe_distorted_block_ratio** (Technical distortions): r = -0.433 (not significant after correction)
4. **piqe_activity_blocks** (Technical distortions): r = -0.396 (not significant after correction)
5. **piqe_distorted_blocks** (Technical distortions): r = -0.378 (not significant after correction)


### Total Rate

**Top positive relationships:**

1. **piqe_avg_noise_distorted** (Technical distortions): r = 0.448 (not significant after correction)
2. **image_no_tag** (Other): r = 0.412 (not significant after correction)
3. **nima_prob_rating_7** (Aesthetic appeal): r = 0.305 (not significant after correction)
4. **piqe_avg_activity_distorted** (Technical distortions): r = 0.287 (not significant after correction)
5. **opencv_blur_fft_highfreq_ratio** (Sharpness / Color / Texture): r = 0.277 (not significant after correction)

**Top negative relationships:**

1. **opencv_brightness_mean_luma** (Sharpness / Color / Texture): r = -0.418 (not significant after correction)
2. **piqe_distorted_block_ratio** (Technical distortions): r = -0.258 (not significant after correction)
3. **piqe_distorted_blocks** (Technical distortions): r = -0.251 (not significant after correction)
4. **piqe_total_blocks** (Technical distortions): r = -0.251 (not significant after correction)
5. **piqe_activity_blocks** (Technical distortions): r = -0.250 (not significant after correction)


## Group-Level Patterns

The following summarizes patterns by metric group. Note that metrics within 
each group can show different relationships—some strong, some weak, some none.


### Aesthetic appeal

- **Metrics tested**: 21
- **Significant relationships** (FDR q < 0.05): 0 (0.0%)

**Strongest metric per outcome:**

- Like Rate: **nima_prob_rating_8** (r = -0.438)
- Comment Rate: **nima_prob_rating_9** (r = 0.352)
- Total Rate: **nima_prob_rating_7** (r = 0.305)

### Other

- **Metrics tested**: 1
- **Significant relationships** (FDR q < 0.05): 0 (0.0%)

**Strongest metric per outcome:**

- Like Rate: **image_no_tag** (r = 0.227)
- Comment Rate: **image_no_tag** (r = 0.390)
- Total Rate: **image_no_tag** (r = 0.412)

### Sharpness / Color / Texture

- **Metrics tested**: 20
- **Significant relationships** (FDR q < 0.05): 0 (0.0%)

**Strongest metric per outcome:**

- Like Rate: **opencv_saturation_std** (r = -0.713)
- Comment Rate: **opencv_contrast_michelson** (r = -0.543)
- Total Rate: **opencv_brightness_mean_luma** (r = -0.418)

### Technical distortions

- **Metrics tested**: 9
- **Significant relationships** (FDR q < 0.05): 0 (0.0%)

**Strongest metric per outcome:**

- Like Rate: **piqe_score** (r = 0.370)
- Comment Rate: **piqe_distorted_block_ratio** (r = -0.433)
- Total Rate: **piqe_avg_noise_distorted** (r = 0.448)

## Strong vs Weak vs None: Why This Matters

Not all image quality attributes show the same strength of relationship with engagement. 
Some attributes are **strongly related** (|r| ≥ 0.40), meaning they show a clear, 
consistent association with engagement. Others are **moderately related** (0.25 ≤ |r| < 0.40) 
or **weakly related** (0.10 ≤ |r| < 0.25), indicating a smaller but potentially meaningful 
association. Some attributes show **no systematic relationship** (|r| < 0.10).


This variation is meaningful because:

- **Image quality is multi-dimensional**: Different aspects (aesthetics, sharpness, color) 
  may matter differently for engagement

- **Engagement types differ**: What drives likes may differ from what drives comments or shares

- **Context matters**: Some attributes may be important in certain contexts but not others


## Important Limitations

**Correlation does not imply causation.** These results show associations, not causal effects. 
Many factors influence engagement beyond image quality, including posting time, hashtags, 
account characteristics, and content type.


**Sample size limitations.** With a smaller sample size, statistical power is limited, 
and some relationships may not be detected even if they exist.


**Exploratory nature.** These results are best interpreted as exploratory mapping of 
potential relationships. Replication with larger samples and different contexts would 
strengthen confidence in the findings.


## Output Files

This analysis produces several output files in the `outputs/` directory:


- **`merged_metrics_with_engagement.csv`**: Full merged dataset combining image metrics 
  and engagement data

- **`correlation_results_long.csv`**: Complete correlation results for all metric-outcome pairs

- **`mapping_results_for_slides.csv`**: Simplified, ranked results formatted for presentations

- **`top_metric_relationships.csv`**: Top relationships per outcome (FDR < 0.05)

- **`group_summary.csv`**: Summary statistics by metric group

- **`spearman_correlation_matrix.csv`**: Correlation matrix (metrics × outcomes)

- **`regression_results.csv`**: Regression analysis results (if available)

