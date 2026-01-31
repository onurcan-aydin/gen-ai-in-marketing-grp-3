# Core Insights: Image Quality and Social Media Engagement

## Study Purpose

This study examines how image quality attributes of virtual influencer images relate to social media engagement metrics. 
By measuring multiple dimensions of visual quality objectively and linking them to different types of engagement behaviors, 
we identify which aspects of image quality matter most for audience interaction.


## What Makes This Study Different

- **Multi-dimensional measurement**: Image quality is assessed across multiple objective dimensions—aesthetic appeal, 
technical sharpness, color characteristics, and distortion levels—rather than relying on a single quality score.


- **Behavioral separation**: Engagement is analyzed separately for different behaviors (likes, comments, shares, reposts), 
recognizing that different visual attributes may drive different types of audience interaction.


- **Focus on what matters and what doesn't**: Results distinguish between image attributes that show strong relationships 
with engagement, those that show weak relationships, and those that show no systematic relationship at all.


## Core Insight

### Simple Visual Attributes Align More with Engagement Than Aesthetic Quality Metrics


Contrary to common assumptions, simple visual attributes such as brightness show stronger directional alignment with engagement 
than both aesthetic confidence and average aesthetic quality. While advanced aesthetic and technical image quality metrics 
are designed to capture refined visual properties, these measures exhibit weak or near-zero associations with engagement outcomes 
in this dataset. In contrast, brightness-related attributes display comparatively stronger directional relationships, suggesting 
that immediately perceivable visual cues may be more relevant for engagement in fast-scrolling social media environments.


**Evidence:**


- **opencv_brightness_mean_luma** (Sharpness / Color / Texture): r = -0.42, 
p = 0.047, 
q = 0.867, directional but not robust after correction.


- **nima_max_prob** (Aesthetic appeal): r = -0.06, 
p = 0.790, 
q = 0.961, exploratory / weak evidence.


- **nima_mean_score** (Aesthetic appeal): r = -0.05, 
p = 0.809, 
q = 0.961, exploratory / weak evidence.


## Important Limitations

**Correlation does not imply causation.** These results show associations between image quality attributes and engagement, 
not causal effects. Many factors influence engagement beyond image quality, including posting time, hashtags, 
account characteristics, and content type. The findings are **exploratory** and best interpreted as a mapping of 
potential relationships. With a sample size of N = 30, statistical power is constrained. 
No metrics survive FDR correction (0/51 metrics, 0.0% survive FDR q < 0.05), 
indicating that findings are exploratory and mapping-based rather than statistically robust. 
The results are also **context-specific** 
to virtual influencer images and may not generalize to other types of content or social media platforms.
