# Rerun Checklist: Full Pipeline Execution (From Scratch)

This checklist provides the exact commands to rerun the entire analysis pipeline from scratch with updated data (~30 images from `images/` folder).

## Prerequisites

- All Python dependencies installed (see `requirements.txt`)
- Excel file: `data/engagement_metrics.xlsx` (with `Image No/Tag` column)
- ~30 images in `images/` folder (all .jpg/.jpeg/.png/.webp files will be processed)

## Note on FORCE_RERUN Mode

All metric scripts (run_nima.py, run_brisque.py, run_piqe.py, run_opencv_metrics.py) have `FORCE_RERUN = True` set at the top. This means:
- Existing output CSV files will be deleted before processing
- All images in `images/` folder will be processed (dynamically scanned)
- Results will be regenerated from scratch

## Pipeline Steps

Execute the following commands in order:

### 0. Fix NIMA Coverage (if needed)

If `outputs/metrics/nima_metrics.csv` has fewer rows than images in `images/` folder:

```bash
# 1) Recompute NIMA for ALL images (overwrite)
python run_nima.py
```

**What it does:**
- Deletes existing `outputs/metrics/nima_metrics.csv` if FORCE_RERUN=True
- Scans `images/` folder dynamically for all .jpg/.jpeg/.png/.webp files
- Processes all found images
- Writes error log to `outputs/metrics/nima_errors.log` if any failures
- Prints coverage summary: images found / processed / failed

**Expected output:** `outputs/metrics/nima_metrics.csv` with ~30 rows (one per image)

**Verify:** Check that "Images processed successfully" matches "Images found in folder"

---

### 1. Convert Excel to CSV
```bash
python convert_engagement_excel.py
```
**What it does:**
- Reads `data/engagement_metrics.xlsx`
- Standardizes column names (lowercase, spaces → underscores)
- Creates `image_name` column from `Image No/Tag` (e.g., 1 → "1.jpg")
- Filters to keep only rows matching existing images
- Saves to `data/engagement_metrics.csv`

**Expected output:** CSV file with engagement data matched to 30 images

---

### 2. Generate Image Quality Metrics

Run each metric extraction script (with FORCE_RERUN=True, these will delete existing outputs and recompute):

```bash
python run_nima.py
```
**Output:** `outputs/metrics/nima_metrics.csv`
**Note:** Scans `images/` folder dynamically for all .jpg/.jpeg/.png/.webp files

```bash
python run_brisque.py
```
**Output:** `outputs/metrics/brisque_metrics.csv`

```bash
python run_piqe.py
```
**Output:** `outputs/metrics/piqe_metrics.csv`

```bash
python run_opencv_metrics.py
```
**Output:** `outputs/metrics/opencv_metrics.csv`

**What these do:**
- Delete existing output CSV if FORCE_RERUN=True
- Dynamically scan `images/` folder for all image files
- Process all found images (typically ~30)
- Compute quality metrics using respective tools
- Save individual metric files to `outputs/metrics/`

---

### 3. Merge All Metrics
```bash
python merge_metrics.py
```
**What it does:**
- Reads all `*_metrics.csv` files from `outputs/metrics/`
- **Runs coverage sanity check** - shows coverage table for each tool
- Warns if any tool is missing images (e.g., NIMA < 30 images)
- Standardizes column names and adds tool prefixes
- Merges using outer join on `image_name`
- Creates `outputs/metrics/all_image_metrics.csv`
- Generates `outputs/metrics/README_metrics.md`

**Expected output:** Merged dataset with all ~30 images and all metric columns

**Verify:** Coverage table should show all tools with ~30 images covered (no warnings)

---

### 4. Clean Metrics
```bash
python clean_image_metrics.py
```
**What it does:**
- Removes invalid/non-informative metrics (all null, all zero, constant, near-constant)
- Creates `outputs/metrics/all_image_metrics_clean.csv`
- Generates `outputs/metrics/removed_metrics_log.csv` documenting removals
- **Prints row counts (images) before/after cleaning** - should match

**Expected output:** Cleaned dataset ready for analysis

**Verify:** Row count should remain the same (only columns are removed, not rows)

---

### 5. Analyze Image Quality vs Engagement
```bash
python analyze_image_quality_vs_engagement.py
```
**What it does:**
- Loads cleaned metrics (`outputs/metrics/all_image_metrics_clean.csv`)
- Loads engagement data (`data/engagement_metrics.csv`)
- **Runs merge sanity check** - shows unique images in each dataset
- **Lists missing images** (top 10) if metrics and engagement don't match
- Merges on `image_name`
- Creates engagement outcome variables (rates, log-transformed)
- Performs correlation analysis (Spearman, Pearson with FDR correction)
- Runs regression analysis (if statsmodels available)
- Generates outputs in `outputs/engagement_mapping/`:
  - `merged_metrics_with_engagement.csv`
  - `correlation_results_long.csv`
  - `mapping_results_for_slides.csv`
  - `top_metric_relationships.csv`
  - `group_summary.csv`
  - `spearman_correlation_matrix.csv`
  - `README_mapping_insights.md`
- **Regenerates `outputs/insights/README_core_insights.md`** with correct N value (computed from merged data)

**Expected output:** Complete mapping analysis with updated insights README

**Verify:** 
- Merge sanity check shows matching image counts
- README_core_insights.md shows correct N (≈30, not 15)

---

### 6. Organize Outputs
```bash
python organize_outputs.py
```
**What it does:**
- Reorganizes files into subdirectories:
  - `outputs/metrics/` - Image quality metrics
  - `outputs/engagement_mapping/` - Technical mapping artifacts
  - `outputs/insights/` - Final presentation-ready outputs
  - `outputs/archive/` - Old/temporary files

**Expected output:** Clean, organized directory structure

---

## Final Outputs

After completing all steps, you will have:

### Main Outputs
- **`outputs/metrics/all_image_metrics_clean.csv`**: Cleaned metrics for all 30 images
- **`outputs/engagement_mapping/merged_metrics_with_engagement.csv`**: Full merged dataset
- **`outputs/engagement_mapping/correlation_results_long.csv`**: Complete correlation results
- **`outputs/engagement_mapping/mapping_results_for_slides.csv`**: Slide-friendly results
- **`outputs/insights/README_core_insights.md`**: **Updated core insights** (auto-generated from new results)

### Supporting Files
- `outputs/metrics/removed_metrics_log.csv`: Log of removed metrics
- `outputs/engagement_mapping/README_mapping_insights.md`: Detailed technical insights
- All individual metric files in `outputs/metrics/`

## Success Criteria

After running the pipeline, verify:

1. **NIMA coverage**: 
   - `outputs/metrics/nima_metrics.csv` has ~30 rows (one per image)
   - `run_nima.py` output shows "Images processed successfully" ≈ "Images found in folder"
   - No errors in `outputs/metrics/nima_errors.log` (or file doesn't exist)

2. **Merged metrics coverage**:
   - `outputs/metrics/all_image_metrics.csv` has ~30 rows
   - `merge_metrics.py` coverage table shows all tools with ~30 images (no warnings)
   - All tools (NIMA, BRISQUE, PIQE, OpenCV) have similar coverage

3. **Cleaned metrics**:
   - `outputs/metrics/all_image_metrics_clean.csv` has same number of rows as input
   - Only columns (metrics) were removed, not rows (images)

4. **Analysis outputs**:
   - `outputs/engagement_mapping/merged_metrics_with_engagement.csv` has ~30 rows
   - Merge sanity check shows matching image counts between metrics and engagement
   - No warnings about missing images

5. **Insights README**: 
   - `outputs/insights/README_core_insights.md` shows correct N value (≈30, NOT 15)
   - Updated with new correlation values and evidence anchors
   - All references to sample size reflect actual merged dataset size

## Notes

- The pipeline processes **all images** found in `images/` folder (typically ~30)
- All CSV outputs are regenerated from scratch (FORCE_RERUN=True in metric scripts)
- `README_core_insights.md` is **automatically updated** with new results and correct N value
- Scripts dynamically scan `images/` folder - no hardcoded image lists
- If any step fails, fix the issue and rerun from that step (previous outputs may be reused)
- To disable FORCE_RERUN, set `FORCE_RERUN = False` at the top of each metric script
