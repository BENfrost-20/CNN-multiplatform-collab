# How to Exclude Problematic Samples

If you find samples that are wrongly preprocessed, you can exclude them from the pipeline using the `exclude_samples.json` file.

## Quick Start

1. Open `exclude_samples.json`
2. Add the filenames of problematic samples to the `excluded_samples` array
3. Re-run preprocessing

## Example

```json
{
  "excluded_samples": [
    "sample_001.jpg",
    "sample_042.jpg",
    "image_123.png",
    "bad_preprocessing_456.jpg"
  ],
  "_comment": "Add image filenames here that should be excluded from preprocessing"
}
```

## Usage in Code

```python
from my_lib.data_module import preprocess_images

stats = preprocess_images(
    input_dir="data/train_data",
    output_dir="data/train_data_clean",
    labels_csv="data/train_labels.csv",
    exclude_list_json="exclude_samples.json",  # ← Your exclude list
    ...
)
```

## What Gets Excluded?

The preprocessing pipeline combines exclusions from:

1. **Classification JSON** (shreks/blobs) - Automatically detected problematic images
2. **Exclude List JSON** (manual) - Samples you manually flag

All excluded samples will:
- Not be processed
- Not appear in the output directory
- Not appear in `train_labels_clean.csv`

## Finding Problematic Samples

After preprocessing, inspect the output images in `data/train_data_clean/`. If you find any with issues:

1. Note the filename (e.g., `sample_042.jpg`)
2. Add it to `exclude_samples.json`
3. Delete the output directory: `rm -rf data/train_data_clean/`
4. Re-run preprocessing

The pipeline will skip that sample on the next run.

## Tips

- **Use exact filenames** - Must match what's in `train_labels.csv`
- **Include extensions** - e.g., `.jpg`, `.png`, `.jpeg`
- **Check for typos** - The filename must match exactly
- **Reprocess from scratch** - Delete output directory before re-running

## Checking What Was Excluded

The preprocessing will print:
```
Excluding 15 images from classification (shreks/blobs)
Excluding 3 manually flagged samples from exclude_samples.json
Total samples to exclude: 18
```

You can also check the final count:
```
=== Preprocessing Complete ===
Total files: 1000
Processed: 982
Excluded: 18
Failed: 0
```
