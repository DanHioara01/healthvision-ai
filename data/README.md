# data/ — Food-101 dataset and test photos

| Path | Content |
| --- | --- |
| `food-101/` | Raw Food-101 dataset (101 classes x 1000 images, 5 GB). Created by `python -m ml.data`; not committed. |
| `splits/train.csv`, `val.csv`, `test.csv` | Split lists (`relative_path,label`). `train`/`val` come from the official train list (90% / 10%, stratified, seed 42); `test` is the official test list (250 images per class). Created by `ml.data.make_splits()`. |
| `own_photos/` | 30 labelled real photos used for the Sarcina 10 test (15 classes x 2 photos, `labels.csv`). |
| `fetch_test_photos.py` | Downloads the 30 test photos from the public Food-101 validation split (`ethz/food101`). |

## Prepare the dataset (Colab / local with TensorFlow)

```bash
python -m ml.data              # download Food-101 (~5 GB), extract, write splits
python -c "from ml.data import dataset_stats; print(dataset_stats())"   # class distribution
```

`ml/data.py` can also be used as a script:

```bash
python -m ml.data --download --splits
```
