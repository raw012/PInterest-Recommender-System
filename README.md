# Scene-based Complementary Product Recommendation on Pinterest

Given a real-world scene (e.g., a street-style or outfit photo), we want to recommend fashion products that are **visually compatible** with it. This project studies the "Complete the Look" task on the Pinterest Fashion Compatibility dataset. We start from classic implicit-feedback recommenders and move to visually aware models.

**In short:** we hide one item in an outfit photo and ask the model to pick the real item out of 100 candidates from the same category. Every test photo is new, and 41% of the correct items never appear in training, so models have to rely on the images rather than on past interactions. We compare two methods built on frozen CLIP image features:

- **Method A: Hybrid VBPR** (Visual Bayesian Personalized Ranking). A learned model that combines image features with item IDs and uses ID dropout. It is our best model, with AUC 0.809 and Hit@10 0.474.
- **Method B: Visual kNN.** A training-free model that finds similar past photos and recommends items that look like the ones worn in them. It reaches AUC 0.685 and Hit@10 0.332.

Both methods beat the ID-only baselines (BPR-MF and Popularity, Hit@10 about 0.31), which cannot recommend items they have never seen. Full details are in [`workbook.ipynb`](workbook.ipynb) / [`workbook.html`](workbook.html).

## Team

| Member | Part |
|---|---|
| Gary Wang ([@garywang000](https://github.com/garywang000)) | Method B: Visual kNN (Section 6) |
| Ray Wang ([@raw012](https://github.com/raw012)) | Method A: Hybrid VBPR (Section 5) |

Sections 1-4 (task, data, baselines, image features) and 7-9 (comparison, conclusion, related work) were done together.

## Dataset

**Pinterest Fashion Compatibility (STL-Dataset)**, from Kang et al., CVPR 2019.

| Statistic | Value |
|---|---|
| Scenes | 29,438 |
| Products | 38,111 |
| Scene–product pairs | 72,198 |
| Product categories | 10 |

(Fashion subset, as used here.)

Each record links a scene image to a product that appears in it, together with the product's bounding box in the scene:

```json
{"product": "0027e30879ce3d87f82f699f148bff7e",
 "scene":   "cdab9160072dd1800038227960ff6467",
 "bbox":    [0.434097, 0.859363, 0.560254, 1.0]}
```

Bounding boxes are normalized `(left, top, right, bottom)`, with `(0, 0)` at the top-left corner.

### Getting the data

- Dataset page: https://cseweb.ucsd.edu/~jmcauley/datasets.html#pinterest
- Official repository: https://github.com/kang205/STL-Dataset
- Direct downloads (we use the fashion subset):
  - [`fashion.json`](https://raw.githubusercontent.com/kang205/STL-Dataset/master/fashion.json): scene–product pairs (~10 MB)
  - [`fashion-cat.json`](https://raw.githubusercontent.com/kang205/STL-Dataset/master/fashion-cat.json): product categories (~3 MB)

```bash
mkdir -p data
curl -L -o data/fashion.json     https://raw.githubusercontent.com/kang205/STL-Dataset/master/fashion.json
curl -L -o data/fashion-cat.json https://raw.githubusercontent.com/kang205/STL-Dataset/master/fashion-cat.json
```

Images are not included in the dataset. Each `scene` and `product` ID is a Pinterest image signature, and the image URL is built from it:

```python
def convert_to_url(signature):
    prefix = 'http://i.pinimg.com/400x/%s/%s/%s/%s.jpg'
    return prefix % (signature[0:2], signature[2:4], signature[4:6], signature)
```

### Notes

- Interactions are very sparse (about 2 products per scene), and most evaluation scenes are unseen during training. ID-only collaborative filtering therefore faces a cold-start problem, which motivates using visual content.

## Problem Formulation

- **Task:** for a query scene *s*, rank candidate products *p* so that products compatible with *s* come first.
- **Input:** scene and product (IDs, image features, product category).
- **Output:** a compatibility score *f(s, p)*.
- **Learning objective:** pairwise ranking with Bayesian Personalized Ranking (BPR), using observed (scene, product) pairs as positives and sampled products as negatives.

## Evaluation Protocol

- Split train / validation / test **by scene**.
- For each held-out positive pair, sample 99 negative products, from the same category where possible.
- Metrics: **AUC**, **Hit@10**, **NDCG@10**.

## Models

Both methods use the same frozen image features (CLIP ResNet-101 and CLIP ViT-B/32, 512-d), the same split and the same negatives.

| Model | Type | Scoring |
|---|---|---|
| Random, Popularity | Baselines | Random score / training popularity |
| BPR-MF | Collaborative filtering | β_p + γ_s·γ_p; new scenes have no γ_s, so only the item bias remains |
| **A: Hybrid VBPR** | Model-based | β_p + ⟨A·φ(s) + e_c, γ_p + B·φ(p)⟩ + w·φ(p); product ID factors + visual factors, ID dropout 0.5 |
| **B: Visual kNN** | Memory-based | Σ over the K most similar training scenes of cos(φ(s), φ(s_n)) · cos(φ(p), φ(p_n)); no training, K tuned on validation |

## Results (test set, 1 true product vs 99 same-category negatives)

| Model | AUC | Hit@10 | NDCG@10 |
|---|---|---|---|
| Random | 0.500 | 0.107 | 0.048 |
| Popularity | 0.496 | 0.311 | 0.205 |
| BPR-MF | 0.705 | 0.309 | 0.200 |
| Visual BPR (CNN) | 0.739 | 0.347 | 0.182 |
| Visual BPR (ViT) | 0.779 | 0.424 | 0.233 |
| **A: Hybrid VBPR (ViT)** | **0.809** | **0.474** | **0.285** |
| B: Visual kNN (CNN, K=10) | 0.630 | 0.250 | 0.140 |
| B: Visual kNN (ViT, K=10) | 0.685 | 0.332 | 0.202 |

Beyond accuracy: ID-only models score 0 Hit@10 on products never seen in training and recommend items about 4× more popular than the average candidate. Image features fix cold start and cover more of the catalogue; Hybrid VBPR is best on seen products (Hit@10 0.611) while Visual BPR is best on unseen ones (0.335).

## Repository Structure

```
workbook.ipynb     # main notebook: EDA, split, models, evaluation (export -> workbook.html)
slides.pptx        # presentation slides
prepare_data.py    # one-off: download images + extract CLIP features (RN101 and ViT-B/32)
requirements.txt
data/
  fashion.json, fashion-cat.json   # STL-Dataset (fashion subset)
  feat_{cnn,vit}_*.npy, feat_index.json   # cached CLIP features (float16)
  images/                          # downloaded images (not tracked, ~1 GB)
```

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python prepare_data.py --tag cnn --arch RN101 --weights openai               # optional: features are already in data/
.venv/bin/python prepare_data.py --tag vit --arch ViT-B-32 --weights laion2b_s34b_b79k
.venv/bin/jupyter nbconvert --to notebook --execute --inplace workbook.ipynb
.venv/bin/jupyter nbconvert --to html workbook.ipynb
```

## References

- W.-C. Kang, E. Kim, J. Leskovec, C. Rosenberg, J. McAuley. *Complete the Look: Scene-based Complementary Product Recommendation.* CVPR 2019.
- R. He, J. McAuley. *VBPR: Visual Bayesian Personalized Ranking from Implicit Feedback.* AAAI 2016.
- S. Rendle et al. *BPR: Bayesian Personalized Ranking from Implicit Feedback.* UAI 2009.
