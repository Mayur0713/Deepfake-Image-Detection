# DeepVit-Net | Deepfake Face Detection

A deepfake face detection framework built strictly with **TensorFlow 2, Keras 3, and KerasHub** (no PyTorch). DeepVit-Net systematically evaluates spatial, global attention, and frequency-domain representations across four progressive modeling stages on identical, disjoint dataset partitions.

---

## Architecture & Experiments

The pipeline benchmarks four architectures on the same train/validation/test splits:

1. **Spatial CNN Baseline (`ResNet50`)**: ImageNet-pretrained ResNet50 backbone to capture local texture and artifact features.
2. **Global Attention Baseline (`ViT-B/16`)**: ImageNet-pretrained Vision Transformer (`vit_base_patch16_224_imagenet` — 12 transformer blocks, 12 attention heads, 768 hidden dimension, 16×16 patch size) using its native converter to resize inputs to `224×224`.
3. **Trainable Gated CNN + ViT Fusion**: Loads the best independent ResNet50 and ViT-B/16 checkpoints and combines their representations via a trainable gating mechanism, followed by joint fine-tuning.
4. **Joint Spatial-Frequency System (`+ 2D FFT Spectral CNN`)**: Integrates a learnable 2D Fast Fourier Transform (FFT) spectral CNN branch to capture frequency-domain GAN/diffusion synthesis artifacts alongside the spatial branches, followed by end-to-end fine-tuning.

---

## Dataset & Splits

* **Benchmark**: [140k Real and Fake Faces](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces) (`real = 0`, `fake = 1`), `256×256` RGB images.
* **Data Modes**:
  * `full`: Uses the complete 140K Kaggle dataset across its original `train`, `valid`, and `test` partitions.
  * `subset20k` *(default)*: Stratified sample of `8,000` train / `1,000` validation / `1,000` test images per class (`20,000` total) drawn within the original Kaggle split boundaries.
  * `smoke`: Fast pipeline verification mode (`80` train / `20` validation / `20` test images per class).
* **Integrity & Pipeline**:
  * Generates and hashes (`SHA-256`) a `split_manifest.csv` and `config.json` to enforce reproducibility and prevent overlapping file paths.
  * Streams images directly from disk via `tf.data` without loading the entire dataset into RAM.
  * Applies random horizontal flips to training data only—avoiding JPEG recompression or aggressive color jitter that could erase high-frequency forensic traces.

---

### Prerequisites
* Python 3.10+
* NVIDIA GPU with CUDA support (strongly recommended; mixed precision `mixed_float16` is enabled automatically when a GPU is detected)

### Local (Linux / WSL2)
```bash
pip install "tensorflow>=2.20,<2.22" "tensorflow-text>=2.20.1" "keras>=3.10,<4" "keras-hub>=0.26.0" "kagglehub>=0.3,<1" "scikit-learn>=1.5,<2" "pandas>=2.2,<4" "matplotlib>=3.8,<4" "Pillow>=10,<13"
