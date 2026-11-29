# FDP Day 6 – Hands-on notebooks (ML and DL, foundations to applications)

Run everything on Google Colab (free tier is enough; a GPU helps for notebooks 5, 6, 7 and 10).
Colab already has numpy, scikit-learn, PyTorch, torchvision and transformers. Extra install, only for notebook 9:
    pip install sentence-transformers

| # | Notebook | Datasets | Suggested time |
|---|----------|----------|----------------|
| 0 | Interactive intuition: seven slider demos (learning rate, k-NN, bias-variance, PCA, k-means, decoding, diffusion noise) | synthetic, digits | 15-20 min (warm-up) |
| 1 | sklearn: classification and regression, metrics, leakage, bias-variance | Iris | 60-70 min |
| 2 | sklearn: model comparison, tuning, imbalance, image regression, clustering | MNIST | 55-65 min |
| 3 | PCA and SVD from first principles, eigenfaces | Olivetti faces | 50 min |
| 4 | PyTorch fundamentals: autograd, backprop by hand, training loop | Iris, XOR | 45-55 min |
| 5 | PyTorch: MLP, convolution from scratch, CNN, over-fitting | MNIST | 45-55 min |
| 6 | RNN, LSTM, GRU, text classifier | MNIST rows, synthetic text | 35-40 min |
| 7 | Autoencoder (link to PCA), VAE, diffusion forward process | MNIST | 40-45 min |
| 8 | Attention and a tiny transformer from scratch, decoding, BERT/GPT-2 | synthetic task, pretrained | 45 min |
| 9 | RAG: TF-IDF, embeddings, generation | fictional handbook | 40 min |
| 10 | CIFAR-10 CNN vs transfer learning (take-home) | CIFAR-10 | 30-40 min |
| 11 | GAN: toy 1-D GAN, then DCGAN generating digits, mode-collapse check | MNIST | 40 min (GPU advised) |

Notebooks 2 and 3 fall back to scikit-learn's bundled 8x8 digits if a download fails. Notebooks 8 and 9 skip the Hugging Face cells if there is no internet.
| 12 | Diffusion (DDPM): train a noise predictor U-Net, sample digits from noise | MNIST | 45 min (GPU needed) |
| 13 | Decision trees, bagging, random forests, gradient boosting, XGBoost/LightGBM (**place right after notebook 2**) | breast cancer, diabetes, synthetic | 55-60 min |
