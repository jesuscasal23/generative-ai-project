# Generating Clothing Images with a Variational Autoencoder: Generative AI Project

Project 5 of the AI Mastery Capstone (Generative AI Applications). A convolutional variational autoencoder (VAE), written in PyTorch, learns the distribution of Fashion-MNIST product photos and generates new 28×28 clothing images from random latent codes. Two versions are compared that differ only in latent size (2 vs 16 dimensions). The outputs are checked with reconstructions, latent-space plots, interpolations, a separate judge classifier and a nearest-neighbour memorisation check.

**Dataset:** Fashion-MNIST (Xiao, Rasul & Vollgraf, 2017), Zalando Research, MIT licence: https://github.com/zalandoresearch/fashion-mnist. 70,000 real greyscale product images (60,000 train, 10,000 test) in 10 classes. The notebook downloads it automatically with `torchvision.datasets.FashionMNIST` into `data/FashionMNIST/raw/`; the compressed raw files are included in `data/FashionMNIST/raw/` (torchvision unpacks them on the first run).

## Files

- `generative_model.ipynb`: the full workflow, from loading the data to training, generating and evaluating
- `module_summary.pdf`: the written analysis and ethics report with citations, in APA 7 student-paper layout
- `module_summary.docx`: Word version of the same report
- `report/`: the report text (`report_content.py`) and the course APA 7 template, and the script that fills the template and exports the PDF with Pages on macOS (`.venv/bin/python report/apa_report.py .`)
- `data/FashionMNIST/raw/`: the original dataset files
- `figures/`: figures saved by the notebook
- `requirements.txt`: exact package versions (`pip freeze`)

## How to run

```bash
python3.15 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/jupyter notebook generative_model.ipynb
```

Then choose **Kernel → Restart Kernel and Run All Cells**. Training uses a GPU if one is available (CUDA or Apple MPS) and the CPU otherwise. A full run takes about 6 to 8 minutes on an Apple-silicon Mac (GPU); on a CPU only it is much slower. Built and tested with Python 3.15, which the pinned package versions need.
