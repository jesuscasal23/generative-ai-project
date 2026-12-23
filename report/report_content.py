"""Report text for module_summary (shared by the Word and PDF renderers)."""

C = lambda name: f"<font face='Courier'>{name}</font>"

# ---------- Overview ----------
P("Overview", "h1")
P("This project trains a generative model, which is a model that creates new images instead of labelling existing "
  "ones. It learns from <i>Fashion-MNIST</i>, a public set of 70,000 real product photos of clothing from the online "
  "retailer Zalando (Xiao et al., 2017). The model is a <b>variational autoencoder (VAE)</b>: it learns to compress "
  "each photo into a short list of numbers, called a code, and to rebuild the photo from that code, so a new random "
  "code produces a new image (Kingma &amp; Welling, 2014). The experiment asks one question: does a longer code, with "
  "16 numbers instead of 2, produce better images?")

# ---------- Dataset or Prompt Description ----------
P("Dataset or Prompt Description", "h1")
P("Fashion-MNIST was released by Zalando Research as a harder drop-in replacement for the MNIST handwritten digits "
  "(Xiao et al., 2017). Each item is a real product photo from Zalando's shop, converted to a 28 × 28 greyscale image "
  "and labelled with one of ten categories: T-shirt/top, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag "
  "and ankle boot. The official split has 60,000 training and 10,000 test images, with exactly 6,000 and 1,000 per "
  "class. The data is published under the MIT licence at https://github.com/zalandoresearch/fashion-mnist and I "
  "downloaded it with " + C("torchvision.datasets.FashionMNIST") + "; it is not synthetic, and it was not used in an "
  "earlier capstone project. In the notebook, I kept 6,000 training images aside as a validation set.")
P("The data suits image generation for three reasons. It is large enough to learn a distribution (54,000 training "
  "images), it is small enough to train on a laptop, and it is varied in shape: sandals, sneakers and trousers are thin "
  "shapes on an empty background (about two thirds of their pixels are exactly black), while pullovers, coats and bags fill "
  "most of the frame (Figure 1). The labels were <i>not</i> used to train the VAE; I only used them afterwards to "
  "colour plots and to check which kinds of clothing the model generates. Pixels were scaled to the range 0 to 1, and "
  "no augmentation was applied, because the goal was to model the product photos as they are.")
figure("fig1_dataset_samples.png", 1, "Ten Random Training Images per Class", 4.6)

# ---------- Model Design and Training Approach ----------
P("Model Design and Training Approach", "h1")
P("<b>How a VAE generates.</b> The goal is to create new clothing images. A VAE has two networks for this (Kingma "
  "&amp; Welling, 2014). The <i>encoder</i> turns an image into a short list of numbers, called a code. The "
  "<i>decoder</i> turns a code back into an image. All possible codes together form the <i>latent space</i>, which works "
  "like a map: every point on it is a code, and the decoder can draw an image for every point.")
P("To create a new image, I pick a random point on this map and let the decoder draw it. This works only if almost every "
  "point stands for a believable piece of clothing. Learning to copy photos does not guarantee that. The photos could end "
  "up as scattered points with empty gaps between them, and in a gap the decoder has never learned what to draw. A VAE "
  "therefore adds two rules during training.")
P("<b>Rule 1: Each photo covers a small area.</b> The encoder does not give one exact point. It gives a mean and a "
  "variance, which describe a small area on the map, and the code is drawn at random from that area. The decoder must "
  "rebuild the photo from any point in it. It learns that nearby points should give similar images, and this helps to "
  "fill the gaps.")
P("A network cannot learn through a purely random step. The code is therefore calculated as the mean plus random noise "
  "times the standard deviation. The noise is random, but the mean and the standard deviation can still be learned. This "
  "is called the <i>reparameterisation trick</i>.")
P("<b>Rule 2: All codes stay in one known region.</b> To pick a random point, I must know where on the map to look. The "
  "codes are therefore kept close to a bell curve centred on zero, the standard normal distribution. It is called the "
  "<i>prior</i>. The decoder practises in this region during training, and I pick new points from the same region "
  "afterwards. A new point is then likely to land where the decoder knows what to draw (Kingma &amp; Welling, 2019). "
  "Without this rule, I would be guessing where to look. The bell curve itself says nothing about clothing. It is simply "
  "an agreed place that is easy to draw random points from.")
P("<b>How the two goals are balanced.</b> Training measures two things. The <i>reconstruction error</i> shows how "
  "different the rebuilt image is from the original. The <i>Kullback–Leibler (KL) divergence</i> shows how far the codes "
  "are from the bell curve. With only the first, the model would copy well but generate badly. With only the second, all "
  "photos would get the same code area, and the decoder could draw only an average image. The training loss is the sum of "
  "both and is called the <i>negative evidence lower bound (ELBO)</i>. The balance is not perfect: some gaps remain, as "
  "Figure 6 shows.")
P("<b>Why the model uses convolutions.</b> We recognise clothing by small details: the edge of a sleeve, the gap between "
  "two trouser legs, the sole of a shoe. Each detail is a local pattern, a group of pixels that lie next to each other. "
  "If the model misses these patterns, it cannot draw them in a new image.")
P("A convolution is made to find local patterns. It slides a small filter, here 4 × 4 pixels, across the whole image. "
  "One filter might react to vertical edges, for example. Because the same filter is used everywhere, the model learns an "
  "edge once and can find it anywhere.")
P("The main alternative was a fully connected network, which links every pixel to every output. It does not know which "
  "pixels are neighbours, and it must learn the same edge again for every position. It also needs far more parameters: "
  "about 4.9 million in the first layer, compared with 544 in mine. Convolutions therefore suit images better "
  "(Goodfellow et al., 2016). I did not train a fully connected version, so I cannot say how much worse its images would "
  "be.")
P("<b>The encoder: from image to code.</b> The encoder turns an image of 784 pixels into a very short code. I built it in "
  "PyTorch, and it works in three steps.")
P("First, it finds details and shrinks the image. Two convolutional layers, with 32 and 64 filters, do this. Their filters "
  "move two pixels at a time (stride 2), so each layer halves the width and height: from 28 × 28 to 14 × 14, and then to "
  "7 × 7. Pooling could also shrink the image, but it follows a fixed rule. These layers learn what to keep.")
P("Second, it puts the details together. A sleeve edge alone does not make a shirt. A dense layer with 256 units looks at "
  "all the details at once, so the model can tell a shirt from a boot.")
P("Third, it describes the area on the map where the photo belongs. One output layer gives the mean, which is the centre of "
  "the area. The other gives the variance, which is its size. The variance is stored as a logarithm, because this keeps "
  "it positive.")
P("<b>The decoder: from code to image.</b> The decoder draws the new images, so it affects the result most directly. It "
  "does the encoder's work in reverse, in two steps.")
P("First, it makes a rough plan. Dense layers turn the code into a small 7 × 7 layout with 64 channels. Each channel "
  "holds one kind of information about the image.")
P("Second, it enlarges the plan and draws the details. Two transposed convolutions do this: from 7 × 7 to 14 × 14, and "
  "then to 28 × 28. A normal convolution finds small patterns, while a transposed convolution draws them. This helps "
  "neighbouring pixels to form edges and surfaces.")
P("Hidden layers use ReLU, a simple function that lets the network learn complex shapes. A sigmoid turns the output into "
  "pixel values between 0 and 1. During training it is applied inside the loss, which is numerically more stable. Each "
  "model has about 1.68 million parameters. The design has limits: the results below show that outlines survive, while "
  "prints and thin straps are lost.")
P("<b>Loss and training.</b> The reconstruction term is binary cross-entropy, summed over the 784 pixels. It treats "
  "each pixel as the probability of \"ink\". This is the standard choice for images scaled to 0 to 1 (Kingma &amp; "
  "Welling, 2014). Both models were trained for 20 epochs with Adam (learning rate 0.001, batch size 128). Adam's "
  "per-parameter step sizes work well without tuning (Kingma &amp; Ba, 2015). Both runs used the same random seed, "
  "data split and settings. After every epoch, I logged the loss and its two parts "
  "for the training and the validation images. Figure 2 shows the total loss, and the notebook also plots the two parts.")
P("<b>The experimental comparison.</b> The only change between the runs is the latent size: 2 dimensions for the "
  "baseline and 16 for the experiment. The latent size controls how much information each code can carry. Two "
  "numbers are too few to store prints or textures, but the whole space can be plotted and explored. Sixteen numbers "
  "allow more detail. However, the prior must then cover a larger space, and parts of it may never be visited during "
  "training. This balance between reconstruction quality and a well-covered latent space is central to VAE design "
  "(Kingma &amp; Welling, 2019).")
figure("fig2_loss_curves.png", 2, "Total Loss per Epoch on Training and Validation Images", 5.6,
       note="Loss is in nats per image. Produced in generative_model.ipynb.")
P("Training was stable for both models. The loss dropped steeply in the first two or three epochs and then "
  "flattened. The validation loss tracked the training loss closely. The final gap was only 2.8 (2-D) and 1.6 (16-D) "
  "nats per image, so neither model overfitted. As the reconstruction error fell, the KL term slowly <i>rose</i>: from "
  "5.7 to 6.4 for the 2-D model, and from 10.9 to 13.9 for the 16-D model. This shows the encoder gradually storing "
  "more information in the codes. On the test set, the 16-D model reached a loss of 238.3, against 259.0 for the 2-D "
  "model (Table 1). The gain came entirely from reconstruction. It was paid for with about twice the KL cost.")
table(1, "Test-Set Results for the Two Latent Sizes", [
    ["Measure", "z = 2 (baseline)", "z = 16 (experiment)"],
    ["Test loss (negative ELBO)", "259.0", "238.3"],
    ["Reconstruction error (BCE)", "252.5", "224.9"],
    ["KL divergence", "6.5", "13.4"],
    ["Sharpness of samples (real images: 0.220)", "0.072", "0.101"],
    ["Judge confidence on samples (real images: 0.900)", "0.714", "0.736"],
    ["Samples with judge confidence below 0.5 (real: 3.1%)", "21.2%", "20.5%"],
    ["Samples with judge confidence above 0.9 (real: 70.6%)", "28.2%", "35.9%"],
], "Losses are in nats per image on the 10,000 test images. Sharpness is the mean absolute response to a Laplacian "
   "filter. Judge figures are for 2,000 samples per model. Produced in generative_model.ipynb.", [3.4, 1.4, 1.5])

# ---------- Output Evaluation and Interpretation ----------
P("Output Evaluation and Interpretation", "h1")
P("I judged the generated images in three ways: by eye, with a separate classifier, and with a check for copied "
  "training images. This section answers six questions, starting with the one from the overview.")
P("Does a longer code produce better images?", "h2")
P("Yes, the images are sharper, but failures are just as common. Most samples from both models are recognisable "
  "pieces of clothing (Figure 3). All ten categories appear, so neither model collapsed to a single type of output. "
  "The 2-D samples have the right shapes, but they are smooth and averaged. Bags look like dark blurred blocks, and "
  "light shirts look like faint ghosts. The 16-D samples show collars, hoods, sleeves and shoe soles. Their sharpness "
  "score is about 40% higher (0.101 against 0.072). Still, neither comes close to real photos (0.220). This blur is a "
  "known property of VAEs trained with a pixel-wise likelihood. When the decoder is unsure, the cheapest output under "
  "that loss is an average of the possible images (Kingma &amp; Welling, 2019).")
figure("fig6_prior_samples.png", 3, "Sixty-Four Random Samples From Each Model", 6.4)
P("I also used a separate convolutional classifier as an automatic judge. It was trained on the real images and "
  "reached 89.8% test accuracy. The idea is borrowed from the Inception Score, which rates generated images with a "
  "pretrained classifier (Salimans et al., 2016). The judge was confident on real images (mean 0.900), but much less "
  "so on generated ones (0.714 for 2-D and 0.736 for 16-D). With both models, about one sample in five received less "
  "than 0.5 (21.2% and 20.5%). So the longer code did not help to avoid unclear images.")
P("On the other measures in Table 1, the 16-D model is ahead: it has a lower loss and more very clear samples. The "
  "2-D model is weaker as a generator. It is more useful for understanding, though, because its whole space can be "
  "inspected.")
P("Which details get lost?", "h2")
P("Prints, patterns and thin straps get lost, while simple, uniform shapes survive. This shows when the models "
  "rebuild test images they have never seen (Figure 4). In both models, the printed \"Lee\" logo on a black pullover disappears "
  "completely. A checked shirt comes back plain grey. A strappy sandal comes back as a solid, sneaker-like shoe, most "
  "clearly in the 2-D model. Per class, pullovers, shirts and bags had the highest reconstruction error, and trousers "
  "and sneakers the lowest.")
figure("fig5_lost_details.png", 4, "Five Test Images and Their Rebuilt Versions", 5.2)
P("How does the model organise clothing?", "h2")
P("It puts similar items close together, although it never saw the labels. The 2-D model arranged the test images "
  "into regions that match the categories (Figure 5). Trousers are on one side and bags on the other side. Footwear "
  "is ordered from sandal to sneaker to ankle boot, and tops are at the top. Shirts, pullovers and coats overlap "
  "almost completely, so the model cannot generate a clearly distinct shirt or coat. Figure 6 shows what the decoder makes at "
  "regularly spaced points of the same space, also <i>between</i> the groups. There are hybrids of ankle boots and bags, and near-empty, washed-out images "
  "between the sandal and top regions.")
figure("fig7_latent_map.png", 5, "Map of the Test Images in the Two-Dimensional Latent Space", 5.4,
       note="Each dot is one of 10,000 test images. Produced in generative_model.ipynb.")
figure("fig8_latent_grid.png", 6, "Images Decoded From a Regular Grid in the Two-Dimensional Latent Space", 4.4)
P("Interpolating between two codes in the 16-D model changes items gradually. For example, a sneaker grows a shaft "
  "and becomes an ankle boot. However, the path from a T-shirt to a bag passes through a rounded, pullover-like blob "
  "that corresponds to no real product.")
P("What do the failures look like?", "h2")
P("Mostly like mixtures of two items. Figure 7 shows the eight 16-D samples the judge was least sure about. One has the "
  "body of a pullover with the handle of a bag. The judge split it between \"pullover\" (0.24) and \"bag\" (0.22). "
  "Others are dark square blocks read as \"T-shirt/top\" or \"bag\", or flat smudges between \"sneaker\" and \"bag\". "
  "These come from the gaps between clusters seen in Figures 5 and 6. A random draw from the prior can land where no training "
  "item was encoded, and then the decoder blends its neighbours. At the other extreme, all 16 most confident samples "
  "were dark trousers with confidence 1.00. That is one of the simplest shapes in the dataset. In my satellite image project, a model's confidence helped to decide which images a person should check. The judge's confidence can do the same here.")
figure("fig11_failure_cases.png", 7, "The Eight Generated Images (z = 16) the Judge Was Least Sure About", 5.6,
       note="Each label shows the judge's top two guesses. Produced in generative_model.ipynb.")
P("Does the model produce every type of clothing equally often?", "h2")
P("No. The training data is perfectly balanced, but the generated images are not (Figure 8). The judge labelled only 3.8% of the "
  "16-D samples as sandals and 16.2% as sneakers, against roughly 10% each in real data. The 2-D model rarely produced "
  "coats (3.8%) and over-produced ankle boots (14.6%). Thin, strappy sandals are hard to generate. Their region of the "
  "latent space yields blurry shoes that look like sneakers. Part of this shift may be the judge's own error, which is "
  "a limit of this check.")
figure("fig10_class_shares.png", 8, "Share of Each Clothing Type Among the Generated Images", 5.6,
       note="Types are assigned by the judge classifier. Produced in generative_model.ipynb.")
P("Does the model copy its training photos?", "h2")
P("I found no exact copies in the samples I checked. For 500 samples per model, I looked for the nearest training "
  "image in pixel distance. The closest 16-D sample was 1.44 away from any training image. That is further than the "
  "closest real test image (0.83). Some of the closest pairs, such as plain dark "
  "trousers, look very similar. Simple items look alike anyway, so this check cannot fully rule out copying. The median distance to the "
  "nearest training image was lower for generated images (2.64 for 2-D, 3.13 for 16-D) than for real test images "
  "(3.47). This fits their blur. An averaged image sits near the middle of many training images at once.")

# ---------- Ethical Considerations and Responsible Use ----------
P("Ethical Considerations and Responsible Use", "h1")
P("<b>Creative ownership and copying.</b> Every training image is a photo of a real product that someone designed. "
  "The generator learns from those designs without the designers' involvement. Who owns its outputs, and whether the training is fair use, are open legal questions (Samuelson, 2023). "
  "The risk is greatest when a model reproduces its training data. For example, Carlini et al. (2023) extracted "
  "near-copies of training images from large diffusion models.")
P("This project's nearest-neighbour check found no exact copies among 500 samples per model. The \"Lee\" logo is "
  "readable in the original photo, but both models erased it. That is reassuring here, but it comes from the blur of "
  "these models. A sharper model could reproduce protected prints or logos. Responsible use would require the same copy check before release, at a "
  "stricter threshold. It would also require data whose licence allows generative training. Fashion-MNIST's MIT "
  "licence covers the dataset, but not necessarily every design shown in it.")
P("<b>Bias in what is generated.</b> The model did not reproduce the balance of its data. In the 16-D model, sandals "
  "fell to 3.8% of outputs and sneakers rose to 16.2%. The 16 samples the judge was most sure about were all dark trousers. If such a model were used to suggest designs or fill a catalogue, it could quietly favour simple shapes and push out thin or detailed items.")
P("The data itself is also narrow. It reflects the range of one European retailer, not clothing in general. Such hidden choices should be documented and audited rather than assumed to be neutral "
  "(Birhane &amp; Prabhu, 2021). Here I measured the class mix. A deployed system should also correct it.")
P("<b>Misuse.</b> Low-resolution clothing images have little potential for harm. However, the same VAE code trained "
  "on faces or real people could generate images of people who never consented. This project avoids that risk: the dataset shows no people, and the trained model is not released.")

# ---------- Conclusion ----------
P("Conclusion", "h1")
P("This project asked whether a longer code, with 16 numbers instead of 2, produces better images. It does, but not in "
  "every way. Table 2 sums up the comparison.")
table(2, "Where the 16-D Model Is Better, Equal or Worse", [
    ["What was compared", "2-D", "16-D", "16-D model is"],
    ["Rebuilding photos (reconstruction error, lower is better)", "252.5", "224.9", "Better"],
    ["Sharpness of new images (real images: 0.220)", "0.072", "0.101", "Better"],
    ["Very clear new images (judge confidence above 0.9)", "28.2%", "35.9%", "Better"],
    ["Unclear new images (judge confidence below 0.5)", "21.2%", "20.5%", "About equal"],
    ["Share of sandals (real test images: 9.8%)", "5.6%", "3.8%", "Worse"],
    ["Codes can be shown on a flat map", "Yes", "No", "Worse"],
], "Shares are based on 2,000 new images per model. Produced in generative_model.ipynb.", [3.3, 0.8, 0.8, 1.4])
P("The 16-D model is the better image generator. Its new images are about 40% sharper, and its reconstruction error is "
  "about 11% lower. However, the images are still less than half as sharp as real photos. The longer code also did not solve "
  "the main weakness: with both models, about one new image in five is unclear. The 2-D model remains useful for "
  "seeing how the model organises clothing. Each model was trained only once, so small differences may be due to chance.")

# ---------- Limitations and Future Improvements ----------
P("Limitations and Future Improvements", "h1")
P("<b>Limitations.</b> (1) <i>Blur:</i> both models' samples are less than half as sharp as real photos. The likely cause is the pixel-wise loss, since the training loss had almost flattened, but I did not test this. (2) <i>Gaps in the "
  "latent space:</i> about one sample in five is an ambiguous hybrid from regions between classes. (3) <i>No "
  "control:</i> the model cannot be asked for a specific item. So the under-produced sandals cannot be requested. (4) <i>Weak evaluation:</i> the judge classifier is only 89.8% accurate on real images. It knows only these ten classes, and it can be fooled. The copy check ignores small shifts. One person did the visual assessment. (5) <i>Data:</i> the images are tiny, greyscale and from a single retailer, so they say little about realistic fashion photos.")
P("<b>Next steps.</b> (1) Make the model <i>conditional</i> on the class label (a conditional VAE), so that each category can be requested and the mix balanced. (2) Reduce the gaps in the latent space by tuning the weight of the KL term, or by sampling closer to the training codes. (3) For sharper images, compare a GAN or a diffusion model. (4) Strengthen the evaluation with the Fréchet Inception Distance on classifier features, a short rating study with several people, and a copy check in feature space. (5) Repeat each run with several seeds to see how stable the differences are.")

# ---------- References ----------
page_break()
P("References", "h1")
for r in [
    "Birhane, A., &amp; Prabhu, V. U. (2021). Large image datasets: A pyrrhic win for computer vision? In <i>2021 IEEE "
    "Winter Conference on Applications of Computer Vision (WACV)</i> (pp. 1536–1546). IEEE. "
    "https://doi.org/10.1109/WACV48630.2021.00158",
    "Carlini, N., Hayes, J., Nasr, M., Jagielski, M., Sehwag, V., Tramèr, F., Balle, B., Ippolito, D., &amp; Wallace, E. "
    "(2023). <i>Extracting training data from diffusion models</i> (arXiv:2301.13188). arXiv. "
    "https://doi.org/10.48550/arXiv.2301.13188",
    "Goodfellow, I., Bengio, Y., &amp; Courville, A. (2016). <i>Deep learning</i>. MIT Press. "
    "https://www.deeplearningbook.org",
    "Kingma, D. P., &amp; Ba, J. (2015). <i>Adam: A method for stochastic optimization</i> (arXiv:1412.6980). arXiv. "
    "https://doi.org/10.48550/arXiv.1412.6980",
    "Kingma, D. P., &amp; Welling, M. (2014). <i>Auto-encoding variational Bayes</i> (arXiv:1312.6114). arXiv. "
    "https://doi.org/10.48550/arXiv.1312.6114",
    "Kingma, D. P., &amp; Welling, M. (2019). An introduction to variational autoencoders. <i>Foundations and Trends in "
    "Machine Learning, 12</i>(4), 307–392. https://doi.org/10.1561/2200000056",
    "Salimans, T., Goodfellow, I., Zaremba, W., Cheung, V., Radford, A., &amp; Chen, X. (2016). Improved techniques for "
    "training GANs. In D. Lee, M. Sugiyama, U. Luxburg, I. Guyon, &amp; R. Garnett (Eds.), <i>Advances in Neural "
    "Information Processing Systems</i> (Vol. 29, pp. 2234–2242). Curran Associates.",
    "Samuelson, P. (2023). Generative AI meets copyright. <i>Science, 381</i>(6654), 158–161. "
    "https://doi.org/10.1126/science.adi0656",
    "Xiao, H., Rasul, K., &amp; Vollgraf, R. (2017). <i>Fashion-MNIST: A novel image dataset for benchmarking machine "
    "learning algorithms</i> (arXiv:1708.07747). arXiv. https://doi.org/10.48550/arXiv.1708.07747",
]:
    P(r, "ref")
