# Technical Q&A
1. **Autoencoder?** A network trained to reconstruct its input.
2. **Why no labels?** The input is the target.
3. **Encoder?** Maps 64 pixels to d numbers.
4. **Decoder?** Maps d numbers back to 64 pixels.
5. **Latent representation?** The d values the encoder outputs.
6. **Bottleneck?** The narrowest layer.
7. **Why 2, 8, 16?** Assigned levels of 32:1, 8:1 and 4:1 compression.
8. **Effect of a small one?** It can keep only limited information about differences between images.
9. **Why ReLU?** Cheap non-linearity.
10. **Why sigmoid?** Outputs stay in [0, 1], like the inputs.
11. **Why MSE?** Assigned; a simple pixel-wise error.
12. **How are both updated?** Gradients flow from the loss through the decoder into the encoder.
13. **Why separate validation and test?** Validation picks the checkpoint; test stays untouched.
14. **Why lowest validation loss?** It estimates which epoch generalizes best.
15. **Rising validation loss?** Possible overfitting, if training loss keeps falling.
16. **Why can larger d help?** More capacity to preserve information. Not guaranteed: 16 did not beat 8 on test.
17. **Why more parameters?** Each latent unit adds 65.
18. **High per-image MSE?** That image is reconstructed poorly, numerically.
19. **Why identical images?** Fair comparison.
20. **Why pick failures with d = 2?** The protocol fixes them so all models face the same hard cases.
21. **Does it prove good classification?** No, that needs a separate labelled experiment.
22. **Limits of fully connected?** It ignores that neighbouring pixels are related.
23. **Training vs test loss?** Seen data used for updates vs unseen data.
24. **Larger images?** Many more weights; a convolutional design would be worth considering.
