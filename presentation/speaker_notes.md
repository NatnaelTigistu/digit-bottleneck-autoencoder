# Speaker notes

## Slide 1
A study of one fully connected autoencoder on 8×8 handwritten digits. Three bottleneck sizes are compared: 2, 8 and 16 numbers. Everything else is held fixed: data, layers, optimizer, epochs and seed. Covered here: problem, data, model, protocol, results, failures and limits. Goal: find out what is lost and what survives when an image is compressed.

## Slide 2
Each image holds 64 pixel values. Many are related: neighbouring pixels often belong to the same stroke. A shorter code might therefore keep most of what matters. Too short a code must discard detail. The assignment asks how reconstruction changes as the code grows. The task is to measure the trade-off between size and reconstruction error.

## Slide 3
Encoder: turns the input x into a short code z. Decoder: turns z back into a reconstruction x̂. The training target is x itself, so no labels are used. The narrow middle layer is called the bottleneck. Without a narrow layer, copying the input would be much easier. In short: z = encoder(x), x̂ = decoder(z), and x̂ should be close to x.

## Slide 4
1,797 handwritten digit images with no digit labels. Each row has a sample_id, a split and 64 pixel columns. Pixel values run from 0 to 16. Train (1,257) updates the weights. Validation (270) selects the checkpoint. Test (270) is used once, for the final numbers. The supplied split is used as it is, with no reshuffling between sets.

## Slide 5
Read the CSV with Python's csv module. Divide every pixel by 16 so inputs lie in [0, 1]. Keep each image as a flat vector of 64 values. Keep sample_id only to identify images afterwards. Reject missing columns, wrong split counts and values outside 0 to 16. Scaling by a fixed 16 uses no statistics from the test set.

## Slide 6
ReLU adds non-linearity in the hidden layers. The latent layer is linear, so z can take any value. Sigmoid keeps outputs in [0, 1], like the inputs. One class builds all three models. Only the latent size d changes between experiments.

## Slide 7
A linear layer has inputs × outputs weights plus one bias per output. Total = 4,224 + 65d. Going from d = 2 to 16 adds only 910 parameters. Most parameters sit in the two 64–32 layers, which never change.

## Slide 8
Loss is the mean squared error between x and x̂. Example: original [0, 1, 0, 1], output [0, 0.5, 0.5, 1]. Squared errors are [0, 0.25, 0.25, 0], so MSE = 0.125. Each batch: clear gradients, forward pass, loss, backward pass, update. Gradients pass through the decoder into the encoder. Lower MSE means a closer pixel-by-pixel match.

## Slide 9
30 epochs, batch size 64, Adam with learning rate 0.001. Seed 42, reset before each model. Each model starts from scratch. Full train and validation MSE are recorded after every epoch. Keep the lowest validation MSE checkpoint, earliest on ties. Test data plays no part in training or selection. Identical conditions make the latent size the only design change.

## Slide 10
Parameter counts and output shapes match the design. Outputs stay between 0 and 1. Every parameter receives a gradient. Bad inputs and malformed CSV files raise errors. Two runs with the same data give the same loss history. The tie rule for checkpoints is tested. All 4 automated tests pass on the CPU setup used.

## Slide 11
Loss falls quickly in the first few epochs, then slowly. Validation follows training closely, with no sign of overfitting. All three are still falling at epoch 30. Extending the curves to 300 epochs shows that d = 8 and d = 16 clearly separate with longer training (validation MSE reaches 0.04111 for d = 2, 0.01729 for d = 8, and 0.00907 for d = 16).

## Slide 12
Values are training / validation MSE. d = 16 trailed d = 8 for most of the run and caught up near the end. Early rankings can change, so longer training could change them again.

## Slide 13
The best epoch was 30 for every model. Test error is close to validation error for each size. 2 to 8 cuts test MSE by about 39%. 8 to 16 gives no further gain. On this run, d = 8 and d = 16 are effectively tied.

## Slide 14
Baseline: always output the average training image (test MSE 0.0729). d = 2 is about 27% below the baseline. d = 8 is about 56% below it. Root of the MSE gives a typical error size: about 0.23 at d = 2 and 0.18 at d = 8, on a 0 to 1 scale. Even the smallest code carries real information, but not enough for sharp digits.

## Slide 15
Rows 1–2: smallest test IDs, 5 and 13. Rows 3–4: worst at d = 2, IDs 1572 and 732. d = 2 gives blurred, generic shapes. d = 8 and 16 recover the main outline. The same images and grey scale are used for all models.

## Slide 16
1572: the thin top loop and right-edge pixels are lost at d = 2. 732: upper stroke and crossbar smear together. Both improve at 8 and again at 16. Possible cause, not tested: stroke positions that are rare in training. These two were hardest at d = 2 and stayed harder than IDs 5 and 13 at d = 8.

## Slide 17
IDs 5 and 13 have lower error at d = 8 than at d = 16. IDs 1572 and 732 favour d = 16. Averages hide these differences between images. Four images are too few to say which kind of digit favours which size. Judge the models with both the average and individual reconstructions.

## Slide 18
One seed, so small differences may be chance. Only 1,797 images at 8×8 resolution. A shallow dense network ignores pixel neighbourhoods. Training had not converged at 30 epochs. MSE need not match what a person sees. Latent codes were not tested for classification or retrieval. These results describe this setup, not autoencoders in general.

## Slide 19
2 numbers were too few to keep most strokes. 8 numbers recovered the main outlines. 16 did not improve the test average over 8. Next: repeat with several seeds and train longer. Saved outputs for the walk-through: model_comparison.csv, per_image_mse.csv and the three figures. Answer so far: 8 is a reasonable size for this setup.
