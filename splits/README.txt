Each <scene>_splits.npz / .mat holds two uint8 arrays of shape (5, H, W):
  block  : spatially blocked splits (25-px blocks, 10% training blocks, 4-px guard band)
  random : stratified random splits (10% training)
Index 0..4 = split repeat r. Codes: 0 = not used (unlabelled or inside the guard band),
1 = training pixel, 2 = test pixel. Seeds: block r uses default_rng(42 + 1000 + r);
random r uses train_test_split(..., random_state = 42 + r).
