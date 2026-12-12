# Reference training and inference configuration

800 ImageCAS training cases; fold all; 1000 epochs; 3d_fullres; batch size 2; patch ZYX 96 x 160 x 160; target spacing ZYX 0.5 x 0.349609375 x 0.349609375 mm; CT normalization; initial LR 0.01. No fold ensemble. Checkpoint selected for the reference configuration: checkpoint_best.pth. Verify published weights by SHA-256 before claiming reproducibility.

```sh
nnUNetv2_predict -i INPUT -o OUTPUT_NN -d Dataset101_Corornary -c 3d_fullres -f all -chk checkpoint_best.pth --save_probabilities
nnUNetv2_predict -i INPUT -o OUTPUT_UM -d Dataset101_Corornary -c 3d_fullres -f all -chk checkpoint_best.pth --save_probabilities -tr nnUNetTrainerUMambaBot --disable_tta -step_size 0.5 -npp 1 -nps 1
```

Replace placeholders with local paths. The GUI does not expose all manuscript flags. Post-processing uses six-neighbor foreground connectivity (SciPy default), retains the two largest components and assigns each its majority nonzero label; this does not guarantee one component per artery. Label ties select the smallest label. Disconnected true vessels or connected left/right masks can be mishandled. Verify label definitions and inspect outputs. Training environment versions and model checkpoint hashes should be recorded separately.
