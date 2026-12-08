# Where Do VAE Latent Holes Come From?

Code for the STAT 363 final project. A hole is a region of latent space that the prior samples often yet the training codes rarely cover. In this project, we ask whether holes come from too little data or from the nature of the data itself and find that both contribute to the existence of holes. 

## Reproduce

```
pip install -r requirements.txt
./run_all.sh
```

`run_all.sh` runs the simulations, trains every VAE, and redraws every figure. On an Apple M4 Max it takes about 36 minutes. MNIST downloads automatically to `data/`.

Two parts run without any training:

- `python -m src.simulations` takes under a minute on a CPU and writes `figures/fig1_settings.png` and `results/simulations.json`.
- `python -m src.figures` takes a few seconds and redraws Figures 2 to 7 and `results/paper_numbers.md` from the per-run files that `run_all.sh` leaves under `results/`.
