# Ocean Heat Diffusion PINN

A physics-informed neural network that learns upper ocean temperature from the NOAA [KEO mooring](https://www.pmel.noaa.gov/ocs/KEO) in the North Pacific and infers the vertical heat diffusivity.

## Model

The network takes depth and time and outputs temperature T and diffusivity D. T is fitted to the observations and D is learned only through the PDE:

$$
\frac{\partial T}{\partial t} = \frac{\partial}{\partial z}\left( D(z, t) \frac{\partial T}{\partial z} \right)
$$

The loss is a weighted sum of the data misfit (10), the PDE residual at random points (0.1), and the misfit at the deepest and shallowest sensors (0.1 each).

There is also an advection-diffusion model, which adds a vertical velocity w:

$$
\frac{\partial T}{\partial t} + w(z, t)\frac{\partial T}{\partial z} = \frac{\partial}{\partial z}\left( D(z) \frac{\partial T}{\partial z} \right)
$$

Here D only depends on depth, and large or rough w is penalised, because otherwise w could cancel out any D. One mooring can't observe horizontal advection, so w and D are not direct measurements of vertical motion or mixing.

z and t are scaled to [0, 1] and temperature is standardised. To convert to physical units, multiply D by 1.6e-3 m^2/s and w by 3.1e-6 m/s.

## Data

Temperature and pressure every 10 minutes from January 2015 to May 2020, at 21 depths from 1 m to 525 m. The first 80% of the record is used for training and the last 20% for testing. See [data/README.md](data/README.md) for details.

## Setup

    git clone https://github.com/sahridkancherla/Ocean-Diffusion-PINN.git
    cd Ocean-Diffusion-PINN
    python -m venv .venv
    source .venv/bin/activate
    pip install -e .

On Windows, activate with .venv\Scripts\activate instead. For GPU training, install the CUDA build of [PyTorch](https://pytorch.org/get-started/locally/) first.

## Usage

Run from the repository root:

    python scripts/train.py
    python scripts/evaluate.py
    python scripts/plot_results.py
    python scripts/check_pde.py

For the advection-diffusion model:

    python scripts/train.py --advection --checkpoint checkpoints/advection_diffusion.pt
    python scripts/evaluate.py --checkpoint checkpoints/advection_diffusion.pt

Use --help to see the options for each script.

## Does the data follow these equations?

scripts/check_pde.py tests this without a network. It estimates the terms of each equation with finite differences, fits D and w on the first 80% of the record and scores them on the last 20%. The score is the share of the temperature change explained, where 1 is perfect and 0 is no better than predicting no change.

| Model | 1 day averages | 7 day averages | 30 day averages |
|---|---|---|---|
| Diffusion | 0.00 | 0.01 | 0.01 |
| Advection-diffusion, steady w(z) | 0.02 | 0.09 | 0.16 |
| Advection-diffusion, moving w(z, t) | 0.49 | 0.64 | 0.50 |
| Average of nearby sensors, no physics | 0.70 | 0.89 | 0.89 |

Vertical diffusion alone explains almost none of the change. Adding a moving w helps a lot, but overall it still does worse than averaging the nearby sensors. It only does better below about 220 m, on 7 day and most 30 day averages.

## Tests

    pip install -e ".[dev]"
    pytest

## Credits

Data provided by the Ocean Climate Stations (OCS) Project Office of NOAA/PMEL.

Released under the [MIT License](LICENSE).
