# Tri-Hybrid Beamforming Design for Fully Connected Pinching-Antenna Systems

**Cheng-Jie Zhao, Zhaolin Wang, Hyundong Shin, and Yuanwei Liu**

Published in *IEEE Transactions on Wireless Communications*, vol. 25, pp. 27320–27334, 2026.  
[IEEE Xplore](https://ieeexplore.ieee.org/document/11795168) · [DOI](https://doi.org/10.1109/TWC.2026.3753806) · [arXiv](https://arxiv.org/abs/2511.14517)

[Run the example](#convergence-example) · [Cite the paper](#citation) · [First author’s note](#a-note-from-the-first-author)

## Overview

Can a base station use fewer radio-frequency (RF) chains than waveguides and still serve multiple users efficiently? In a conventional sub-connected pinching-antenna system (SC-PASS), each dielectric waveguide requires a dedicated RF chain. Adding a waveguide therefore adds an RF chain and its associated power consumption.

Our fully connected design (FC-PASS) lets every RF chain feed every waveguide through a network of tunable phase shifters. The base station can then use the full set of waveguides even when it has fewer RF chains.

![Tri-hybrid beamforming in FC-PASS. Digital precoding maps data streams to RF chains, a phase-shifter network feeds the waveguides, and movable pinching antennas radiate toward the users.](assets/system.png)

## Main contributions

- **Tri-hybrid beamforming.** We jointly design the digital precoder, analog phase shifts, and pinching-antenna positions to maximize the weighted sum rate (WSR). The design accounts for the transmit-power budget, constant-modulus phase shifters, finite waveguide length, and minimum antenna spacing.
- **Power constraint reformulation.** We show how to absorb the transmit-power constraint into the objective and recover a feasible solution by rescaling the digital precoder. This simplifies the joint optimization of the analog and digital precoders.
- **Fractional programming (FP).** We alternate between precoder updates and antenna placement. Small changes in antenna position can cause large phase shifts, creating many local optima. The paper uses success-history-based adaptive differential evolution (SHADE) to search over antenna positions.
- **Lower-complexity zero forcing (ZF).** We first optimize the antenna positions using the rate achievable with ZF and water-filling power allocation. We then approximate the resulting ZF precoder with analog and digital precoders, so hybrid decomposition runs only after the position search.

## Main findings of the published paper

- **Spectral efficiency.** FC-PASS achieved a WSR comparable to that of SC-PASS while using fewer RF chains.
- **Energy efficiency.** Under the paper’s power model, the savings from using fewer RF chains could outweigh the power consumed by the phase-shifter network.
- **Rate and computational cost.** FP achieved higher rates across the transmit powers tested. ZF offered a less computationally demanding alternative.

## Convergence example

[Code/convergence.py](Code/convergence.py) is a standalone Python implementation of the convergence experiment. It compares FP and ZF on the same random user layouts and initial RF phases.

| Method | Antenna placement in this implementation | What one plotted iteration represents |
| --- | --- | --- |
| FP | Starts from uniformly spaced antennas and a random digital precoder, independently of ZF. A phase-guided coordinate search replaces the paper’s SHADE step. | One joint update of the precoders and antenna positions. |
| ZF | Runs SHADE for 50 generations with a population of $10MN$, without additional local search. | One hybrid decomposition update with fixed antenna positions. |

The ZF curve starts after SHADE finishes. Iteration counts do not measure elapsed time. The rate gap also depends on the position search budget.

### Quick start

Run these commands from the repository root with Python 3.

```bash
python -m pip install numpy matplotlib
python Code/convergence.py
```

The default run uses six waveguides, six antennas per waveguide, three RF chains, and two users. The script prints the final rates and saves `convergence.png`. The left panel shows the squared Frobenius error of the ZF hybrid approximation. The right panel shows the mean user rate in bit/s/Hz, which equals the WSR for equal user weights.

### Average over multiple user layouts

To run the two configurations discussed in the [first author’s note](#a-note-from-the-first-author), use separate output filenames.

```bash
python Code/convergence.py --size 6 --iterations 100 --trials 64 --seed 2001 --output convergence_6.png
python Code/convergence.py --size 8 --iterations 100 --trials 64 --seed 2001 --output convergence_8.png
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--size` | `6` | Sets both the number of waveguides $M$ and antennas per waveguide $N$ to 4, 6, or 8. The number of RF chains is $M/2$. |
| `--iterations` | `100` | Outer iterations per method. The SHADE generation count stays fixed. |
| `--trials` | `1` | Number of random user layouts to average. |
| `--seed` | `1` | Seed for the first layout. Each subsequent trial increments the seed by one. |
| `--output` | `convergence.png` | Path to the output figure. |

For reproducibility, record the seed and the Python and NumPy versions. With the same seed, we observed different single-trial ZF rates across numerical environments. Use multiple layouts when comparing the two methods.

## Citation

```bibtex
@article{zhao2026trihybrid,
  author  = {Zhao, Cheng-Jie and Wang, Zhaolin and Shin, Hyundong and Liu, Yuanwei},
  title   = {Tri-Hybrid Beamforming Design for Fully Connected Pinching-Antenna Systems},
  journal = {IEEE Transactions on Wireless Communications},
  volume  = {25},
  pages   = {27320--27334},
  year    = {2026},
  doi     = {10.1109/TWC.2026.3753806}
}
```

## A note from the first author

As large language models became more capable of mathematical reasoning and programming, I decided to revisit some of my earlier work. For this paper, I reviewed both the derivations and my original MATLAB implementation.

I found no obvious errors in the derivations. In reviewing the code, however, I identified two issues.

1. **Power normalization.** The transmit-power constraint in the paper calls for the Frobenius norm. However, the spectral norm was used in several places in the original implementation.
2. **FP initialization and convergence.** The choice of initialization was not optimal, and the iteration budget was limited. These two factors left some runs short of convergence and understated the performance achievable with FP.

With help from GPT-6.3 Astra, I reimplemented the algorithms in Python and reran the experiments. All modules have been significantly improved, yielding enhanced results.

For example, with two users, a transmit power of 20 dBm, and a serving area of 100 m², I obtained the following mean rates per user over 64 random user layouts.

| Configuration | Published FP, Fig. 3 (approx.) | Updated FP |
|---|---:|---:|
| 6 waveguides, 6 antennas per waveguide, 3 RF chains | 10.44 bit/s/Hz | 14.79 bit/s/Hz |
| 8 waveguides, 8 antennas per waveguide, 4 RF chains | 11.39 bit/s/Hz | 15.64 bit/s/Hz |

The new results actually strengthen the contributions and findings of the paper. Interested readers are welcome to use the implementation provided in this repository for further investigation and development. I plan to include the updated figures and comparisons in the supplementary material of the new [arXiv version](https://arxiv.org/abs/2511.14517).
