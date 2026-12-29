# Experimental: NemoChonk experts on an AMD integrated GPU

An unofficial fork of [Strata](https://github.com/Niko1221/Strata) (based on v0.2.44). Not affiliated with or
endorsed by the Strata project: please report problems with this branch here, not there.

NemoChonk keeps some of its experts on the NVIDIA card. Normally the CPU computes the ones that are not there.
On this branch an AMD integrated GPU can compute most of them instead, straight from ordinary RAM through OpenCL.
The CPU does the rest, and takes over if the integrated GPU reports an error or stops responding.

**Status: tested on one laptop only.** Everything is off unless you set `NCX_IGPU=1`.

## Results so far

ASUS ProArt PX13: Ryzen AI 9 HX 370, Radeon 890M, RTX 4050 Laptop 6 GB, 32 GB LPDDR5X, Windows 11.
NemoChonk-Nano-95B-A7B IQ2_XXS. Single runs, tokens per second for three answers in a row:

| Setup | 1st | 2nd | 3rd |
|---|---|---|---|
| iGPU off | 15.7 | 17.4 | 20.3 |
| iGPU on, Strata's expert order | 22.4 | 25.3 | 28.1 |
| iGPU on, learned expert order | 25.4 | 28.5 | 32.2 |

The iGPU and CPU results are not bit-identical: at startup 112 experts are compared, and the worst difference
seen was about 1.2%. Eight small coding tasks passed 8 of 8, which is not a full quality test.

## Requirements

- Windows, an NVIDIA card, and an AMD integrated GPU that shares system RAM. On Linux the iGPU part is a stub.
- Only the Radeon 890M has been tried. A 780M might work. The 2-core graphics in desktop Ryzen 7000/9000 chips
  are probably slower than the CPU.
- Build `engine/src/nemochonk` with CMake and CUDA as for Strata, target `ncx`. There are no ready-made builds yet.

## Settings used for the best result (32 GB RAM, 6 GB card)

Arguments: `--ctx 16384 --kv q8_0 --ram-gib 0 --cpu-experts 20 --tmax 256 --vram-reserve-mib 64`

| Variable | Value | Meaning |
|---|---|---|
| `NCX_IGPU` | `1` | Turn the integrated GPU on |
| `NCX_IGPU_GIB` | `13.5` | RAM shared with it |
| `NCX_IGPU_PROFILE` | a file path | Learned order: counts which experts miss, used at the next start |
| `NCX_IGPU_MIN` | `3` (default) | Fewest experts worth sending to it |
| `NCX_PAGEABLE_RAM_GIB` | `19.5` | Experts kept in ordinary RAM |

Also set: `NCX_RAM_KEEP_GIB=2 NCX_RESERVE_GIB=0.05 NCX_WDDM_RESERVE_MIB=64 NCX_TMAX=256 NCX_SCRATCH_MAX=16`

These leave only about 2 GB of RAM free. Nothing is chosen automatically yet, so other machines need other values.

## Known limits

- On the test laptop the iGPU silently read wrong data once more than about 15.5 GB was shared with it, with RAM
  pinned by CUDA also counting. A read-back check runs at startup; keep `--ram-gib 0`.
- Not tested yet: repeat runs, long chats, thinking mode, other hardware, the learned order without the iGPU.

## Credits

Strata is by Niko1221 and the Strata contributors, MIT licence (see `LICENSE`).
The changes on this branch were written with AI help (Claude).
