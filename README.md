# Integrata

A fork of [Strata](https://github.com/Niko1221/Strata) that puts your AMD integrated graphics to work.

NemoChonk 95B doesn't fit on a small graphics card, so the CPU normally computes the parts that are left over.
My laptop has a decent integrated GPU that was sitting idle, so this fork gives it most of that work instead.

It's an experiment. It has only been tested on my laptop, so expect rough edges.

## Speed

Tokens per second for four answers in a row (three about code, then one on a new topic), average of 2-3 runs:

| | 1st | 2nd | 3rd | 4th |
|---|---|---|---|---|
| Without the iGPU | 16.4 | 17.6 | 20.2 | 18.0 |
| With the iGPU | 22.8 | 26.1 | 28.9 | 25.0 |
| With the iGPU and a learned expert list | 25.2 | 27.6 | 32.3 | 23.5 |

Laptop: ASUS ProArt PX13, Ryzen AI 9 HX 370 (Radeon 890M), RTX 4050 6 GB, 32 GB RAM, Windows 11.
Model: NemoChonk-Nano-95B-A7B, IQ2_XXS.

The learned list counts which experts keep missing the NVIDIA card and loads them in a better order next time.
It helped with code, but not with the new topic.

## What you need

- Windows
- An NVIDIA card
- An AMD integrated GPU. Only the 890M has been tested. A 780M might work too. The tiny one in desktop Ryzen
  7000/9000 chips is probably slower than just using the CPU.
- About 32 GB of RAM for the settings below

## Building

There's no download yet. You need Visual Studio Build Tools, CMake, Ninja and CUDA. From the repo folder:

```
cmake -G Ninja -S engine/src/nemochonk -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_FLAGS="-Xcompiler=/Zc:preprocessor"
cmake --build build --target ncx
```

`89` is for RTX 40 cards. Use `86` for RTX 30 and `75` for RTX 20 (I haven't tried those).

This gives you `ncx.exe`, which replaces the `strata-nemochonk` engine in a normal Strata install.
Keep a copy of the original.

## Settings

The iGPU is off by default. These are the settings behind the best row in the table:

```
NCX_IGPU=1
NCX_IGPU_GIB=13.5
NCX_IGPU_PROFILE=C:\path\to\misses.bin
NCX_PAGEABLE_RAM_GIB=19.5
NCX_RAM_KEEP_GIB=2
NCX_RESERVE_GIB=0.05
NCX_WDDM_RESERVE_MIB=64
NCX_TMAX=256
NCX_SCRATCH_MAX=16
```

```
--ctx 16384 --kv q8_0 --ram-gib 0 --cpu-experts 20 --tmax 256 --vram-reserve-mib 64
```

They leave only about 2 GB of RAM free. With less RAM, lower `NCX_IGPU_GIB` and `NCX_PAGEABLE_RAM_GIB`.

## Known problems

- Sharing more than about 15.5 GB with the iGPU made it read wrong data on my laptop, without any error. There's a
  check at startup, but keep `--ram-gib 0` and don't raise `NCX_IGPU_GIB` much.
- The iGPU's results differ slightly from the CPU's (about 1.2% at worst in the startup check). It passed 8 out of 8
  small coding tasks, but that isn't a proper quality test.
- Long chats and thinking mode haven't been tested.
- The iGPU part doesn't work on Linux yet.

## Tried it?

Open an issue with your CPU, graphics card, RAM and speed with the iGPU on and off. Slower results are useful too.
Please don't report problems with this fork to the Strata project.

## Credits

Almost everything here is [Strata](https://github.com/Niko1221/Strata), by Niko1221 and its contributors (MIT licence).
Their README covers installing it and all the other models. The iGPU code was written with help from Claude.
