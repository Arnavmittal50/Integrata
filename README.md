# Integrata

A fork of [Strata](https://github.com/Niko1221/Strata) that uses AMD integrated graphics instead of the CPU for experts not in VRAM. 

I have a laptop with an RTX 4050 6gb and 32gb ram, while running local models like qwen 35 and NemoChonk (Mistral 5) nano, i found that strata put most of the model on my cpu and its ram. 
My bottleneck on NemoChonk nano ended up being my CPU compute, especially at heavier quantization where the cpu struggled to unpack the weights. So I decided to try using my 890M iGPU which shared the same 32gb memory to replace the CPU. 
With all the changes, I ended up seeing tokens per second on coding go from 20 - 40 (iGPU, learned list, MTP). 
There were a few main reasons
- Very little of NemoChonk nano was on my vram, so the CPU had to do a lot of work each token meaning that there was a lot of room for speedup
- Each time the iGPU is given a task, it takes time to start doing it, but each expert it does after that is considerably faster than cpu.
- Due to this, models with heavy quantization that mostly overflow to ram is where the biggest improvements will lie.
- Additionally, using the iGPU greatly increased the speed of verifying MTP.
    - Before using the iGPU, MTP made little difference to my TPS, but with the iGPU it resulted in about a 30% gain (biggest gain in coding). 

It's an experiment. The igpu part is only set up for NemoChonk nano and it has only been tested on my laptop, and only on the GSQ-RCO IQ2_XXS quant of Nemochonk nano so expect rough edges.

## Speed

Tokens per second for four answers in a row (three about code, then one on a new topic), average of 2-3 runs:

| | 1st | 2nd | 3rd | 4th |
|---|---|---|---|---|
| Without the iGPU | 16.4 | 17.6 | 20.2 | 18.0 |
| With the iGPU | 22.8 | 26.1 | 28.9 | 25.0 |
| With the iGPU and a learned expert list | 25.2 | 27.6 | 32.3 | 23.5 |
| Same, plus MTP | 26.6 | 34.2 | 39.1 | 25.8 |

Laptop: ASUS ProArt PX13, Ryzen AI 9 HX 370 (Radeon 890M), RTX 4050 6 GB, 32 GB RAM, Windows 11.
Model: NemoChonk-Nano-95B-A7B, IQ2_XXS.

The learned list counts which experts keep missing the NVIDIA card and loads them in a better order next time.
It helped with code, but not with the new topic.

MTP guesses the next word and lets the model check it. With Strata's normal engine it barely helped on this laptop
(18.4 to 19.1 in a separate test), because every guess means more missed experts. With the iGPU those
are cheaper, so it pays off. On 8 small coding tasks it went from 29.9 to 41.1 tokens per second (one run each).

## What you need

- Windows
- An NVIDIA card
- An AMD integrated GPU. Only the 890M has been tested. A 780M might work too. The tiny one in desktop Ryzen
  7000/9000 chips is probably slower than just using the CPU.
- About 32 GB of RAM
- [Strata](https://github.com/Niko1221/Strata/releases/latest) with NemoChonk GSQ-RCO-IQ2_XXS installed (28 GB). `start.bat` can install both.
- About 35 GB of free space on your C: drive if you still need to download everything

## Running it

1. Download `Integrata-windows.zip` (not "Source code") from [Releases](https://github.com/Arnavmittal50/Integrata/releases) and unzip it anywhere.
2. Double-click `start.bat`. The chat opens in your browser.
   Windows may warn you because the files aren't signed. The code is all here if you'd rather build it yourself.

If Strata, the model or the optional MTP file is missing, it gives you the link and offers to install it for you.
If you have everything already, it doesn't change your Strata install. To remove Integrata, delete its folder. Strata and
the model are stored separately and stay.

Already have the model file, but Strata doesn't know about it? Answer `n` to the download, set `MODEL` in `settings.txt`
to the `.gguf` file and run `start.bat` again. It uses your file instead of downloading 28 GB.

While installing, Strata may say that it can't use NVIDIA and AMD together, that it will be slow or that drafting is off.
That is about its own engine. When Integrata starts, look for `iGPU: ON, passed its check against the CPU`.

If the download gets stuck, press Ctrl+C. Run `start.bat` again and it continues from the finished parts. It goes into Strata's own folder on your C: drive.

To compare with and without the iGPU, change `IGPU = on` to `off` in `settings.txt` and start it again. The RAM,
context size and MTP settings are in there too.

It asks other apps to give back RAM they aren't using before it loads (`TRIM_APPS`). It doesn't close anything.
Close games and other big apps yourself, because being short on RAM makes it much slower.

## Building it yourself

You need Visual Studio Build Tools, CMake, Ninja and CUDA. From the repo folder:

```
cmake -G Ninja -S engine/src/nemochonk -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_FLAGS="-Xcompiler=/Zc:preprocessor"
cmake --build build --target ncx
```

`89` is for RTX 40 cards. Use `120` for RTX 50, `86` for RTX 30 and `75` for RTX 20 (I haven't tried those).

Copy `build/ncx.exe` into the `windows` folder as `integrata-engine.exe` and run `start.bat` there.

## Settings without start.bat

`start.bat` sets all of this for you. In the engine itself the iGPU is off by default. These are the settings behind
the learned list row in the table:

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

For MTP you also need the NemoChonk DMTP5 drafter file. Add these:

```
NCX_SPEC_MTP=1
NCX_SPEC_SAMPLED=1
NCX_SPEC_MTPGATE=0
```

```
--dmtp5 C:\path\to\NemoChonk-Nano-95B-A7B-DMTP5.strata --spec 1 --vram-gib 5.93
```

Without the three `NCX_SPEC` settings my card loads the drafter but never uses it in chat. If it's working, the
engine log has lines starting with `MTP_STATS`. `5.93` is for a 6 GB card: without it, Strata's server set aside
more memory than MTP needs.

All of this leaves only about 2 GB of RAM free. With less RAM, lower `NCX_IGPU_GIB` and `NCX_PAGEABLE_RAM_GIB`.

## Known problems

- Text only. Strata's image reader needs 1.7 GB of video memory, which doesn't fit next to this on a 6 GB card.
- Sharing more than about 15.5 GB with the iGPU made it read wrong data on my laptop, without any error. There's a
  check at startup, but keep `--ram-gib 0` and don't raise `NCX_IGPU_GIB` much.
- The iGPU's results differ slightly from the CPU's (about 1.2% at worst in the startup check). It passed 8 out of 8
  small coding tasks with and without MTP, but that isn't a proper quality test.
- Long chats haven't been tested, and thinking mode only briefly.
- The iGPU part doesn't work on Linux yet.

## Tried it?

Open an issue with your CPU, graphics card, RAM and speed with the iGPU on and off. Slower results are useful too.
Please don't report problems with this fork to the Strata project.

## Credits

Almost everything here is [Strata](https://github.com/Niko1221/Strata), by Niko1221 and its contributors (MIT licence).
Their README covers installing it and all the other models. The iGPU code was written with help from Claude.
