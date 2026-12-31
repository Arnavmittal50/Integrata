"""Starts NemoChonk with the Integrata engine and Strata's own server and chat page. Run start.bat, not this file."""
import codecs, ctypes, glob, hashlib, json, os, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
GB = 2 ** 30
MODEL_PAGE = "https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF"
MTP_NAME = "NemoChonk-Nano-95B-A7B-DMTP5.strata"
MTP_PAGE = "https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata"
MTP_URL = f"{MTP_PAGE}/resolve/main/{MTP_NAME}"
MTP_SHA256 = "af6e03223b72cf7533fee38bd378751f35c94bb081b6051ea75d68ab227aa86a"


def stop(text):
    print("\n " + text)
    sys.exit(1)


def yes(question):
    try:
        return input(f" {question} (y/n) ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def read_settings():
    settings = {}
    with open(os.path.join(HERE, "settings.txt"), encoding="utf-8-sig") as f:
        for line in f:
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                settings[key.strip().upper()] = value.strip().strip('"')
    return settings


def is_on(settings, key):
    value = settings.get(key, "on").lower()
    if value not in ("on", "off"):
        stop(f"{key} in settings.txt must be on or off, not '{value}'.")
    return value == "on"


def number(settings, key, automatic):
    value = settings.get(key, "auto")
    if value.lower() == "auto":
        return automatic
    try:
        return float(value)
    except ValueError:
        stop(f"{key} in settings.txt must be a number or auto, not '{value}'.")


def memory():
    """Total and free RAM in GB."""
    class Status(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in "total free a b c d e".split()]
    status = Status()
    status.size = ctypes.sizeof(status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.total / GB, status.free / GB


def trim_apps():
    """Asks running apps to hand back memory they aren't using right now. Closes nothing."""
    kernel, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = psapi.EmptyWorkingSet.argtypes = [ctypes.c_void_p]
    ids, used = (ctypes.c_ulong * 8192)(), ctypes.c_ulong()
    psapi.EnumProcesses(ids, ctypes.sizeof(ids), ctypes.byref(used))
    for pid in ids[:used.value // 4]:
        process = kernel.OpenProcess(0x0500, False, pid) if pid > 4 else None  # query information + set quota
        if process:
            psapi.EmptyWorkingSet(process)
            kernel.CloseHandle(process)
    time.sleep(3)


def free_vram():
    """Free memory of the first NVIDIA card in GB."""
    try:
        out = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30, check=True).stdout
        total, used = (int(x) for x in out.split(","))
        return (total - used) / 1024
    except (OSError, ValueError, subprocess.SubprocessError):
        stop("No working NVIDIA card found. If your laptop can switch it off, turn it on and try again.")


def find_config(strata, model):
    """The settings Strata wrote when it installed NemoChonk (a .gguf build), or None. The 2-bit build comes first."""
    found = []
    for path in glob.glob(os.path.join(strata, "install", "strata-nemochonk*.json")):
        try:
            with open(path, encoding="utf-8") as f:
                config = json.load(f)
            file = config["args"][config["args"].index("--model") + 1]
        except (OSError, ValueError, KeyError):
            continue
        if model:
            config["args"][config["args"].index("--model") + 1] = file = model
        if file.lower().endswith(".gguf") and os.path.isfile(file):
            found.append(("iq2_xxs" not in file.lower(), file, config))
    return min(found, key=lambda x: x[:2])[1:] if found else (None, None)


# Strata's installer describes its own engine. When it prints the text on the left, we add the note on the right below it.
NOTES = [
    ("one on each, is not supported yet", "That's fine, it's only about Strata's own engine. Ours uses both at the same time."),
    ("most experts stay on the CPU", "That's fine, your AMD graphics will do most of that work instead of the CPU."),
    ("] context: ", "We use our own number instead: CONTEXT in settings.txt."),
    ("are read from the SSD (slow)", "This is only Strata's estimate. We pick how much RAM to use when it starts."),
    ("drafting (DMTP5): off", "We turn this on ourselves. If the optional MTP file is missing, it asks you next."),
]


def run_with_notes(command, cwd):
    """Runs Strata's installer, shows its output as it comes and adds our notes. Returns its exit code."""
    process = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"})
    decoder, line, held = codecs.getincrementaldecoder("utf-8")("replace"), "", ""
    try:
        while data := process.stdout.read1(65536):
            text = held + decoder.decode(data)
            held = "\r" if text.endswith("\r") else ""  # may be the first half of a line end
            text = text[:len(text) - len(held)].replace("\r\n", "\n")
            for piece in text.splitlines(keepends=True) if "\n" in text else [text]:
                print(piece, end="", flush=True)
                line = (line + piece).rsplit("\r", 1)[-1]  # progress lines start over with \r
                if piece.endswith("\n"):
                    for words, note in NOTES:
                        if words in line:
                            print("       >> Integrata: " + note, flush=True)
                    line = ""
        return process.wait()
    except KeyboardInterrupt:
        try:
            process.communicate(timeout=10)  # Ctrl+C reached Strata too, so let it finish saving
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            process.kill()
        raise


def install_model(strata, control, model):
    command = [sys.executable, os.path.join(control, "strata.py"), "install", "--setup", "--family", "nemochonk",
               "--model", "GSQ-RCO-IQ2_XXS", "--vision", "no", "--no-start", "--yes"]
    if model:
        command += ["--gguf-dir", os.path.dirname(model)]
    folder = os.path.join(strata, "Strata-data", "models", "nemochonk")
    if model:
        print("\n Strata doesn't know your model file yet, so its installer has to run once."
              "\n It uses your file and downloads about 1 GB of other parts.")
    elif glob.glob(os.path.join(folder, "*IQ2_XXS.gguf")):
        print("\n The 28 GB model is already downloaded, but Strata's install didn't finish."
              "\n Continuing only adds the small missing parts. It does NOT download the model again.")
    elif glob.glob(os.path.join(folder, "*IQ2_XXS.gguf.part")):
        print("\n Part of the 28 GB model is already downloaded. Continuing picks up from there.")
    else:
        print("\n NemoChonk isn't installed in Strata, or I couldn't find it.\n"
              f"\n Install it in Strata: choose NemoChonk, size GSQ-RCO-IQ2_XXS (28 GB)\n Model page: {MODEL_PAGE}"
              "\n Already have the .gguf file? Answer n, set MODEL in settings.txt to it and run start.bat again.\n"
              "\n Or let Strata's own installer do it from here. It downloads about 29 GB.")
    print("\n The command:\n   " + subprocess.list2cmdline(command) + "\n")
    if not yes("Run it now?"):
        sys.exit(1)
    print("\n Strata does this part. Lines starting with >> are from Integrata."
          "\n If it gets stuck, press Ctrl+C and run start.bat again. It keeps the finished parts.\n", flush=True)
    if run_with_notes(command, control):
        stop("Strata's install didn't finish. The lines above say why. Running start.bat again continues the download.")
    print("\n Strata's part is done. Ignore any start command above: Integrata starts by itself now.\n", flush=True)


def install_mtp(target):
    """Offers the optional MTP file. Returns its path, or None to go on without it."""
    command = ["curl.exe", "-L", "--fail", "-C", "-", "-o", target + ".part", MTP_URL]
    print("\n OPTIONAL: the MTP file isn't there. It makes answers faster, mostly for code. Everything works without it.\n"
          f"\n Download page: {MTP_PAGE}\n Save it as:    {target}"
          "\n Or download it from here with:\n   " + subprocess.list2cmdline(command) +
          "\n To stop seeing this, set MTP = off in settings.txt.\n")
    if not yes("Run that command now? It downloads about 1 GB."):
        return None
    if subprocess.run(command).returncode:
        print("\n The download didn't finish, so I'm starting without MTP. Next time it continues where it stopped.")
        return None
    digest = hashlib.sha256()
    with open(target + ".part", "rb") as f:
        while block := f.read(1 << 24):
            digest.update(block)
    if digest.hexdigest() != MTP_SHA256:
        os.remove(target + ".part")
        print("\n The downloaded file is damaged, so I deleted it and I'm starting without MTP.")
        return None
    os.replace(target + ".part", target)
    return target


def show_igpu_status(log, wanted):
    """Repeats the engine's lines about the integrated graphics in this window."""
    seen = 0
    while True:
        try:
            with open(log, "rb") as f:
                f.seek(seen)
                new = f.read()
        except OSError:
            new = b""
        new = new[:new.rfind(b"\n") + 1]  # whole lines only
        seen += len(new)
        text = new.decode("utf-8", "replace")
        for line in text.splitlines():
            if "[ncx] integrated GPU: " in line:
                print(" iGPU: found " + line.split("GPU: ", 1)[1], flush=True)
            elif "[ncx] integrated GPU experts: ON" in line:
                print(" iGPU: ON, passed its check against the CPU", flush=True)
            elif "[ncx] integrated GPU experts: " in line and "% of missed" not in line:
                print(" iGPU: " + line.split("experts: ", 1)[1], flush=True)
            elif "[ncx] integrated GPU speed: " in line:
                print(" iGPU speed check: " + line.split("speed: ", 1)[1].split(" - WARNING")[0], flush=True)
                if "WARNING" in line:
                    print("\n WARNING: your integrated graphics look slower than your CPU."
                          "\n Try IGPU = off in settings.txt and compare.\n", flush=True)
            if "[ncx] READY" in line:
                if not wanted:
                    print(" iGPU: OFF in settings.txt", flush=True)
                return
        time.sleep(0.5)


def main():
    strata = sys.argv[1]
    settings = read_settings()
    control = os.path.dirname(os.path.dirname(sys.executable))
    igpu, mtp = is_on(settings, "IGPU"), is_on(settings, "MTP")

    model = settings.get("MODEL", "auto")
    model = None if model.lower() == "auto" else model
    if model and not os.path.isfile(model):
        stop(f"MODEL in settings.txt points to a file that isn't there: {model}")
    file, config = find_config(strata, model)
    if not config:
        install_model(strata, control, model)
        file, config = find_config(strata, model)
        if not config:
            stop("I still can't find NemoChonk. Set MODEL in settings.txt to its .gguf file.")

    mtp_file = settings.get("MTP_FILE", "auto")
    mtp_file = os.path.join(os.path.dirname(file), MTP_NAME) if mtp_file.lower() == "auto" else mtp_file
    if mtp and not os.path.isfile(mtp_file):
        mtp_file = install_mtp(mtp_file)
    mtp = mtp and bool(mtp_file)

    # Strata's own engine folder has the NVIDIA libraries that ours needs too.
    libraries = [os.path.dirname(x) for x in glob.glob(os.path.join(strata, "components", "shapes", "nemochonk", "engine", "*", "cublas64_13.dll"))]
    if not libraries:
        stop("Strata's NemoChonk engine is missing. Start NemoChonk once in Strata, then try again.")

    # Windows lets the integrated graphics use half of the RAM, and going near that gave wrong results.
    if is_on(settings, "TRIM_APPS"):
        trim_apps()
    total, free = memory()
    ram = number(settings, "RAM_GB", round(min(22.6, free - 4.8), 1))
    igpu_ram = number(settings, "IGPU_GB", round(min(ram, 17.0, total / 2 - 2), 1))
    print(f"\n RAM: {total:.0f} GB, {free:.0f} GB free. Keeping {ram:g} GB of the model in it.")
    if ram < 8:
        stop("That is too little free RAM. Close some apps and try again (32 GB of RAM is recommended).")
    if ram < 16:
        print(" That is a bit low, so it will be slower. Closing big apps helps.")

    args = ["--model", file, "--ctx", str(int(number(settings, "CONTEXT", 16384))), "--kv", "q8_0", "--ram-gib", "0",
            "--cpu-experts", str(max(4, (os.cpu_count() or 8) - 4)), "--tmax", "256", "--vram-gib", f"{free_vram() - 0.07:.2f}"]
    env = {"NCX_IGPU": "1" if igpu else "0", "NCX_IGPU_GIB": f"{igpu_ram:g}", "NCX_PAGEABLE_RAM_GIB": f"{ram:g}", "NCX_RAM_KEEP_GIB": "2",
           "NCX_IGPU_PROFILE": os.path.join(HERE, "learned-experts.bin"),
           "NCX_RESERVE_GIB": "0.05", "NCX_WDDM_RESERVE_MIB": "64", "NCX_TMAX": "256", "NCX_SCRATCH_MAX": "16"}
    if mtp:
        args += ["--dmtp5", mtp_file, "--spec", "1"]
        env.update(NCX_SPEC_MTP="1", NCX_SPEC_SAMPLED="1", NCX_SPEC_MTPGATE="0")
        config["nemochonk_dmtp5"] = mtp_file
    port, log = int(number(settings, "PORT", 8080)), os.path.join(HERE, "engine.log")
    config.update(exe=os.path.join(HERE, "integrata-engine.exe"), args=args, user_args=args[2:], env=env, mtp=mtp, log=log,
                  port=port, cwd=control, lib_dirs=[max(libraries, key=os.path.getmtime)])
    config.pop("args_written", None)
    # Text only: Strata's image reader takes 1.7 GB of video memory, which leaves no room for experts on a 6 GB card.
    for key in [k for k in config if "vision" in k]:
        del config[key]
    with open(os.path.join(HERE, "running.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=1)
    if os.path.exists(log):
        os.remove(log)

    print(f" Model: {os.path.basename(file)}\n iGPU: {'on' if igpu else 'off'}   MTP: {'on' if mtp else 'off'}   Context: {args[3]}"
          "\n\n Loading takes a minute or two. Keep this window open while you chat.\n", flush=True)
    threading.Thread(target=show_igpu_status, args=(log, igpu), daemon=True).start()
    command = [sys.executable, os.path.join(control, "serve", "server.py"), "--engine", "strata",
               "--config", os.path.join(HERE, "running.json"), "--port", str(port)]
    if not os.environ.get("INTEGRATA_NO_BROWSER"):
        command.append("--open")
    try:
        return subprocess.run(command, cwd=control).returncode
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        stop("Stopped. Finished parts of a download are kept, and running start.bat again continues from there.")
