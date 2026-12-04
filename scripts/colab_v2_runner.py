import subprocess, sys

def run(cmd: str) -> None:
    print(f"[RUN] {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    for line in p.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed with rc={rc}: {cmd}")

run("pip -q install -U peft accelerate gtts librosa soundfile scipy scikit-learn && apt-get -qq update && apt-get -qq install -y ffmpeg >/dev/null")
run("python3 -u /content/train_colab_qwen_voice_lora.py")
run("python3 -u /content/train_colab_whisper_med_rx.py")
run("tar -czf /content/voice_adapters_v2.tar.gz -C /content/qwen_voice_lora_out qwen3.5-4b-voice-med-guard-lora -C /content/whisper_med_rx_out whisper-small-med-rx-lora && ls -lh /content/voice_adapters_v2.tar.gz")
print("RUNNER_COMPLETE", flush=True)
