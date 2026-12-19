import modal

app = modal.App("wazobia-bench")

hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git", "libsndfile1")
    .pip_install_from_pyproject("pyproject.toml")
    .pip_install("nemo-toolkit[asr]", "torch==2.6.0", "torchaudio==2.6.0")
    .add_local_dir(
        ".",
        remote_path="/app",
        ignore=[".git", ".venv", "outputs", "__pycache__"],
    )
)


@app.function(
    image=image,
    gpu="L40S",  # Keep fixed across models for fair RTFx / Pareto comparisons
    timeout=43200,  # 12 hours for large global runs (e.g. omniasr-llm-7b-v2)
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/root/.cache/huggingface": hf_cache},
)
def run_benchmark(config_name: str, overrides: list[str]):
    import os
    import subprocess

    env = os.environ.copy()
    env["PYTHONPATH"] = "/app/src"
    cmd = [
        "python",
        "-u",
        "-m",
        "wazobia_bench.run_eval",
        f"--config-name={config_name}",
        "evaluator.devices=1",
        *overrides,
    ]
    print(f"Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd="/app", env=env,check=True)


@app.local_entrypoint()
def main(config_name: str = "languages/yoruba", overrides: str = ""):
    """
    Pass any Hydra overrides via --overrides using shlex-style quoting.
    """
    import shlex

    override_list = shlex.split(overrides) if overrides else []
    run_benchmark.remote(config_name, override_list)
