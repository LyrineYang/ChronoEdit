#!/usr/bin/env python3
"""Batch driver to run ChronoEdit diffusers inference over merged_data.json samples."""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch Image-to-Video generation using ChronoEdit and merged_data.json"
    )
    parser.add_argument("--json", default="merged_data.json", help="Path to merged data JSON")
    parser.add_argument(
        "--chronoedit-root",
        default="ChronoEdit",
        help="Path to ChronoEdit repository (where scripts/run_inference_diffusers.py lives)",
    )
    parser.add_argument(
        "--model-path",
        default="checkpoints/ChronoEdit-14B-Diffusers",
        help="ChronoEdit diffusers checkpoint path or HF repo",
    )
    parser.add_argument(
        "--output-dir",
        default="chronoedit_outputs",
        help="Directory to store generated videos and images",
    )
    parser.add_argument(
        "--prompt-type",
        choices=["relax", "strict", "both"],
        default="strict",
        help="Which prompt(s) from merged_data.json to use",
    )
    parser.add_argument("--device", default="cuda", help="Device passed to ChronoEdit script")
    parser.add_argument("--num-inference-steps", type=int, default=30)
    parser.add_argument("--guidance-scale", type=float, default=4.0)
    parser.add_argument("--flow-shift", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=1234, help="Base seed (per run offset applies)")
    parser.add_argument("--num-runs", type=int, default=1, help="Number of runs per sample/prompt")
    parser.add_argument("--offload-model", action="store_true")
    parser.add_argument("--use-prompt-enhancer", action="store_true")
    parser.add_argument(
        "--prompt-enhancer-model",
        default="Qwen/Qwen3-VL-30B-A3B-Instruct",
        help="Prompt enhancer model name",
    )
    parser.add_argument("--lora-path", default=None, help="Optional path to LoRA weights")
    parser.add_argument("--lora-scale", type=float, default=1.0)
    parser.add_argument("--skip-existing", action="store_true", help="Skip jobs whose outputs already exist")
    parser.add_argument("--id-start", type=int, default=None)
    parser.add_argument("--id-end", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Max number of samples to process")
    parser.add_argument("--concurrency", type=int, default=2, help="Number of parallel ChronoEdit jobs per GPU")
    parser.add_argument(
        "--results-jsonl",
        default="chronoedit_outputs/results.jsonl",
        help="Path to append per-run metadata",
    )
    return parser.parse_args()


def load_samples(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("merged_data json must be a list")
    return data


def filtered_ids(data: List[Dict], start: Optional[int], end: Optional[int]) -> List[Dict]:
    result = []
    for item in data:
        iid = item.get("id")
        try:
            iid_int = int(iid)
        except Exception:
            iid_int = None
        if start is not None and (iid_int is None or iid_int < start):
            continue
        if end is not None and (iid_int is None or iid_int > end):
            continue
        result.append(item)
    return result


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def build_prompt_list(item: Dict, mode: str) -> List[str]:
    if mode == "both":
        return [p for p in (item.get("relax_prompt"), item.get("strict_prompt")) if p]
    if mode == "relax":
        return [item.get("relax_prompt", "")]
    return [item.get("strict_prompt", "")]


def main() -> None:
    args = parse_args()
    json_path = Path(args.json).resolve()
    chrono_root = Path(args.chronoedit_root).resolve()
    script_path = chrono_root / "scripts" / "run_inference_diffusers.py"
    if not script_path.exists():
        raise FileNotFoundError(f"ChronoEdit inference script not found: {script_path}")

    samples = load_samples(json_path)
    samples = filtered_ids(samples, args.id_start, args.id_end)
    if args.limit is not None:
        samples = samples[: args.limit]

    # Prefer官方蒸馏 LoRA，如果调用者未显式指定
    default_lora = (
        chrono_root
        / "checkpoints"
        / "ChronoEdit-14B-Diffusers"
        / "lora"
        / "chronoedit_distill_lora.safetensors"
    )
    lora_path: Optional[Path] = None
    if args.lora_path:
        candidate = Path(args.lora_path)
        lora_path = candidate if candidate.is_absolute() else (chrono_root / candidate).resolve()
    elif default_lora.exists():
        lora_path = default_lora
        print(f"[INFO] 使用默认 LoRA: {lora_path}")
    else:
        print("[WARN] 未找到默认 LoRA，ChronoEdit 将以基础模型运行")

    output_root = Path(args.output_dir).resolve()
    video_dir = output_root / "videos"
    image_dir = output_root / "images"
    ensure_dir(video_dir)
    ensure_dir(image_dir)
    ensure_dir(Path(args.results_jsonl).resolve().parent)

    job_specs = []
    for item in samples:
            iid = item.get("id")
            image_rel = item.get("image_path")
            if not image_rel:
                print(f"[SKIP] {iid}: missing image_path")
                continue
            image_path = (json_path.parent / image_rel).resolve()
            if not image_path.exists():
                print(f"[SKIP] {iid}: image not found -> {image_path}")
                continue

            prompts = build_prompt_list(item, args.prompt_type)
            label_map = []
            if args.prompt_type == "both":
                label_map = ["relax", "strict"][: len(prompts)]
            elif args.prompt_type == "relax":
                label_map = ["relax"]
            else:
                label_map = ["strict"]

            for prompt_idx, prompt in enumerate(prompts):
                prompt_label = label_map[prompt_idx]
                prompt = (prompt or "").strip()
                if not prompt:
                    print(f"[SKIP] {iid}: empty {prompt_label}_prompt")
                    continue

                for run_idx in range(args.num_runs):
                    seed = args.seed + run_idx
                    video_name = f"{iid}_{prompt_label}_r{run_idx+1:02d}.mp4"
                    image_name = f"{iid}_{prompt_label}_r{run_idx+1:02d}.png"
                    video_path = video_dir / video_name
                    image_path_out = image_dir / image_name
                    if args.skip_existing and video_path.exists() and image_path_out.exists():
                        print(f"[SKIP] {iid} {prompt_label} run {run_idx+1}: outputs exist")
                        continue

                    cmd = [
                        sys.executable,
                        str(script_path),
                        "--input",
                        str(image_path),
                        "--prompt",
                        prompt,
                        "--output",
                        str(video_path),
                        "--output-image",
                        str(image_path_out),
                        "--model-path",
                        str(args.model_path),
                        "--device",
                        args.device,
                        "--num-inference-steps",
                        str(args.num_inference_steps),
                        "--guidance-scale",
                        str(args.guidance_scale),
                        "--flow-shift",
                        str(args.flow_shift),
                        "--seed",
                        str(seed),
                    ]

                    # 始终开启时间推理，ChronoEdit 才会导出视频
                    cmd.append("--enable-temporal-reasoning")
                    if args.offload_model:
                        cmd.append("--offload_model")
                    if args.use_prompt_enhancer:
                        cmd.append("--use-prompt-enhancer")
                        cmd.extend(["--prompt-enhancer-model", args.prompt_enhancer_model])
                    if lora_path:
                        cmd.extend(["--lora-path", str(lora_path), "--lora-scale", str(args.lora_scale)])

                    job_specs.append(
                        {
                            "cmd": cmd,
                            "cwd": chrono_root,
                            "id": iid,
                            "prompt_label": prompt_label,
                            "run": run_idx + 1,
                            "seed": seed,
                            "video_path": video_path,
                            "image_path": image_path_out,
                            "video_rel": str(video_path.relative_to(output_root)),
                            "image_rel": str(image_path_out.relative_to(output_root)),
                            "prompt": prompt,
                        }
                    )

    if not job_specs:
        print("没有可执行的 ChronoEdit 任务。")
        return

    print(f"准备提交 {len(job_specs)} 个 ChronoEdit 任务，单卡并行 {args.concurrency} 个…")

    completed: List[Dict] = []

    def _run_job(job: Dict):
        try:
            subprocess.run(job["cmd"], check=True, cwd=str(job["cwd"]))
            return job, None
        except subprocess.CalledProcessError as exc:
            return job, exc

    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = [executor.submit(_run_job, job) for job in job_specs]
        for future in as_completed(futures):
            job, err = future.result()
            if err:
                print(
                    f"[FAIL] id={job['id']} prompt={job['prompt_label']} run={job['run']}: {err}"
                )
            else:
                print(
                    f"[DONE] id={job['id']} prompt={job['prompt_label']} run={job['run']} seed={job['seed']}"
                )
                completed.append(job)

    if completed:
        with Path(args.results_jsonl).open("a", encoding="utf-8") as results_f:
            for job in completed:
                result = {
                    "timestamp": datetime.utcnow().isoformat() + "Z",
                    "id": job["id"],
                    "prompt_type": job["prompt_label"],
                    "run": job["run"],
                    "seed": job["seed"],
                    "video": job["video_rel"],
                    "image": job["image_rel"],
                    "prompt": job["prompt"],
                }
                results_f.write(json.dumps(result, ensure_ascii=False) + "\n")

    print(
        f"完成 {len(completed)} 个 ChronoEdit 任务（共 {len(job_specs)} 个），输出位于 {output_root}"
    )


if __name__ == "__main__":
    main()
