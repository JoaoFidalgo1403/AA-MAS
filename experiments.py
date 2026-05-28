"""Run seeded training and matchup evaluations for baseline DQN and MADDPG."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


def _parse_seeds(raw: str) -> List[int]:
	items = [item.strip() for item in raw.split(",") if item.strip()]
	if not items:
		raise ValueError("At least one seed must be provided.")
	return [int(item) for item in items]


def _run(cmd: List[str], cwd: Path) -> None:
	print("\n$", " ".join(cmd))
	subprocess.run(cmd, cwd=str(cwd), check=True)


def _train_dqn(repo_dir: Path, seed: int, out_dir: Path, episodes: int, max_steps: int, device: str, checkpoint_interval: int) -> None:
	cmd = [
		sys.executable,
		"train.py",
		"--algo",
		"dqn",
		"--seed",
		str(seed),
		"--episodes",
		str(episodes),
		"--max-steps",
		str(max_steps),
		"--device",
		device,
		"--save-dir",
		str(out_dir),
	]
	if checkpoint_interval > 0:
		cmd.extend(["--checkpoint-interval", str(checkpoint_interval)])
	_run(cmd, repo_dir)


def _train_maddpg(
	repo_dir: Path,
	seed: int,
	out_dir: Path,
	max_steps: int,
	num_envs: int,
	batch_size: int,
	learn_step: int,
	memory_size: int,
	learning_delay: int,
	device: str,
	checkpoint_interval: int,
) -> None:
	cmd = [
		sys.executable,
		"train.py",
		"--algo",
		"maddpg",
		"--seed",
		str(seed),
		"--max-steps",
		str(max_steps),
		"--num-envs",
		str(num_envs),
		"--batch-size",
		str(batch_size),
		"--learn-step",
		str(learn_step),
		"--memory-size",
		str(memory_size),
		"--learning-delay",
		str(learning_delay),
		"--device",
		device,
		"--save-dir",
		str(out_dir),
	]
	if checkpoint_interval > 0:
		cmd.extend(["--checkpoint-interval", str(checkpoint_interval)])
	_run(cmd, repo_dir)


def _run_eval(repo_dir: Path, args: List[str], report_path: Path) -> Dict[str, float]:
	cmd = [sys.executable, "evaluate_matchups.py", *args, "--report-json", str(report_path)]
	_run(cmd, repo_dir)
	with report_path.open("r", encoding="utf-8") as handle:
		report = json.load(handle)
	return report["summary"]


def main() -> None:
	parser = argparse.ArgumentParser(description="Seeded train + evaluate pipeline.")
	parser.add_argument("--seeds", type=str, default="1,2,3")
	parser.add_argument("--output-dir", type=str, default="experiment_outputs")
	parser.add_argument("--device", type=str, default="cpu")
	parser.add_argument("--skip-train", action="store_true")
	parser.add_argument("--skip-eval", action="store_true")

	parser.add_argument("--dqn-episodes", type=int, default=200)
	parser.add_argument("--dqn-max-steps", type=int, default=10_000)
	parser.add_argument("--dqn-checkpoint-interval", type=int, default=25)

	parser.add_argument("--maddpg-max-steps", type=int, default=200_000)
	parser.add_argument("--maddpg-num-envs", type=int, default=4)
	parser.add_argument("--maddpg-batch-size", type=int, default=64)
	parser.add_argument("--maddpg-learn-step", type=int, default=5)
	parser.add_argument("--maddpg-memory-size", type=int, default=50_000)
	parser.add_argument("--maddpg-learning-delay", type=int, default=1_000)
	parser.add_argument("--maddpg-checkpoint-interval", type=int, default=25_000)

	parser.add_argument("--eval-episodes", type=int, default=20)
	parser.add_argument("--eval-max-steps", type=int, default=1_000)
	args = parser.parse_args()

	repo_dir = Path(__file__).resolve().parent
	output_dir = Path(args.output_dir).resolve()
	output_dir.mkdir(parents=True, exist_ok=True)

	seeds = _parse_seeds(args.seeds)
	baseline_root = output_dir / "baseline_q"
	maddpg_root = output_dir / "maddpg"
	reports_root = output_dir / "reports"
	reports_root.mkdir(parents=True, exist_ok=True)

	if not args.skip_train:
		for seed in seeds:
			dqn_dir = baseline_root / f"seed_{seed}"
			maddpg_dir = maddpg_root / f"seed_{seed}"
			dqn_dir.mkdir(parents=True, exist_ok=True)
			maddpg_dir.mkdir(parents=True, exist_ok=True)

			_train_dqn(
				repo_dir=repo_dir,
				seed=seed,
				out_dir=dqn_dir,
				episodes=args.dqn_episodes,
				max_steps=args.dqn_max_steps,
				device=args.device,
				checkpoint_interval=args.dqn_checkpoint_interval,
			)
			_train_maddpg(
				repo_dir=repo_dir,
				seed=seed,
				out_dir=maddpg_dir,
				max_steps=args.maddpg_max_steps,
				num_envs=args.maddpg_num_envs,
				batch_size=args.maddpg_batch_size,
				learn_step=args.maddpg_learn_step,
				memory_size=args.maddpg_memory_size,
				learning_delay=args.maddpg_learning_delay,
				device=args.device,
				checkpoint_interval=args.maddpg_checkpoint_interval,
			)

	if args.skip_eval:
		return

	primary_seed = seeds[0]
	human_dqn = baseline_root / f"seed_{primary_seed}" / "human_dqn.pt"
	yautja_dqn = baseline_root / f"seed_{primary_seed}" / "yautja_dqn.pt"
	single_maddpg = maddpg_root / f"seed_{primary_seed}" / "maddpg_agent.pt"
	ensemble_maddpg = [maddpg_root / f"seed_{seed}" / "maddpg_agent.pt" for seed in seeds]

	for path in [human_dqn, yautja_dqn, single_maddpg, *ensemble_maddpg]:
		if not path.exists():
			raise SystemExit(f"Missing expected checkpoint for evaluation: {path}")

	base_eval_args = [
		"--episodes",
		str(args.eval_episodes),
		"--max-steps",
		str(args.eval_max_steps),
		"--seed",
		str(primary_seed),
		"--device",
		args.device,
	]

	summaries: Dict[str, Dict[str, float]] = {}

	summaries["dqn_vs_dqn"] = _run_eval(
		repo_dir,
		base_eval_args
		+ [
			"--human-controller",
			"dqn",
			"--yautja-controller",
			"dqn",
			"--human-dqn",
			str(human_dqn),
			"--yautja-dqn",
			str(yautja_dqn),
		],
		reports_root / "dqn_vs_dqn.json",
	)

	summaries["maddpg_single_vs_single"] = _run_eval(
		repo_dir,
		base_eval_args
		+ [
			"--human-controller",
			"maddpg",
			"--yautja-controller",
			"maddpg",
			"--human-maddpg",
			str(single_maddpg),
			"--yautja-maddpg",
			str(single_maddpg),
		],
		reports_root / "maddpg_single_vs_single.json",
	)

	maddpg_ensemble_args: List[str] = []
	for model_path in ensemble_maddpg:
		maddpg_ensemble_args.extend(["--human-maddpg", str(model_path)])
	for model_path in ensemble_maddpg:
		maddpg_ensemble_args.extend(["--yautja-maddpg", str(model_path)])

	summaries["maddpg_ensemble_vs_ensemble"] = _run_eval(
		repo_dir,
		base_eval_args
		+ [
			"--human-controller",
			"maddpg",
			"--yautja-controller",
			"maddpg",
		]
		+ maddpg_ensemble_args,
		reports_root / "maddpg_ensemble_vs_ensemble.json",
	)

	summaries["maddpg_ensemble_vs_single"] = _run_eval(
		repo_dir,
		base_eval_args
		+ [
			"--human-controller",
			"maddpg",
			"--yautja-controller",
			"maddpg",
		]
		+ [item for path in ensemble_maddpg for item in ("--human-maddpg", str(path))]
		+ ["--yautja-maddpg", str(single_maddpg)],
		reports_root / "maddpg_ensemble_vs_single.json",
	)

	summaries["maddpg_single_vs_dqn"] = _run_eval(
		repo_dir,
		base_eval_args
		+ [
			"--human-controller",
			"maddpg",
			"--yautja-controller",
			"dqn",
			"--human-maddpg",
			str(single_maddpg),
			"--yautja-dqn",
			str(yautja_dqn),
		],
		reports_root / "maddpg_single_vs_dqn.json",
	)

	summaries["dqn_vs_maddpg_single"] = _run_eval(
		repo_dir,
		base_eval_args
		+ [
			"--human-controller",
			"dqn",
			"--yautja-controller",
			"maddpg",
			"--human-dqn",
			str(human_dqn),
			"--yautja-maddpg",
			str(single_maddpg),
		],
		reports_root / "dqn_vs_maddpg_single.json",
	)

	print("\n=== Summary ===")
	for name, summary in summaries.items():
		print(
			f"{name:28s} "
			f"HR={summary['human_reward_mean']:.3f} "
			f"YR={summary['yautja_reward_mean']:.3f} "
			f"ER={summary['extraction_rate']:.3f} "
			f"HW={summary['human_win_rate']:.3f} "
			f"YW={summary['yautja_win_rate']:.3f}"
		)

	final_report = {
		"seeds": seeds,
		"paths": {
			"baseline_root": str(baseline_root),
			"maddpg_root": str(maddpg_root),
			"reports_root": str(reports_root),
		},
		"summaries": summaries,
	}
	(output_dir / "summary.json").write_text(json.dumps(final_report, indent=2), encoding="utf-8")
	print(f"\nSaved consolidated report: {output_dir / 'summary.json'}")


if __name__ == "__main__":
	main()
