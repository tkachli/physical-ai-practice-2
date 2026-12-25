"""Обучение Panda PickCube с RSL-RL (PPO).

Запуск:
    python3 train.py
    python3 train.py --num_envs 4096 --max_iters 1001
    python3 train.py --exp_name my_run --resume logs/my_run/model_150.pt
"""

import argparse
import json
import os
import time
from datetime import datetime

from device_utils import (
    apply_mjx_overrides_to_playground_cfg,
    default_num_envs,
    default_torch_device,
    rslrl_brax_wrapper_jax_device_rank,
)

import jax
import torch
from mujoco_playground import registry, wrapper_torch
from rsl_rl.runners import OnPolicyRunner

from config import ENV_NAME, build_runner_cfg


jax.config.update("jax_default_matmul_precision", "highest")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучение PandaPickCube (RSL-RL PPO)")
    parser.add_argument("--exp_name", type=str, default=None,
                        help="Имя эксперимента (default: PandaPickCube_YYYYMMDD_HHMMSS)")
    parser.add_argument("--num_envs", type=int, default=None,
                        help="Число параллельных сред (по умолчанию: 4096 на CUDA, меньше на CPU/MPS)")
    parser.add_argument("--max_iters", type=int, default=1001,
                        help="Количество итераций обучения (default: 1001)")
    parser.add_argument("--device", type=str, default=None,
                        help="Устройство PyTorch (по умолчанию: лучший доступный cuda/mps/cpu)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Путь к чекпоинту для продолжения обучения")
    parser.add_argument("--save_interval", type=int, default=50,
                        help="Интервал сохранения чекпоинтов (default: 50)")
    parser.add_argument("--seed", type=int, default=1,
                        help="Random seed (default: 1)")
    parser.add_argument("--reward_key", choices=["gripper_box", "box_target", "no_floor_collision", "robot_target_qpos"])
    parser.add_argument("--reward_value", type=float)
    args = parser.parse_args()
    if (args.reward_key is None) != (args.reward_value is None):
        parser.error("--reward_key and --reward_value must be specified together")
    return args


def resolve_log_dir(args) -> str:
    """Возвращает директорию лога и создаёт её."""
    if args.exp_name:
        exp_name = args.exp_name
    elif args.resume:
        # Продолжаем тот же эксперимент: берём имя из пути к чекпоинту
        exp_name = os.path.basename(os.path.dirname(os.path.abspath(args.resume)))
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_name = f"{ENV_NAME}_{timestamp}"

    log_dir = os.path.join("logs", exp_name)
    os.makedirs(log_dir, exist_ok=True)
    return log_dir


def install_numerical_guards(runner):
    """Skip non-finite gradient updates; ensure scalar policy std stays positive."""
    opt = runner.alg.optimizer
    policy = runner.alg.policy
    stats = {"skipped_updates": 0, "std_clamps": 0, "consecutive_bad_updates": 0}
    def before_step(optimizer, args, kwargs):
        params = [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
        finite = not params or bool(torch.stack([torch.isfinite(p.grad).all() for p in params]).all().item())
        if not finite:
            stats["skipped_updates"] += 1
            stats["consecutive_bad_updates"] += 1
            for p in params:
                p.grad = None
            print(f"NUMERICAL GUARD: skipped non-finite gradient update #{stats['skipped_updates']}", flush=True)
            if stats["consecutive_bad_updates"] >= 32:
                raise FloatingPointError("32 consecutive non-finite PPO updates; stopped to preserve last valid checkpoint")
        else:
            stats["consecutive_bad_updates"] = 0
    def after_step(optimizer, args, kwargs):
        if getattr(policy, "noise_std_type", None) == "scalar" and hasattr(policy, "std"):
            with torch.no_grad():
                if not torch.isfinite(policy.std).all().item():
                    raise FloatingPointError("Non-finite policy std after optimizer step")
                if (policy.std < 1e-4).any().item():
                    policy.std.clamp_(min=1e-4)
                    stats["std_clamps"] += 1
                    print(f"NUMERICAL GUARD: std clamped #{stats['std_clamps']}", flush=True)
    opt.register_step_pre_hook(before_step)
    opt.register_step_post_hook(after_step)
    return stats


def main():
    args = parse_args()

    device = default_torch_device(args.device)
    num_envs = default_num_envs(args.num_envs)
    device_rank = rslrl_brax_wrapper_jax_device_rank(device)

    log_dir = resolve_log_dir(args)

    print(f"Среда:            {ENV_NAME}")
    print(f"Устройство:       {device}")
    print(f"Параллельных сред: {num_envs}")
    print(f"Итерации:         {args.max_iters}")
    print(f"Лог/чекпоинты:    {log_dir}")
    print()

    env_cfg = registry.get_default_config(ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(env_cfg)
    if args.reward_key is not None:
        env_cfg.reward_config.scales[args.reward_key] = args.reward_value
    raw_env = registry.load(ENV_NAME, config=env_cfg)

    brax_env = wrapper_torch.RSLRLBraxWrapper(
        raw_env,
        num_actors=num_envs,
        seed=args.seed,
        episode_length=env_cfg.episode_length,
        action_repeat=1,
        device_rank=device_rank,
    )
    brax_env.device = torch.device(device)
    # RSL-RL 3.x Logger обращается к env.cfg, которого нет в RSLRLBraxWrapper
    brax_env.cfg = {}

    cfg_dict = build_runner_cfg(raw_env.observation_size)
    cfg_dict["seed"] = args.seed
    cfg_dict["max_iterations"] = args.max_iters
    cfg_dict["save_interval"] = args.save_interval

    # Сохраняем конфиг до создания runner'а (construct_algorithm делает pop на actor/critic)
    config_path = os.path.join(log_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(cfg_dict, f, indent=2, default=str)
    print(f"Конфиг сохранён: {config_path}")

    from importlib.metadata import version
    metadata = {
        "exp_name": args.exp_name, "num_envs": num_envs,
        "max_iters": args.max_iters, "seed": args.seed, "save_interval": args.save_interval,
        "device": device, "gpu": torch.cuda.get_device_name(device) if "cuda" in device else device,
        "learning_rate": cfg_dict["algorithm"]["learning_rate"],
        "reward_scales": dict(env_cfg.reward_config.scales),
        "reward_key": args.reward_key, "reward_value": args.reward_value,
        "versions": {p: version(p) for p in ["playground", "torch", "jax", "mujoco", "rsl-rl-lib"]},
    }
    prior_elapsed = 0.0
    if args.resume:
        context_path = os.path.join(log_dir, "recovery_context.json")
        if os.path.exists(context_path):
            with open(context_path) as f:
                prior_elapsed = float(json.load(f)["previous_elapsed_seconds"])
    metadata["numerical_guard"] = "skip non-finite gradients; clamp scalar std only below 1e-4"
    metadata["resume_checkpoint"] = args.resume
    metadata["previous_elapsed_seconds"] = prior_elapsed
    with open(os.path.join(log_dir, "run_config.json"), "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    runner = OnPolicyRunner(brax_env, cfg_dict, log_dir, device=device)

    if args.resume:
        print(f"Загрузка чекпоинта: {args.resume}")
        runner.load(args.resume, map_location=device)
        runner.current_learning_iteration += 1
        runner.alg.learning_rate = float(runner.alg.optimizer.param_groups[0]["lr"])
    remaining = args.max_iters - runner.current_learning_iteration
    if remaining <= 0:
        raise ValueError("Checkpoint already meets target iteration count")
    guard_stats = install_numerical_guards(runner)
    print(f"Starting iteration {runner.current_learning_iteration}; remaining iterations: {remaining}", flush=True)

    print("=" * 60)
    print("  Начинаю обучение...")
    print("=" * 60)
    print()

    t_start = time.time()
    runner.learn(
        num_learning_iterations=remaining,
        init_at_random_ep_len=False,
    )
    elapsed_this_run = time.time() - t_start
    elapsed = prior_elapsed + elapsed_this_run
    print("Numerical guards:", guard_stats, flush=True)

    print()
    print("=" * 60)
    print(f"  Обучение завершено за {elapsed:.0f} с ({elapsed / 60:.1f} мин)")
    with open(os.path.join(log_dir, "training_complete.json"), "w") as f:
        json.dump({"elapsed_seconds": elapsed, "elapsed_this_run_seconds": elapsed_this_run, "previous_elapsed_seconds": prior_elapsed, "resume_checkpoint": args.resume, "guards": guard_stats}, f, indent=2)
    print(f"  Логи и чекпоинты: {log_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
