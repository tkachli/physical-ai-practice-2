"""Headless inference: same environment and course success criterion for every checkpoint."""
import argparse, csv, json, os
from pathlib import Path
import jax
import numpy as np
import torch
from mujoco_playground import registry
from config import ENV_NAME
from inference import build_runner, rollout_single_episode, SUCCESS_THRESHOLD, GRASP_Z_THRESHOLD

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    device = "cuda:0"
    runner = build_runner(args.checkpoint, device)
    policy = runner.get_inference_policy(device=device)
    # One and the same default evaluation task, regardless of training reward.
    env_cfg = registry.get_default_config(ENV_NAME)
    env = registry.load(ENV_NAME, config=env_cfg)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    out = Path(args.checkpoint).parent
    rows = []
    for ep in range(args.episodes):
        traj, reward, grasped, success, err = rollout_single_episode(
            env, policy, jax.random.PRNGKey(args.seed + ep), env_cfg.episode_length,
            isinstance(env.observation_size, dict), reset, step)
        rows.append(dict(episode=ep+1, seed=args.seed+ep, reward=reward,
                         grasped=bool(grasped), success=bool(success), final_error_m=float(err),
                         max_cube_z_m=max(float(state.data.qpos[...,11]) for state in traj)))
        print(f"Эпизод {ep+1}/{args.episodes}: success={success}, grasp={grasped}, ошибка={err:.4f} м", flush=True)
        if ep == 0:
            try:
                import imageio.v3 as iio
                frames = env.render(traj[::2], height=360, width=480)
                iio.imwrite(out / "episode_01.mp4", np.stack(frames), fps=1/(2*env.dt))
            except Exception as ex:
                print("Не удалось сохранить видео, метрики измеряются независимо:", ex, flush=True)
        del traj
    with open(out / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    n = len(rows)
    result = dict(episodes=n, successes=sum(r["success"] for r in rows),
                  grasps=sum(r["grasped"] for r in rows),
                  inference_mean_reward=float(np.mean([r["reward"] for r in rows])),
                  mean_final_error_m=float(np.mean([r["final_error_m"] for r in rows])),
                  success_threshold_m=SUCCESS_THRESHOLD, grasp_threshold_m=GRASP_Z_THRESHOLD,
                  seed=args.seed, checkpoint=Path(args.checkpoint).name)
    (out / "evaluation.json").write_text(json.dumps(result, indent=2))
    print(f"Success rate: {result['successes']}/{n}", flush=True)

if __name__ == "__main__":
    main()