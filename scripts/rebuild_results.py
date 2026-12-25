"""Rebuild reported results from original event files, evaluation and training metadata.
Does not train a model or generate synthetic samples. Requires matplotlib for plots.
"""
import csv
import json
import math
import statistics
from pathlib import Path
from tb_extract import read_scalars

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
EXPERIMENTS = list(json.loads((ROOT / "experiment_plan.json").read_text())["experiments"])
COLORS = ["#64748b", "#2563eb", "#059669", "#d97706", "#7c3aed"]
def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def gap_ranges(missing):
    spans=[]
    for step in missing:
        if spans and step==spans[-1][1]+1:
            spans[-1][1]=step
        else:
            spans.append([step,step])
    return spans

def curve(logs, max_iters):
    segments=[]
    for file in sorted(logs.glob("events.out.tfevents.*")):
        scalars=list(read_scalars(file.read_bytes()))
        if scalars:
            segments.append((file.name,scalars))
    segments.sort(key=lambda x:x[1][0][2])
    recovery=logs/"recovery_context.json"
    cutoff=read_json(recovery)["checkpoint_iteration"] if recovery.exists() else None
    retained={}
    discarded=0
    for i, (name, values) in enumerate(segments):
        for step, value, wall_time in values:
            # Earlier attempt past the rollback checkpoint was not part of the final trajectory.
            if cutoff is not None and i < len(segments)-1 and step>cutoff:
                discarded+=1
                continue
            if step in retained:
                discarded+=1
                if wall_time<retained[step][1]:
                    continue
            retained[step]=(value,wall_time)
    points=sorted((step,value) for step,(value,_) in retained.items())
    assert points and points[-1][0]==max_iters-1
    return points,dict(points=len(points),first_iteration=points[0][0],last_iteration=points[-1][0],
                       discarded_events=discarded,missing_ranges=gap_ranges([i for i in range(max_iters) if i not in retained]),
                       rollback_checkpoint=cutoff,source_files=[n for n,_ in segments])

def write_csv(path, rows, fields):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader();w.writerows(rows)

def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.labelcolor":"#334155","xtick.color":"#475569","ytick.color":"#475569",
                         "axes.titleweight":"bold","figure.facecolor":"white"})
    with (RESULTS/"raw/comparison.csv").open(encoding="utf-8-sig",newline="") as f:
        originals={r["experiment"]:r for r in csv.DictReader(f)}
    rows=[]; curves={}; audits={}
    for name in EXPERIMENTS:
        logs=ROOT/"logs"/name
        cfg=read_json(logs/"run_config.json")
        training=read_json(logs/"training_complete.json")
        ev=read_json(logs/"evaluation.json")
        with (logs/"episodes.csv").open(encoding="utf-8-sig",newline="") as f: episodes=list(csv.DictReader(f))
        assert len(episodes)==ev["episodes"]==10
        assert [int(r["seed"]) for r in episodes]==list(range(42,52))
        assert sum(r["success"].lower()=="true" for r in episodes)==ev["successes"]
        assert sum(r["grasped"].lower()=="true" for r in episodes)==ev["grasps"]
        assert all((float(r["final_error_m"])<ev["success_threshold_m"])==(r["success"].lower()=="true") for r in episodes)
        assert math.isclose(statistics.mean(float(r["reward"]) for r in episodes),ev["inference_mean_reward"],rel_tol=1e-9)
        assert math.isclose(statistics.mean(float(r["final_error_m"]) for r in episodes),ev["mean_final_error_m"],rel_tol=1e-9)
        assert (logs/ev["checkpoint"]).is_file()
        points,audit=curve(logs,cfg["max_iters"])
        curves[name]=points;audits[name]=audit
        mean_reward=points[-1][1]
        assert math.isclose(mean_reward,float(originals[name]["mean_reward"]),rel_tol=1e-10)
        write_csv(RESULTS/(name+"_curve.csv"),[dict(iteration=x,mean_reward=y) for x,y in points],["iteration","mean_reward"])
        r=originals[name].copy()
        r.update(mean_reward=mean_reward,success_count=ev["successes"],SR=f'{ev["successes"]}/{ev["episodes"]}',
                 training_minutes=training["elapsed_seconds"]/60,checkpoint=ev["checkpoint"],gpu=cfg["gpu"],
                 inference_mean_reward=ev["inference_mean_reward"],mean_final_error_m=ev["mean_final_error_m"],grasp_count=ev["grasps"])
        rows.append(r)
    base=rows[0]
    for r in rows:
        r.update(delta_mean_reward=r["mean_reward"]-base["mean_reward"],
                 delta_SR_pp=(r["success_count"]-base["success_count"])*10,
                 delta_time_min=r["training_minutes"]-base["training_minutes"])
    write_csv(RESULTS/"comparison.csv",rows,list(rows[0]))
    (RESULTS/"curve_audit.json").write_text(json.dumps(audits,indent=2,ensure_ascii=False),encoding="utf-8")

    def draw(ax,names,max_step):
        for name in names:
            ci=EXPERIMENTS.index(name); data=dict(curves[name])
            xs=np.arange(0,min(max_step, max(data))+1)
            ys=np.array([data.get(int(x),np.nan) for x in xs])
            ax.plot(xs,ys,color=COLORS[ci],label=name,lw=1.3,alpha=.9)
        ax.grid(axis="both",alpha=.2);ax.set_xlabel("Итерация");ax.set_ylabel("Train/mean_reward")
        ax.legend(loc="best",fontsize=8,frameon=False)
    fig,axs=plt.subplots(1,2,figsize=(14,5.5),gridspec_kw={"width_ratios":[1.45,1]},layout="constrained")
    draw(axs[0],EXPERIMENTS,1000);axs[0].set_title("Все эксперименты",loc="left")
    axs[0].annotate("qpos: журнал доступен с 804-й итерации",xy=(804,4470),xytext=(225,4780),fontsize=8,color=COLORS[3],arrowprops={"arrowstyle":"->","color":COLORS[3]})
    axs[0].set_ylim(bottom=0,top=5150);axs[0].set_xlim(0,1030)
    draw(axs[1],EXPERIMENTS[:2],1000);axs[1].set_title("Влияние числа итераций",loc="left");axs[1].set_ylim(bottom=0);axs[1].set_xlim(0,1030)
    fig.suptitle("Динамика обучения PPO",fontweight="bold",fontsize=16)
    fig.savefig(RESULTS/"learning_curves.png",dpi=175,bbox_inches="tight");plt.close(fig)

    fig,axs=plt.subplots(1,2,figsize=(12,4.7),layout="constrained")
    xlabels=["baseline","max_iters_500","box_target_strong","qpos_strong","no_floor_collision_x10"]
    yy=np.arange(len(rows))
    for ax,values,title,unit,lim in [
        (axs[0],[r["success_count"] for r in rows],"Успешные эпизоды","из 10",11.4),
        (axs[1],[r["training_minutes"] for r in rows],"Время обучения","мин",95)]:
        bars=ax.barh(yy,values,color=COLORS,height=.58)
        ax.set_yticks(yy,xlabels);ax.invert_yaxis();ax.set_xlim(0,lim)
        ax.set_title(title,loc="left",fontsize=13);ax.set_xlabel(unit);ax.grid(axis="x",alpha=.22);ax.set_axisbelow(True)
        if unit=="из 10": ax.set_xticks(range(0,11,2))
        labels=[f"{v:.1f}" if unit=="мин" else f"{int(v)}/10" for v in values]
        ax.bar_label(bars,labels=labels,padding=4,color="#334155",fontsize=10)
    fig.suptitle("Результаты пяти экспериментов",fontweight="bold",fontsize=16)
    fig.savefig(RESULTS/"success_and_time.png",dpi=175,bbox_inches="tight");plt.close(fig)
    print("Validated five experiments; rebuilt tables and figures.")
    for name in EXPERIMENTS: print(name,audits[name])
if __name__=="__main__":
    main()
