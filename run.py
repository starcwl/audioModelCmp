"""Run real inference against initialized local assets and write an audit report."""
import argparse, csv, hashlib, importlib.metadata, json, os, platform, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
CORE = {
    "silero_smart": ("bench.py", {"results.csv":408, "smart_scores.csv":None}),
    "fsmn": ("fsmn.py", {"fsmn_results.csv":204}),
    "smart_public": ("real.py", {"public_scores.csv":96}),
    "smart_public_noise": ("real.py", {"public_noise_scores.csv":96}),
    "easy_prefix": ("easy_eval.py", {"easy_prefix_results.csv":80}),
    "easy_public": ("easy_eval.py", {"easy_public_results.csv":96}),
    "easy_public_noise": ("easy_eval.py", {"easy_public_noise_results.csv":96}),
}
EXTRA = {
    "speaker": ("extensions/speaker/eval_speaker.py", "speaker", ["--root", str(ROOT)]),
    "ke_semanticvad": ("extensions/ke/evaluate.py", "ke-semanticvad", [
        "--cache", str(ROOT/"models/ke-semanticvad"), "--manifest", str(ROOT/"manifest.json")]),
    "jev_tiny": ("extensions/jev/evaluate.py", "jev-tiny", ["--root", str(ROOT)]),
    "rightnow_duplex": ("extensions/duplex/rightnow_eval.py", "rightnow-duplex", ["--root", str(ROOT)]),
}
def table(headers,rows):
    return ["| "+" | ".join(headers)+" |","|"+"|".join("---" for _ in headers)+"|"]+[
        "| "+" | ".join(str(v).replace("|","\\|").replace("\n"," ") for v in row)+" |" for row in rows]
def extension_report(name):
    return "rightnow_report.md" if name=="rightnow_duplex" else "report.md"
def csv_rows(dir,f):
    p=dir/f
    with p.open() as stream: return list(csv.DictReader(stream))
def quant(v, perc):
    return "–" if not v else f"{np.percentile(v,perc):.1f}"
def digest(path):
    with path.open("rb") as fp:return hashlib.file_digest(fp,"sha256").hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def report(dir,m):
    status=m["stages"]
    lines=["# 中文语音判停：实测报告","",f"UTC：{m['start_utc']} · 配置：{m['profile']} · 设备：{m['platform']} · CPU：{m['cpu']}","",
      "只统计本次推理实际产出的结果。漏判和失败不算正确；跳过不是零分。","",
      *table(["阶段","状态","推理阶段总耗时（秒，含加载）","独立日志"],[
       [k,v["status"],v.get("seconds","–"),f"[日志]({k}.log)" if (dir/f"{k}.log").exists() else v.get("reason","–")] for k,v in status.items()]),"",
      "## 流式回放：句中误切与真正句末的等待",""]
    replay=[]
    for stage,name in [("silero_smart","results.csv"),("fsmn","fsmn_results.csv")]:
        if status.get(stage,{}).get("status")=="OK":replay.extend(csv_rows(dir,name))
    if replay:
      lines += ["每个噪声条件 51 段。未完句 27 段（480/800/1200 ms 各 9），完整短句再续说 9 段，真句末 15 段。"
        "比最终标注终点早超过 64 ms 为误切；超过 2 s 或未触发为漏判。延迟按音频时钟，不含 CPU 推理、网络、TTS 播放。", ""]
      summary=[]
      for k,c in sorted(set((r["model"],r["noise"]) for r in replay)):
        a=[r for r in replay if (r["model"],r["noise"])==(k,c)]
        p=[r for r in a if r["group"]=="incomplete_pause"]
        cc=[r for r in a if r["group"]=="complete_clause_pause"]
        e=[r for r in a if r["group"].endswith("_end")]
        q=[float(r["delay_ms"]) for r in e if r["outcome"]=="on_time"]
        ctn=lambda rs,out:sum(x["outcome"]==out for x in rs)
        summary.append([k,c,f"{ctn(p,'early')}/{len(p)}", "/".join(str(ctn([r for r in p if r['id'].endswith('_'+str(g))],'early')) for g in [480,800,1200]),
                        f"{ctn(cc,'early')}/{len(cc)}",f"{ctn(e,'early')}/{len(e)}",f"{ctn(e,'miss')}/{len(e)}", quant(q,50),quant(q,95)])
      lines+=table(["方案","条件","未完误切","按 480/800/1200 ms","续说误切","真句末提前","真句末漏判","P50 ms","P95 ms"],summary)
      lines+=["","详见 [逐条 Silero/Smart 日志](results.csv)、[FSMN 日志](fsmn_results.csv)、[Smart 候选分数](smart_scores.csv)。"]
    else:lines+=["本次未运行成功的流式回放阶段。"]
    lines+=["","## 固定音频片段：判对数量与计算耗时","",
      "固定片段分类和流式判停是两个实验。公开数据可能与训练集有重叠，不是盲测。",""]
    rows=[]; examples=[]
    def add(data, model, cond, pred, field, id_col="id"):
        for exp in ("complete","incomplete"):
            ss=[r for r in data if r["expected"]==exp]
            if not ss:continue
            errors=[r for r in ss if r[pred]!=exp]
            ms=[float(r[field]) for r in ss] if field else []
            rows.append([model,cond,exp,f"{len(ss)-len(errors)}/{len(ss)}",quant(ms,50),quant(ms,95)])
            for item in errors[:2]:
                examples.append([model,cond,item[id_col],exp,item[pred],item.get("score",item.get("smart_probability","–")) if "Smart" in model else item.get("easy_output","–")])
    if status.get("smart_public",{}).get("status")=="OK":
        add(csv_rows(dir,"public_scores.csv"),"Smart Turn","普通话真人 96","prediction","compute_ms")
    if status.get("smart_public_noise",{}).get("status")=="OK":
        add(csv_rows(dir,"public_noise_scores.csv"),"Smart Turn","普通话真人 96 + 5 dB 有色噪声","prediction","compute_ms")
    if status.get("easy_prefix",{}).get("status")=="OK":
        a=csv_rows(dir,"easy_prefix_results.csv")
        for c in sorted(set(r["condition"] for r in a)):
            b=[r for r in a if r["condition"]==c]
            add(b,"Easy Turn",c,"easy","easy_ms")
            add(b,"Smart Turn",c,"smart",None)
    if status.get("easy_public",{}).get("status")=="OK":
        a=csv_rows(dir,"easy_public_results.csv")
        add(a,"Easy Turn","普通话真人 96","easy","easy_ms")
        if status.get("smart_public",{}).get("status")!="OK":
            add(a,"Smart Turn","普通话真人 96","smart",None)
    if status.get("easy_public_noise",{}).get("status")=="OK":
        a=csv_rows(dir,"easy_public_noise_results.csv")
        add(a,"Easy Turn","普通话真人 96 + 5 dB 有色噪声","easy","easy_ms")
        if status.get("smart_public_noise",{}).get("status")!="OK":
            add(a,"Smart Turn","普通话真人 96 + 5 dB 有色噪声","smart",None)
    lines+=table(["模型","条件","标注","判对","CPU P50 ms","CPU P95 ms"],rows) if rows else ["没有成功的分类阶段。"]
    if examples:
       lines+=["","### 误判样例（每模型／条件／标签最多 2 条）","",*table(["模型","条件","样本 ID","标注","预测","原始分数／转写"],examples)]
    detail=[f"[{name}]({file})" for name,file in [("公开样本逐条结果","public_scores.csv"),("加噪 Smart Turn 逐条结果","public_noise_scores.csv"),("同片段比较","easy_prefix_results.csv"),("Easy Turn 普通话 96 条逐条结果","easy_public_results.csv"),("加噪 Easy Turn 逐条结果","easy_public_noise_results.csv"),("运行元数据／输入校验和","run.json")] if (dir/file).exists()]
    lines+=[""," · ".join(detail),
      "样本编号可在音频 manifest 里找到。固定片段 CPU 耗时不能当实时开口延迟；这部分没有测试旁人、回声或打断。",
      "", "## 其他测试：不能和音频判停混排", ""]
    if any(name in status for name in ("smart_public_noise","easy_public_noise")):
        lines.insert(lines.index("## 其他测试：不能和音频判停混排"),
            "公开集加噪条件：每条真人录音重采样至 16 kHz 后，按样本 ID 固定随机种子叠加一阶有色噪声；噪声相对原音频 RMS 为 5 dB SNR。峰值超过 0.99 时整体等比例缩放。历史名称 pink_5dB 并非严格粉噪；逐条 SHA-256 记录了实际输入浮点数组。")
    for name, title in [("speaker", "目标说话人：VoxLock / nomo-pvad"),
                        ("ke_semanticvad", "文本完句：KE-SemanticVAD"),
                        ("jev_tiny", "固定音频判停：Qwen-Audio-Jev-Tiny"),
                        ("rightnow_duplex", "全双工：RightNow Duplex")]:
        if name not in status:
            continue
        stage=status[name]
        _, sub, _=EXTRA[name]
        filename=extension_report(name)
        links=[f"[子报告]({sub}/{filename})"] if (dir/sub/filename).is_file() else []
        if (dir/sub/"status.json").is_file(): links.append(f"[状态]({sub}/status.json)")
        if (dir/f"{name}.log").is_file(): links.append(f"[执行日志]({name}.log)")
        if stage["status"] != "OK" and stage.get("reason"): links.append(stage["reason"])
        lines.append(f"- {title}：{stage['status']}。" + " · ".join(links))
    if status.get("jev_tiny",{}).get("status")=="OK":
        jev=csv_rows(dir/"jev-tiny","predictions.csv")
        public={(r["id"],r["expected"]):r["prediction"] for r in jev if r["condition"]=="public_zh"}
        comparisons=[]
        for filename,stage in (("public_scores.csv","smart_public"),("easy_prefix_results.csv","easy_prefix")):
            if status.get(stage,{}).get("status")!="OK":
                continue
            b=csv_rows(dir,filename)
            if stage=="smart_public":
                if len(b)==len(public) and all((r["id"],r["expected"]) in public for r in b):
                    comparisons.append(["公共普通话 96 条",len(b),
                        sum(public[r["id"],r["expected"]]==r["expected"] for r in b),
                        sum(r["prediction"]==r["expected"] for r in b),"—"])
            else:
                lookup={(r["id"],r["condition"],r["expected"]):r["prediction"] for r in jev}
                for cond,title in (("public_zh_subset","公共普通话共有子集"),
                                   ("clean","合成干净"),("pink_5dB","合成 5 dB")):
                    selected=[r for r in b if r["condition"]==cond]
                    other_cond="public_zh" if cond=="public_zh_subset" else cond
                    if selected and all((r["id"],other_cond,r["expected"]) in lookup for r in selected):
                        comparisons.append([title,len(selected),
                            sum(lookup[r["id"],other_cond,r["expected"]]==r["expected"] for r in selected),
                            sum(r["smart"]==r["expected"] for r in selected),
                            sum(r["easy"]==r["expected"] for r in selected)])
        if comparisons:
            lines+=["","### Jev-Tiny、Smart Turn、Easy Turn：同片段判对数量","",
                *table(["数据","样本数","Jev-Tiny","Smart Turn","Easy Turn"],comparisons)]
    lines+=["","不在本次范围：SoulX-Duplug、Fish ATD、DualTurn。"]
    (dir/"report.md").write_text("\n".join(lines)+"\n")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lite", action="store_true", help="Only run the lightweight core inference")
    p.add_argument("--only", action="append", choices=[*CORE, *EXTRA],
                   help="Only run this named stage; repeat for multiple stages")
    args=p.parse_args()
    profile=(ROOT/".cache/profile").read_text().strip()
    if args.lite: profile="--lite"
    selected=list(dict.fromkeys(args.only or [*(n for n in CORE if n not in {"easy_public","smart_public_noise","easy_public_noise"}), *EXTRA]))
    now_id=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out=ROOT/"runs"/now_id
    out.mkdir(parents=True)
    print(f"Run: {out.relative_to(ROOT)}",flush=True)
    from input_manifest import verify
    os.chdir(ROOT)
    try:
        if (any(name in selected for name in ("silero_smart","fsmn","easy_prefix","jev_tiny"))
                or ("rightnow_duplex" in selected and os.environ.get("RIGHTNOW_WS_URL"))):
            verify("manifest.json",102)
        if any(name in selected for name in ("smart_public","smart_public_noise","easy_prefix","easy_public","easy_public_noise","jev_tiny")):
            verify("public_manifest.json",96)
    except Exception as ex:
        (out/"preflight.log").write_text(str(ex)+"\n")
        (out/"report.md").write_text("# 本次未执行推理\n\n输入缺失或校验失败。请重跑 init.sh。见 [预检日志](preflight.log)。\n")
        raise SystemExit(f"Invalid input cache, rerun init.sh: {ex}")
    cpu=platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu=next((l.split(":",1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name")),cpu)
    pkgs={}
    for name in ["onnxruntime","numpy","scipy","funasr-onnx","torch","transformers","voxlock","modelscope","torchaudio","soundfile","aiohttp"]:
        try:pkgs[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:pass
    assets=["models/silero.onnx","models/smart.onnx","models/fsmn/model.onnx","models/fsmn/config.yaml","models/fsmn/am.mvn","manifest.json","public_manifest.json"]
    if profile=="--full" and any(n in selected for n in ("easy_prefix","easy_public","easy_public_noise")): assets.append("models/easy.pt")
    if any(n in selected for n in ("smart_public_noise","easy_public_noise")): assets.append("public_noise.py")
    if "speaker" in selected: assets.append("extensions/speaker/prepare.sh")
    if "ke_semanticvad" in selected: assets.append("extensions/ke/SHA256SUMS")
    if "jev_tiny" in selected: assets.append("extensions/jev/SHA256SUMS")
    for stage in selected:
        if stage in EXTRA: assets.append(EXTRA[stage][0])
    asset_hash={n:digest(ROOT/n) for n in assets if (ROOT/n).is_file()}
    m={"start_utc":now(),"platform":platform.platform(),"cpu":cpu,"python":platform.python_version(),"profile":profile,
       "package_versions":pkgs,"asset_sha256":asset_hash,"stages":{}}
    for f in ("models","audio","public"):
        (out/f).symlink_to(ROOT/f,target_is_directory=True)
    for f in ("manifest.json","public_manifest.json"):
        if (ROOT/f).is_file(): (out/f).write_bytes((ROOT/f).read_bytes())
    failures=0
    for stage in selected:
        if (profile=="--lite" and stage in {"easy_prefix","easy_public","easy_public_noise",*EXTRA}
                and not (stage=="rightnow_duplex" and args.only)):
            m["stages"][stage]={"status":"SKIPPED","reason":"轻量模式未初始化此阶段"}
            continue
        if stage in CORE:
            script,expect=CORE[stage]
            cmd=[str(ROOT/script)]
            if stage=="easy_public": cmd.append("--public-all")
            if stage=="easy_public_noise": cmd.extend(("--public-all","--public-noise"))
            if stage=="smart_public_noise": cmd.append("--noise")
            destination=None
        else:
            script,sub,arguments=EXTRA[stage]
            destination=out/sub
            destination.mkdir()
            cmd=[str(ROOT/script),*arguments,"--out",str(destination)]
            expect={}
        print(f"Running {stage} ...",flush=True)
        t=time.perf_counter()
        with (out/f"{stage}.log").open("w") as f:
            exe=ROOT/".cache/jev-venv/bin/python" if stage=="jev_tiny" else Path(sys.executable)
            try:
                exit_code=subprocess.run([str(exe),"-u",*cmd],cwd=out,stdout=f,stderr=subprocess.STDOUT).returncode
            except OSError as ex:
                f.write(f"Cannot launch {stage}; run bash init.sh first: {ex}\n")
                exit_code=2
        entry={"seconds":round(time.perf_counter()-t,3),"exit_code":exit_code}
        try:
            if stage=="rightnow_duplex" and exit_code==77 and (destination/"status.json").is_file():
                detail=json.loads((destination/"status.json").read_text())
                entry.update(status="SKIPPED",reason=detail.get("reason","未配置本地 GPU 服务"))
            elif exit_code:
                raise RuntimeError(f"exit {exit_code}")
            elif destination is not None and not (destination/extension_report(stage)).is_file():
                raise RuntimeError("missing extension report.md")
            for file,n in expect.items():
                size=len(csv_rows(out,file))
                if (n is None and not size) or (n is not None and size!=n):
                    raise ValueError(f"{file}: {size} rows, expected {n}")
            entry.setdefault("status","OK")
        except Exception as ex:
            entry.update(status="FAILED",reason=str(ex));failures+=1
        m["stages"][stage]=entry
        print(f"{stage}: {entry['status']} ({entry['seconds']} s)",flush=True)
        (out/"run.json").write_text(json.dumps(m,ensure_ascii=False,indent=2))
        report(out,m)
    m["end_utc"]=now()
    (out/"run.json").write_text(json.dumps(m,ensure_ascii=False,indent=2))
    report(out,m)
    print(f"Report: {out.relative_to(ROOT)}/report.md",flush=True)
    return 1 if failures else 0
if __name__=="__main__":raise SystemExit(main())
