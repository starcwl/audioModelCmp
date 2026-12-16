"""Replay controlled audio against a locally served RightNow Duplex v0 endpoint."""
import argparse
import asyncio
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.parse import urlparse
import wave

SR, SAMPLES, FRAME_MS = 16000, 1280, 80
REVISION = "578bf707da5541e36c93994861966920c0b52aae"
EARLY_MARGIN_MS = 80  # one input frame; boundary events are not early
WINDOW_MS = 2000  # release deadline (audio clock)
ENGLISH = [
    ("flight", "I would like to book", "a flight to Boston tomorrow."),
    ("recommend", "Could you recommend", "a good restaurant near the station?"),
    ("dinner", "Book a table for two.", "Make it for Friday evening."),
]


def wav_pcm(wav):
    with wave.open(wav, "rb") as f:
        if (f.getframerate(), f.getsampwidth(), f.getnchannels()) != (SR, 2, 1):
            raise ValueError("expected 16 kHz signed mono PCM")
        return f.readframes(f.getnframes())


def silence(ms):
    return bytes(ms * SR // 1000 * 2)


def english_cases():
    import numpy as np
    def speech(utterance):
        # These phrases are source constants without ffmpeg filter metacharacters.
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
             f"flite=text={utterance}:voice=slt", "-ar", str(SR), "-ac", "1", "-f", "s16le", "-"],
            capture_output=True, check=True,
        )
        pcm = np.frombuffer(result.stdout, dtype="<i2")
        active = np.flatnonzero(np.abs(pcm.astype(np.int32)) >= 120)
        if not active.size:
            raise RuntimeError("flite returned no speech")
        return pcm[active[0]:active[-1]+1].tobytes()

    for name, before, after in ENGLISH:
        a, b = speech(before), speech(after)
        for pause in (480, 800, 1200):
            audio = silence(240) + a + silence(pause) + b
            group = "complete_clause_pause" if before.endswith(".") else "incomplete_pause"
            yield {"id": f"en_{name}_{pause}", "group": group, "noise": "clean",
                   "language": "en", "end_sample": len(audio)//2, "pcm": audio,
                   "text": before + " | " + after}
        if before.endswith("."):
            audio = silence(240) + a
            yield {"id": f"en_{name}_end", "group": "true_end", "noise": "clean",
                   "language": "en", "end_sample": len(audio)//2, "pcm": audio, "text": before}


def mandarin_cases(root):
    for case in json.loads((root/"manifest.json").read_text()):
        pcm = wav_pcm(str(root/case["file"]))
        end = case["end_sample"]
        if not 0 < end <= len(pcm)//2:
            raise ValueError(f"bad endpoint {end} in {case['file']}")
        # Remove the supplied quiet tail so every case gets the same after-end replay.
        yield dict(case, pcm=pcm[:2 * end], language="zh_cross_language")


async def replay(http, url, case, mode, tail_ms):
    import aiohttp
    # New session for each mode/case. No input.commit and no private microphone audio.
    pcm = case["pcm"]
    padded = pcm + bytes((-len(pcm)) % (2*SAMPLES))
    zero_frame = silence(FRAME_MS)
    n = max(len(padded)//(2*SAMPLES), 1)
    events, audio_chunks = [], []
    start = None
    errors = []
    intentional_close = False
    async with http.ws_connect(url, max_msg_size=1 << 20, autoclose=True) as ws:
        await ws.send_json({"type": "session.start", "endpointing": mode,
                            "system_prompt": "You are a helpful phone assistant. Keep answers short."})
        ready = await ws.receive_json(timeout=10)
        if (ready.get("type"), ready.get("endpointing"), ready.get("frame_ms"),
                ready.get("input_sample_rate"), ready.get("output_sample_rate")) != (
                    "session.started", mode, 80, 16000, 24000):
            raise RuntimeError(f"unexpected server handshake: {ready!r}")
        start = time.perf_counter()
        def elapsed_ms():
            return (time.perf_counter() - start)*1000

        async def receive():
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    ev = json.loads(msg.data)
                    ev["client_ms"] = round(elapsed_ms(), 3)
                    # Keep wire decisions, reasons, counters and clocks; drop generated reply text.
                    ev.pop("text", None)
                    ev.pop("lead_text", None)
                    events.append(ev)
                    if ev.get("type") == "error":
                        errors.append(str(ev.get("message", "server error")))
                elif msg.type == aiohttp.WSMsgType.BINARY:
                    audio_chunks.append((round(elapsed_ms(), 3), len(msg.data)))
                elif msg.type == aiohttp.WSMsgType.ERROR:
                    errors.append(f"websocket receive: {ws.exception()!r}")
            if not intentional_close:
                errors.append(f"server closed connection: {ws.close_code}")

        worker = asyncio.create_task(receive())
        max_send_slip = 0.0
        try:
            for i in range(n + (-(-tail_ms//FRAME_MS))):
                due = start + (i+1)*FRAME_MS/1000
                await asyncio.sleep(max(0, due - time.perf_counter()))
                if worker.done():
                    worker.result()
                    break
                max_send_slip = max(max_send_slip, (time.perf_counter()-due)*1000)
                frame = padded[(2*SAMPLES)*i:(2*SAMPLES)*(i+1)] if i < n else zero_frame
                await ws.send_bytes(frame)
            await asyncio.sleep(0.16)  # allow the final frame response to arrive
        finally:
            intentional_close = True
            worker.cancel()
            try:
                await worker
            except asyncio.CancelledError:
                pass
    return dict(events=events, audio_chunks=audio_chunks, errors=errors,
                max_send_slip_ms=round(max_send_slip, 3))


def score(end_sample, raw):
    end = end_sample*1000/SR
    starts = [e for e in raw["events"] if e["type"] == "reply.start"]
    judgements = [e for e in raw["events"] if e.get("label") == "JUDGE"]
    # Server increments the frame counter after processing it, so frame * 80 is
    # left-edge time +/- one frame depending on whether the start was async.
    if any(not isinstance(e.get("frame"), int) for e in starts):
        raise ValueError("reply.start lacks an integer frame")
    delays = [e["frame"]*FRAME_MS-end for e in starts]
    post = next((i for i, t in enumerate(delays) if t >= -EARLY_MARGIN_MS), None)
    chunks = [ts-end for ts, _ in raw["audio_chunks"]]
    return dict(end_ms=end, release_early=any(t < -EARLY_MARGIN_MS for t in delays),
                release_miss=post is None or delays[post] > WINDOW_MS,
                first_release_audio_ms=delays[0] if starts else None,
                first_post_release_audio_ms=delays[post] if post is not None else None,
                first_release_wall_ms=round(starts[0]["client_ms"]-end, 3) if starts else None,
                first_audio_wall_ms=round(chunks[0], 3) if chunks else None,
                first_post_audio_wall_ms=next((round(t, 3) for t in chunks if t >= -EARLY_MARGIN_MS), None),
                audible_early=any(t < -EARLY_MARGIN_MS for t in chunks), no_audible_reply=not chunks,
                release_count=len(starts), first_release_by=starts[0].get("by") if starts else None,
                timeout_release_count=sum(e.get("by")=="judge:timeout" for e in starts),
                judge_yes=sum(e.get("finished") is True for e in judgements),
                judge_no=sum(e.get("finished") is False for e in judgements),
                judge_null=sum(e.get("finished") is None for e in judgements),
                withdrawals=sum(e["type"]=="reply.withdrawn" for e in raw["events"]),
                max_send_slip_ms=raw["max_send_slip_ms"], error="; ".join(raw["errors"]))


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def write_summary(out, rows, warnings, settings):
    import numpy as np
    groups = sorted({(r["mode"], r["language"], r["noise"], r["group"]) for r in rows})
    aggregates = []
    for mode, language, noise, group in groups:
        selected = [r for r in rows if (r["mode"],r["language"],r["noise"],r["group"]) == (mode,language,noise,group)]
        good = [r for r in selected if not r["error"]]
        final_release = [r["first_post_release_audio_ms"] for r in good if not r["release_early"] and not r["release_miss"]]
        first_audio = [r["first_audio_wall_ms"] for r in good if r["first_audio_wall_ms"] is not None and not r["audible_early"]]
        pct = lambda v,k: round(float(np.percentile(v,k)),2) if v else None
        aggregates.append(dict(mode=mode, language=language, noise=noise, group=group,
            n=len(selected), valid=len(good), errors=len(selected)-len(good),
            early_release=sum(r["release_early"] for r in good), miss=sum(r["release_miss"] for r in good),
            audible_early=sum(r["audible_early"] for r in good), no_audio=sum(r["no_audible_reply"] for r in good),
            p50_release_audio_ms=pct(final_release,50), p95_release_audio_ms=pct(final_release,95),
            p50_first_audio_wall_ms=pct(first_audio,50), p95_first_audio_wall_ms=pct(first_audio,95)))
    summary = dict(settings=settings, warnings=warnings, by_condition=aggregates)
    write_json(out/"rightnow_summary.json", summary)
    lines = ["# RightNow Duplex v0 · 流式回放", "",
             "对比同一端点的 judge 与 vad。judge 使用语音模型判停，controller 不是该模型的判停结果。"
             "静默预生成被撤回不算误切；reply.start 才是放行，二进制音频才是实际出声。",
             "英语为本地合成；中文是跨语言压力测试。没有评估真实对话、回声或打断。",
             "另报客户端墙钟与音频时钟。2 秒后才放行或未放行为漏判；早过一帧（80 ms）为误放行。"
             "延迟分位数仅统计没有误放行且未漏判的片段，出声分位数仅统计没有提前出声的片段。",
             "", "| 模式 | 语言 | 噪声 | 样本类别 | 有效/总计 | 误放行 | 漏判 | 提前出声 | 未出声 | 放行 P50/P95 (ms) | 出声 P50/P95 (ms) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in aggregates:
        lines.append("| "+" | ".join(str(v) for v in [row["mode"],row["language"],row["noise"],row["group"],
            f"{row['valid']}/{row['n']}",row["early_release"],row["miss"],row["audible_early"],row["no_audio"],
            f"{row['p50_release_audio_ms']}/{row['p95_release_audio_ms']}",
            f"{row['p50_first_audio_wall_ms']}/{row['p95_first_audio_wall_ms']}"])+" |")
    lines += ["",*warnings, "", "[逐样本 CSV](rightnow_cases.csv) · [原始事件 JSONL](rightnow_events.jsonl) · [汇总 JSON](rightnow_summary.json)"]
    (out/"rightnow_report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


async def run(root, out, url, limit, tail_ms):
    import aiohttp
    warnings = []
    try:
        en = list(english_cases())
    except (OSError, subprocess.CalledProcessError) as exc:
        en = []
        warnings.append(f"英语合成跳过：当前 FFmpeg 没有可用的 flite。{exc}")
    zh = list(mandarin_cases(root))
    if limit:
        en = en[:limit]
        zh = zh[:limit]
    settings = dict(expected_upstream_revision=REVISION, configured_server_revision=os.environ.get("RIGHTNOW_SERVER_REVISION"),
                    observed_server_revision=None, tail_ms=tail_ms, release_deadline_ms=WINDOW_MS,
                    client_frame_ms=FRAME_MS, case_limit_per_language=limit)
    if settings["configured_server_revision"] != REVISION:
        warnings.append("WebSocket 握手不提供服务器版本。请核对服务端配置及权重版本；本报告不自动认证。")
    rows = []
    with (out/"rightnow_events.jsonl").open("w", encoding="utf-8") as trace:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20)) as http:
            for case in en+zh:
                for mode in ("judge", "vad"):
                    info = {k:v for k,v in case.items() if k not in ("pcm","sha256","end_sample","file")}
                    info.update(mode=mode, replay_pcm_sha256=hashlib.sha256(case["pcm"]).hexdigest())
                    try:
                        raw = await replay(http, url, case, mode, tail_ms)
                        row = dict(info, **score(case["end_sample"], raw))
                    except Exception as exc:
                        raw = {"errors":[f"{type(exc).__name__}: {exc}"]}
                        row = dict(info, end_ms=case["end_sample"]*1000/SR, error=raw["errors"][0])
                    trace.write(json.dumps(dict(info, **raw), ensure_ascii=False)+"\n")
                    trace.flush()
                    rows.append(row)
                    print(info["language"],case["id"],case["noise"],mode,row.get("error") or "OK",flush=True)
                if len(rows) == 2 and all("release_count" not in r for r in rows):
                    warnings.append("首个样本两个模式均无法连接或协议不符。停止运行；未跑的样本不计分。")
                    break
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (out/"rightnow_cases.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fields)
        w.writeheader()
        w.writerows(rows)
    write_summary(out, rows, warnings, settings)
    failed = not rows or any(r["error"] for r in rows)
    write_json(out/"status.json", dict(status="FAILED" if failed else "OK", rows=len(rows), warnings=warnings))
    return 1 if failed else 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=int(os.environ.get("RIGHTNOW_CASE_LIMIT", "0")),
                   help="first N cases of each language; 0 runs all")
    p.add_argument("--tail-ms", type=int, default=int(os.environ.get("RIGHTNOW_TAIL_MS", "6000")))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    url = os.environ.get("RIGHTNOW_WS_URL")
    if not url:
        reason = "未配置 RIGHTNOW_WS_URL；需要本地 RightNow Duplex v0 + Step-Audio 推理服务。未运行真实权重。"
        write_json(args.out/"status.json", dict(status="SKIPPED", reason=reason, expected_upstream_revision=REVISION))
        print(reason)
        return 77
    addr = urlparse(url)
    if addr.scheme not in ("ws","http") or addr.hostname not in ("localhost","127.0.0.1","::1") or addr.username or addr.password or addr.query or addr.fragment:
        p.error("RIGHTNOW_WS_URL must be a credential-free loopback WebSocket URL; use an SSH tunnel for a remote GPU.")
    if args.limit < 0 or args.tail_ms < WINDOW_MS:
        p.error("non-negative limit and a tail of at least 2000 ms are required")
    return asyncio.run(run(args.root, args.out, url, args.limit, args.tail_ms))


if __name__ == "__main__":
    raise SystemExit(main())
