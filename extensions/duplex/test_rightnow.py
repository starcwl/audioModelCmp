"""Protocol-only tests: the fake server never runs a model."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from aiohttp import ClientSession, WSMsgType, web
from aiohttp.test_utils import TestServer
from rightnow_eval import replay, run, score, silence


class TestRightNow(unittest.IsolatedAsyncioTestCase):
    def test_score(self):
        raw = dict(events=[
            {"type":"reply.withdrawn", "frame":2},
            {"type":"control", "label":"JUDGE", "finished":False, "frame":2},
            {"type":"reply.start", "frame":5, "by":"judge:timeout", "client_ms":420},
            {"type":"reply.start", "frame":15, "by":"judge:finished", "client_ms":1250},
            {"type":"control", "label":"JUDGE", "finished":True, "frame":15},
        ], audio_chunks=[(1210,3840)], max_send_slip_ms=5, errors=[])
        r = score(16000,raw)
        self.assertTrue(r["release_early"])
        self.assertFalse(r["release_miss"])
        self.assertFalse(r["audible_early"])
        self.assertEqual((r["judge_yes"],r["judge_no"],r["withdrawals"],r["timeout_release_count"]),(1,1,1,1))
        self.assertEqual(r["first_post_release_audio_ms"],200)
        self.assertEqual(r["first_audio_wall_ms"],210)
        empty = dict(events=[], audio_chunks=[], max_send_slip_ms=0, errors=[])
        self.assertTrue(score(16000,empty)["release_miss"])
        self.assertTrue(score(16000,empty)["no_audible_reply"])

    async def test_wire_contract(self):
        seen = []
        async def handler(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            hello = await ws.receive_json()
            seen.append(hello)
            await ws.send_json(dict(type="session.started", endpointing=hello["endpointing"],
                                frame_ms=80,input_sample_rate=16000,output_sample_rate=24000))
            frame = 0
            async for msg in ws:
                seen.append((msg.type,len(msg.data)))
                frame += 1
                if frame == 4:
                    await ws.send_json(dict(type="reply.start", by=f"test:{hello['endpointing']}", frame=frame))
                    await ws.send_json(dict(type="transcript.delta", text="drop"))
                    await ws.send_bytes(bytes(3840))
            return ws
        app = web.Application()
        app.router.add_get("/ws", handler)
        async with TestServer(app) as srv, ClientSession() as client:
            for mode in ("judge", "vad"):
                raw = await replay(client,str(srv.make_url("/ws")),{"pcm":silence(230)},mode,240)
                result = score(3680,raw)
                self.assertEqual((result["release_count"],result["release_miss"],result["no_audible_reply"]),(1,False,False))
                transcript = next(e for e in raw["events"] if e["type"]=="transcript.delta")
                self.assertNotIn("text",transcript)
                self.assertEqual(result["first_release_by"],f"test:{mode}")
        self.assertEqual([e["endpointing"] for e in seen if isinstance(e,dict)],["judge","vad"])
        self.assertTrue(all(e==(WSMsgType.BINARY,2560) for e in seen if isinstance(e,tuple)))

    async def test_complete_report_path(self):
        async def endpoint(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            hello = await ws.receive_json()
            mode = hello["endpointing"]
            await ws.send_json(dict(type="session.started",endpointing=mode,frame_ms=80,
                                    input_sample_rate=16000,output_sample_rate=24000))
            frame = 0
            async for _ in ws:
                frame += 1
                if frame == 8:
                    if mode == "judge":
                        await ws.send_json(dict(type="control",label="JUDGE",finished=True,frame=frame))
                    await ws.send_json(dict(type="reply.start",frame=frame,by=mode))
                    await ws.send_bytes(bytes(3840))
            return ws

        fixture = [dict(id="contract", group="true_end", language="zh_cross_language",
                        noise="clean", pcm=silence(320), end_sample=5120)]
        app = web.Application()
        app.router.add_get("/ws", endpoint)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            async with TestServer(app) as srv:
                with patch("rightnow_eval.english_cases", return_value=[]), patch(
                        "rightnow_eval.mandarin_cases", return_value=fixture):
                    rc = await run(out,out,str(srv.make_url("/ws")),0,2000)
                self.assertEqual(rc,0)
            self.assertEqual(json.loads((out/"status.json").read_text())["status"],"OK")
            self.assertEqual(len((out/"rightnow_events.jsonl").read_text().splitlines()),2)
            with (out/"rightnow_cases.csv").open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([r["judge_yes"] for r in rows],["1","0"])
            self.assertEqual([r["release_miss"] for r in rows],["False","False"])
            self.assertIn("放行 P50/P95",(out/"rightnow_report.md").read_text())

    def test_unconfigured_skip(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            env = dict(os.environ)
            env.pop("RIGHTNOW_WS_URL", None)
            result = subprocess.run([sys.executable,str(Path(__file__).with_name("rightnow_eval.py")),
                                    "--root",d,"--out",d],env=env,capture_output=True)
            self.assertEqual(result.returncode,77)
            self.assertEqual(json.loads((root/"status.json").read_text())["status"],"SKIPPED")
            self.assertFalse((root/"rightnow_cases.csv").exists())


if __name__ == "__main__":
    unittest.main()
