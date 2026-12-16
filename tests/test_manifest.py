import json,tempfile,unittest
from pathlib import Path
from input_manifest import seal,verify

class InputManifestTest(unittest.TestCase):
    def test_rejects_changed_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            audio=folder/"test.wav"
            audio.write_bytes(b"initial bytes")
            manifest=folder/"manifest.json"
            manifest.write_text(json.dumps([{"file":str(audio)}]))
            seal(manifest)
            self.assertEqual(len(verify(manifest,1)),1)
            audio.write_bytes(b"tampered bytes")
            with self.assertRaises(ValueError):
                verify(manifest,1)
    def test_rejects_bad_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest=Path(tmp)/"manifest.json"
            manifest.write_text("[]")
            with self.assertRaises(AssertionError):
                verify(manifest,1)

if __name__=="__main__":unittest.main()
