import hashlib, json
from pathlib import Path

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def seal(path):
    p=Path(path)
    rows=json.loads(p.read_text())
    for row in rows: row["sha256"]=digest(row["file"])
    temp=p.with_suffix(".tmp")
    temp.write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    temp.replace(p)

def verify(path, count):
    rows=json.loads(Path(path).read_text())
    assert len(rows)==count,(path,len(rows),count)
    assert len({r["file"] for r in rows})==count,path
    for row in rows:
        if digest(row["file"]) != row["sha256"]:
            raise ValueError(f'Audio hash mismatch: {row["file"]}')
    return rows
