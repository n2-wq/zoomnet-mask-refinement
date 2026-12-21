"""Restore only the exact image and GT pairs enumerated in a frozen ZoomNet manifest."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from tempfile import NamedTemporaryFile
import time
import requests
from audit import check, resolve, sha

DATASET_COMMIT="c4e97371fa835cd0a778ba67c071f24ca5deaf11"

def restore(root, name, value, check_only):
    target=resolve(root,name)
    if target.is_file():
        check(sha(target)==value,f"existing {name} has different contents")
        return
    check(not check_only,f"missing image/annotation: {name}")
    target.parent.mkdir(parents=True,exist_ok=True)
    path=quote(name.lstrip("./"), safe="/")
    errors=[]
    for attempt in range(3):
        for host in ("huggingface.co","hf-mirror.com"):
            temporary=None
            try:
                url=f"https://{host}/datasets/cod-tdq/cod/resolve/{DATASET_COMMIT}/{path}"
                with requests.get(url,stream=True,timeout=(12,45)) as response:
                    response.raise_for_status()
                    with NamedTemporaryFile("wb",dir=target.parent,prefix="."+target.name+".",delete=False) as f:
                        temporary=Path(f.name)
                        for chunk in response.iter_content(1<<18):f.write(chunk)
                check(sha(temporary)==value,f"unexpected SHA-256 of {name} from {host}")
                # Never replace an unrelated existing local file.
                try:target.hardlink_to(temporary)
                except FileExistsError:check(sha(target)==value,f"concurrent file mismatch at {name}")
                return
            except (requests.RequestException, ValueError) as exc:errors.append(str(exc))
            finally:
                if temporary is not None:temporary.unlink(missing_ok=True)
        time.sleep(attempt+1)
    raise RuntimeError(f"could not restore {name}: {errors[-2:]}")

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    cli.add_argument("--roster",required=True);cli.add_argument("--roster-sha",required=True)
    cli.add_argument("--workers",type=int,default=4);cli.add_argument("--verify-only",action="store_true")
    args=cli.parse_args();root=args.root.resolve();manifest=resolve(root,args.roster)
    check(sha(manifest)==args.roster_sha,"roster digest differs from registered value")
    obj=json.loads(manifest.read_text());q=obj.get("splits",obj)
    entries={}
    for rows in q.values():
        for row in rows:
            for key in ("rgb","gt"):
                path=row[key];v=row[key+"_sha"]
                check(path not in entries or entries[path]==v,f"inconsistent source entry {path}")
                entries[path]=v
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(lambda entry:restore(root,*entry,args.verify_only),entries.items()))
    print(json.dumps(dict(files=len(entries),roster=args.roster,mirror_commit=DATASET_COMMIT,verified=True)))
if __name__=="__main__":main()
