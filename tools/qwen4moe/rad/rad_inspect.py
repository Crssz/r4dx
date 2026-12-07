"""Summarise a Radiance .rad container: header, metadata, and every tensor class with its encoding.

    python tools/qwen4moe/rad/rad_inspect.py FILE.rad [--meta] [--recipe] [--names PATTERN]
"""
import argparse
import collections
import fnmatch
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rad_reader import RadFile  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rad")
    ap.add_argument("--meta", action="store_true")
    ap.add_argument("--recipe", action="store_true")
    ap.add_argument("--names", default=None, help="fnmatch pattern: list matching entries one per line")
    a = ap.parse_args()
    r = RadFile(a.rad)
    print(f"version {r.version}  file_bytes {r.file_bytes}  arch {r.arch!r}  model {r.model_name!r}")
    print(f"created_by {r.created_by!r}")
    print(f"entries {r.dir_count}  encodings {r.enc_count}  vocab {r.vocab_bytes} B  aux vocab {r.aux_vocab_bytes} B "
          f" profiles {r.prof_count}  data {r.data_bytes / 2**30:.2f} GiB")
    if a.meta:
        for k, v in r.meta().items():
            vs = str(v)
            print(f"  {k} = {vs[:300]}{'...' if len(vs) > 300 else ''}")
    if a.names:
        for e in r.entries:
            if fnmatch.fnmatch(e.name, a.names):
                print(f"{e.name} {e.shape} L{e.layer} E{e.expert} S{e.slot} {e.nbytes} B "
                      f"{r.encoding(e).describe()} | {e.quantizer}: {e.options}")
        return
    groups = collections.OrderedDict()
    for e in r.entries:
        key = re.sub(r"\.\d+\.", ".#.", re.sub(r"\.\d+\.", ".#.", e.name))
        g = groups.setdefault((key, e.enc), [0, 0, e, set()])
        g[0] += 1
        g[1] += e.nbytes
        g[3].add(e.shape)
    tot = 0
    for (key, enc), (n, b, ex, shapes) in groups.items():
        tot += b
        sh = ex.shape if len(shapes) == 1 else f"{len(shapes)} shapes e.g. {ex.shape}"
        print(f"{key:58s} n={n:5d} {b / 2**30:8.3f} GiB {sh}")
        print(f"    {r.encodings[enc].describe()}   [{ex.quantizer}: {ex.options[:160]}]")
    print(f"total {tot / 2**30:.2f} GiB")
    if a.recipe:
        print("---- recipe\n" + r.recipe)


if __name__ == "__main__":
    main()
