"""Val sızıntısı taraması (P0): val shard belgeleri eğitim parquet dosyalarında var mı?

    python -m nyxzos val-leak --val-shards <dizin> --tok <tokenizer> --parquet <dosya…> [--sample-rows N]
        [--row-group-stride K] [--out rapor.json]

Val shard'ları EOS sınırlarından belgelere bölünüp çözülür. Eğitim belgeleri ParquetStream ile AYNI normalizasyon
hash'iyle (data.clean.clean_text → küçük harf → boşluk birleştirme → SHA-256; ParquetDocumentFilter.prepare ile aynı)
tam eşleşme için, data.leakage.LeakageFilter 13-gram örtüşmesiyle yakın eşleşme için sayılır. Örneklemli mod: her
dosyada yalnız her K'ıncı row group (--row-group-stride) ve dosya başına en çok N satır (--sample-rows).
Rapor: taranan belge, tam/yakın eşleşme sayı ve oranları (eğitim tarafı ve val tarafı: val belgelerinin kaçı eğitimde
birebir görülüyor), dosya başına dağılım, örnek eşleşmeler.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def val_documents(val_shards, tokenizer, split: str = "val") -> list[str]:
    """Shard token dizisini EOS'ta böl, belgeleri çöz (boşlar atılır). Shard sırası index.json'daki gibi."""
    from nyxzos.common.interfaces import EOS_ID

    root = Path(val_shards)
    idx = json.loads((root / "index.json").read_text(encoding="utf-8"))
    dtype = np.dtype("<u2") if idx.get("dtype") == "uint16" else np.dtype("<u4")
    docs: list[str] = []
    buf: list[int] = []
    for entry in idx["splits"][split]["shards"]:
        arr = np.fromfile(root / entry["file"], dtype=dtype)
        for t in arr.tolist():
            if t == EOS_ID:
                if buf:
                    text = tokenizer.decode(buf)
                    if text.strip():
                        docs.append(text)
                buf = []
            else:
                buf.append(t)
    if buf:
        text = tokenizer.decode(buf)
        if text.strip():
            docs.append(text)
    return docs


def doc_hash(raw: str) -> str:
    """ParquetDocumentFilter.prepare ile aynı normalizasyon (kalite eşiği uygulanmadan)."""
    from nyxzos.data.clean import clean_text

    text, _ = clean_text(raw, mask_pii_enabled=True)
    return hashlib.sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


def _iter_rows(path: Path, text_column: str, stride: int, limit: int | None) -> Iterable[str]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    n = 0
    for rg in range(0, pf.num_row_groups, max(1, stride)):
        for raw in pf.read_row_group(rg, columns=[text_column]).column(0).to_pylist():
            if limit is not None and n >= limit:
                return
            if raw:
                n += 1
                yield raw


def scan(val_docs: list[str], parquet_files: Iterable, *, text_column: str = "text", sample_rows: int | None = None,
         row_group_stride: int = 1, ngram_size: int = 13, examples: int = 5) -> dict[str, Any]:
    from nyxzos.data.clean import clean_text
    from nyxzos.data.leakage import LeakageFilter

    val_hash = {doc_hash(d): i for i, d in enumerate(val_docs)}
    leak = LeakageFilter(val_docs, ngram_size=ngram_size, canaries=())
    per_file: dict[str, dict] = {}
    found_val: set[int] = set()
    ex: list[dict] = []
    tot = {"taranan": 0, "tam": 0, "yakin": 0}
    for f in parquet_files:
        f = Path(f)
        row = {"taranan": 0, "tam": 0, "yakin": 0}
        for raw in _iter_rows(f, text_column, row_group_stride, sample_rows):
            row["taranan"] += 1
            h = doc_hash(raw)
            if h in val_hash:
                row["tam"] += 1
                found_val.add(val_hash[h])
                kind = "tam"
            elif leak.check(clean_text(raw, mask_pii_enabled=True)[0]).blocked:
                row["yakin"] += 1
                kind = "yakin"
            else:
                continue
            if len(ex) < examples:
                ex.append({"dosya": f.name, "tur": kind, "ilk_100": " ".join(raw.split())[:100]})
        per_file[f.name] = row
        for k in tot:
            tot[k] += row[k]
    n = max(1, tot["taranan"])
    return {"val_belge": len(val_docs), "val_benzersiz_hash": len(val_hash), "ngram": ngram_size,
            "ornekleme": {"sample_rows": sample_rows, "row_group_stride": row_group_stride},
            **tot, "tam_oran_egitim": tot["tam"] / n, "yakin_oran_egitim": tot["yakin"] / n,
            "egitimde_birebir_val_belge": len(found_val),
            "egitimde_birebir_val_oran": len(found_val) / max(1, len(val_docs)),
            "dosyalar": per_file, "ornekler": ex}


def summary_lines(rep: dict) -> list[str]:
    lines = [f"val-leak: {rep['val_belge']} val belgesi, {rep['taranan']} eğitim belgesi tarandı "
             f"(örnekleme {rep['ornekleme']})",
             f"  tam eşleşme {rep['tam']} ({100 * rep['tam_oran_egitim']:.3f}%), 13-gram yakın {rep['yakin']} "
             f"({100 * rep['yakin_oran_egitim']:.3f}%); val belgelerinin {rep['egitimde_birebir_val_belge']} tanesi "
             f"({100 * rep['egitimde_birebir_val_oran']:.1f}%) eğitimde birebir"]
    for name, r in rep["dosyalar"].items():
        if r["tam"] or r["yakin"]:
            lines.append(f"  {name}: tam {r['tam']}, yakın {r['yakin']} / {r['taranan']}")
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nyxzos val-leak")
    ap.add_argument("--val-shards", type=Path, required=True)
    ap.add_argument("--tok", type=Path, required=True)
    ap.add_argument("--parquet", type=Path, nargs="+", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--text-column", default="text")
    ap.add_argument("--sample-rows", type=int, default=None, help="dosya başına en çok N satır")
    ap.add_argument("--row-group-stride", type=int, default=1, help="yalnız her K'ıncı row group")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    from nyxzos.common.interfaces import load_tokenizer

    docs = val_documents(a.val_shards, load_tokenizer(a.tok), a.split)
    rep = scan(docs, a.parquet, text_column=a.text_column, sample_rows=a.sample_rows,
               row_group_stride=a.row_group_stride)
    for line in summary_lines(rep):
        print(line)
    if a.out:
        a.out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
